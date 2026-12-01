package cactus

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
)

const (
	needle2WeightsTag = 0x05e12a83
	needle3WeightsTag = 0x05e12a84
)

type nativeAPI struct {
	handle        uintptr
	init          func(*byte, *byte, *byte) int32
	complete      func(*byte, int32, []byte, int32) int32
	completeAudio func(*byte, *float32, int32, int32, []byte, int32) int32
	transcribe    func(*float32, int32, *byte, *byte, int32, []byte, int32) int32
	streamProcess func(*float32, int32, *byte, *byte, []byte, int32) int32
	streamStop    func([]byte, int32) int32
	setAudio      func(*byte, *byte, int32)
	setThreads    func(int32)
	embed         func(*byte, []float32, int32) int32
	embedAudio    func(*float32, int32, []float32, int32) int32
	describe      func([]byte, int32, int32, *byte, *byte, *byte, []byte, int32) int32
	// render writes the prompt the model sees for a system prompt, tools and calls.
	render    func(*byte, *byte, *byte, []byte, int32) int32
	models    func() int32
	lastError func() string
	reset     func()
	load      func([]byte, uint64) int32
}

// failure reads the process-global diagnostic before another native call can replace it.
// The caller must hold the runtime mutex.
func (api *nativeAPI) failure(operation string, code int32, fallback string) error {
	if api.lastError != nil {
		if detail := api.lastError(); strings.TrimSpace(detail) != "" {
			fallback = detail
		}
	}
	detail := strings.TrimSpace(strings.ToValidUTF8(fallback, "�"))
	return &NativeError{Operation: operation, Code: code, Detail: detail}
}

type processRuntime struct {
	mu sync.Mutex

	api           *nativeAPI
	libraryPath   string
	active        *Agent
	activeWeights string
	activeBlob    []byte
	speechWeights string
	visionWeights string
	// stream is the open live transcription, which the engine holds one of.
	stream *Stream
	// threads is the CPU thread count for the Cactus engine; zero is automatic.
	threads int32
}

var runtimes = map[int]*processRuntime{2: {}, 3: {}}

// SetThreads sets the number of CPU threads the Cactus engine uses for Needle 3,
// Whistle and Mirage weights loaded after the call, or zero for the engine's
// automatic count. The engine reads the count when it loads weights, and loaded
// weights keep the count they were loaded with, so call SetThreads before the
// first New, NewWhistle or NewMirage. The setting is process-wide and holds for an
// engine loaded later. The Needle 2 engine ignores it.
func SetThreads(threads int) error {
	if threads < 0 || threads > math.MaxInt32 {
		return fmt.Errorf("cactus: threads must be zero or a positive count, got %d", threads)
	}
	r := runtimes[3]
	r.mu.Lock()
	defer r.mu.Unlock()
	r.threads = int32(threads)
	if r.api != nil && r.api.setThreads != nil {
		r.api.setThreads(r.threads)
	}
	return nil
}

// WeightsGeneration reads a .cact header and returns its model generation.
// It does not validate the rest of the archive.
func WeightsGeneration(path string) (int, error) {
	file, err := os.Open(path)
	if err != nil {
		return 0, fmt.Errorf("cactus: read weights: %w", err)
	}
	defer file.Close()
	var header [4]byte
	n, err := io.ReadFull(file, header[:])
	if err != nil && err != io.EOF && err != io.ErrUnexpectedEOF {
		return 0, fmt.Errorf("cactus: read weights: %w", err)
	}
	return weightsGeneration(header[:n])
}

func weightsGeneration(blob []byte) (int, error) {
	if len(blob) == 0 {
		return 0, errors.New("cactus: weights file is empty")
	}
	if len(blob) < 4 {
		return 0, errors.New("cactus: weights header is truncated")
	}
	switch tag := binary.LittleEndian.Uint32(blob[:4]); tag {
	case needle2WeightsTag:
		return 2, nil
	case needle3WeightsTag:
		return 3, nil
	default:
		return 0, fmt.Errorf("cactus: unknown weights header 0x%08x", tag)
	}
}

func (r *processRuntime) ensureLibraryLocked(path string, generation int) error {
	absolute, err := filepath.Abs(path)
	if err != nil {
		return fmt.Errorf("cactus: resolve library path: %w", err)
	}
	if r.api != nil {
		if absolute != r.libraryPath {
			return fmt.Errorf("cactus: engine already loaded from %s", r.libraryPath)
		}
		return nil
	}
	api, err := loadNative(absolute, generation)
	if err != nil {
		return err
	}
	if api.setThreads != nil {
		api.setThreads(r.threads)
	}
	r.api = api
	r.libraryPath = absolute
	return nil
}

func (r *processRuntime) bindLocked(a *Agent) error {
	if r.api == nil {
		return errors.New("cactus: engine is not loaded")
	}
	if a.closed {
		return ErrClosed
	}
	if r.active == a {
		return nil
	}
	if a.weightsPath == "" && r.activeWeights != "" {
		return fmt.Errorf(
			"cactus: tuned weights %s are loaded and cannot be unloaded; use a separate process for the base model",
			r.activeWeights,
		)
	}
	if a.weightsPath != "" && a.weightsPath != r.activeWeights {
		blob, err := os.ReadFile(a.weightsPath)
		if err != nil {
			return fmt.Errorf("cactus: read weights: %w", err)
		}
		generation, err := weightsGeneration(blob)
		if err != nil {
			return err
		}
		if generation != a.generation {
			return fmt.Errorf(
				"cactus: weights generation changed: got %d, want %d", generation, a.generation,
			)
		}
		if generation == 3 && weightsKind(blob) != modelText {
			return errors.New("cactus: weights are not a recognized text model")
		}
		if code := r.api.load(blob, uint64(len(blob))); code < 0 {
			return r.api.failure("load weights", code, "")
		}
		r.activeBlob = blob
		r.activeWeights = a.weightsPath
	}
	a.calibrated = !a.tuned || (a.generation == 3 && confidenceHeadPresent(r.activeBlob))
	r.active = nil
	if code := r.api.init(bytePointer(a.system), bytePointer(a.tools), bytePointer(a.toolIndexPath)); code < 0 {
		return r.api.failure("initialize", code, "")
	}
	// Restore the agent's conversation; the replayed answers are discarded.
	// On failure the agent stays unbound and keeps its history, so the next
	// request initializes it and replays again.
	for _, t := range a.history {
		clear(a.buffer)
		if code := r.api.complete(bytePointer(t.input), t.maxNewTokens, a.buffer, int32(len(a.buffer))); code < 0 {
			return r.api.failure("restore conversation", code, cStringPrefix(a.buffer))
		}
	}
	r.active = a
	return nil
}
