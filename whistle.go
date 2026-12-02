package cactus

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

const (
	// SpeechSampleRate is the required rate for mono float32 PCM.
	SpeechSampleRate = 16000
	// DefaultSpeechBufferSize accommodates transcripts with word timestamps for
	// clips up to about a minute; longer clips grow the buffer.
	DefaultSpeechBufferSize = 1 << 18
	// speechOutputBytesPerSecond bounds transcript JSON per second of audio.
	speechOutputBytesPerSecond = 4096
)

// AudioOptions controls language detection, keyword biasing and word timestamps.
type AudioOptions struct {
	// Language is empty for detection or one of Whistle.Languages: en, de,
	// fr, es, it, nl or pl for the published model.
	Language       string
	Keywords       []string
	WordTimestamps bool
}

// WordTimestamp describes a recognized word, with times in seconds.
type WordTimestamp struct {
	Word        string  `json:"word"`
	Start       float64 `json:"start"`
	End         float64 `json:"end"`
	Probability float64 `json:"probability"`
}

// Transcript is a Whistle response. Silence has empty Text and Language.
type Transcript struct {
	Text      string          `json:"text"`
	Language  string          `json:"language"`
	Words     []WordTimestamp `json:"words,omitempty"`
	TTFTMS    float64         `json:"ttft_ms"`
	DecodeTPS float64         `json:"decode_tps"`
}

// WhistleConfig selects speech weights and the Cactus engine that runs them.
// LibraryPath and CacheDir follow Config. Empty WeightsPath fetches Whistle.
type WhistleConfig struct {
	WeightsPath string
	LibraryPath string
	CacheDir    string
	BufferSize  int
}

// Whistle transcribes caller-provided 16 kHz mono float32 PCM in [-1, 1].
// Speech and Needle 3 text models share a serialized process-global engine.
type Whistle struct {
	runtime     *processRuntime
	weightsPath string
	languages   []string
	buffer      []byte
	closed      bool
}

// NewWhistle loads speech weights without downloading or initializing text weights.
func NewWhistle(ctx context.Context, config WhistleConfig) (*Whistle, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	size := config.BufferSize
	if size == 0 {
		size = DefaultSpeechBufferSize
	}
	if size < 2 || size > math.MaxInt32 {
		return nil, fmt.Errorf("cactus: invalid buffer size %d", size)
	}
	weightsPath := config.WeightsPath
	if weightsPath == "" {
		var err error
		weightsPath, err = fetchSpeechWeights(ctx, FetchOptions{CacheDir: config.CacheDir})
		if err != nil {
			return nil, err
		}
	}
	weightsPath, err := filepath.Abs(weightsPath)
	if err != nil {
		return nil, fmt.Errorf("cactus: resolve speech weights path: %w", err)
	}
	libraryPath, err := resolveLibraryPath(ctx, Config{Generation: 3, LibraryPath: config.LibraryPath, CacheDir: config.CacheDir})
	if err != nil {
		return nil, err
	}
	w := &Whistle{runtime: runtimes[3], weightsPath: weightsPath, languages: readSpeechLanguages(weightsPath), buffer: make([]byte, size)}
	w.runtime.mu.Lock()
	defer w.runtime.mu.Unlock()
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := w.runtime.ensureLibraryLocked(libraryPath, 3); err != nil {
		return nil, err
	}
	if err := w.bindLocked(); err != nil {
		return nil, err
	}
	return w, nil
}

func (w *Whistle) bindLocked() error {
	if w.closed {
		return ErrClosed
	}
	api := w.runtime.api
	if api == nil {
		return errors.New("cactus: engine is not loaded")
	}
	if w.runtime.speechWeights == w.weightsPath {
		return nil
	}
	if w.runtime.stream != nil {
		// Switching speech weights would discard the open stream.
		return ErrStreamActive
	}
	blob, err := os.ReadFile(w.weightsPath)
	if err != nil {
		return fmt.Errorf("cactus: read speech weights: %w", err)
	}
	if weightsKind(blob) != modelSpeech {
		return errors.New("cactus: weights are not a recognized speech model")
	}
	if code := api.load(blob, uint64(len(blob))); code < 0 {
		w.runtime.speechWeights = ""
		return api.failure("load speech weights", code, "")
	}
	// The engine copies the archive, so blob is not retained.
	w.runtime.speechWeights = w.weightsPath
	return nil
}

// Close ends an open stream of this Whistle and releases the response buffer.
// Later calls return ErrClosed. Loaded speech weights stay in the engine for
// other Whistle values.
func (w *Whistle) Close() error {
	w.runtime.mu.Lock()
	defer w.runtime.mu.Unlock()
	if s := w.runtime.stream; s != nil && s.whistle == w {
		s.endLocked()
	}
	w.closed = true
	w.buffer = nil
	return nil
}

// Transcribe accepts PCM of any length: up to 30 seconds runs as one pass, and
// longer audio runs as consecutive 30 second windows with word times counted
// from the start of the clip. Empty audio and silence return an empty
// transcript. Calls are serialized with all text and speech native work.
func (w *Whistle) Transcribe(ctx context.Context, pcm []float32, options AudioOptions) (Transcript, error) {
	if err := ctx.Err(); err != nil {
		return Transcript{}, err
	}
	language, keywords, timestamps, err := w.prepareAudio(pcm, options)
	if err != nil {
		return Transcript{}, err
	}
	w.runtime.mu.Lock()
	defer w.runtime.mu.Unlock()
	if err := ctx.Err(); err != nil {
		return Transcript{}, err
	}
	if w.runtime.stream != nil {
		return Transcript{}, ErrStreamActive
	}
	if err := w.bindLocked(); err != nil {
		return Transcript{}, err
	}
	w.reserve(len(pcm))
	clear(w.buffer)
	code := w.runtime.api.transcribe(pcmPointer(pcm), int32(len(pcm)), bytePointer(language), bytePointer(keywords), timestamps, w.buffer, int32(len(w.buffer)))
	data, err := nativeOutput(w.runtime.api, "transcribe", code, w.buffer)
	if err != nil {
		return Transcript{}, err
	}
	var transcript Transcript
	if err := json.Unmarshal(data, &transcript); err != nil {
		return Transcript{}, fmt.Errorf("cactus: decode transcript: %w", err)
	}
	return transcript, nil
}

// Languages returns the language codes the speech weights accept for
// AudioOptions.Language, read from their tokenizer.
func (w *Whistle) Languages() []string {
	return slices.Clone(w.supportedLanguages())
}

func (w *Whistle) supportedLanguages() []string {
	if len(w.languages) == 0 {
		return defaultSpeechLanguages
	}
	return w.languages
}

// readSpeechLanguages falls back to the published languages when the archive
// cannot be read; loading the weights reports that failure.
func readSpeechLanguages(path string) []string {
	file, err := os.Open(path)
	if err != nil {
		return nil
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil {
		return nil
	}
	return speechLanguages(file, info.Size())
}

// Embed returns the speech encoder output for up to 30 seconds of PCM as
// flattened rows, about one per 80 ms of audio; the published model's rows are
// 512 floats wide. Calls are serialized with all other native work and fail
// with ErrStreamActive while a live stream is open.
func (w *Whistle) Embed(ctx context.Context, pcm []float32) ([]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(pcm) == 0 {
		return nil, errors.New("cactus: audio embedding requires samples")
	}
	if err := checkPCM(pcm); err != nil {
		return nil, err
	}
	w.runtime.mu.Lock()
	defer w.runtime.mu.Unlock()
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if w.runtime.stream != nil {
		return nil, ErrStreamActive
	}
	if err := w.bindLocked(); err != nil {
		return nil, err
	}
	api := w.runtime.api
	size := api.embedAudio(&pcm[0], int32(len(pcm)), nil, 0)
	if size < 0 {
		return nil, api.failure("embed audio size", size, "")
	}
	if size == 0 || size > maxEmbeddingFloats {
		return nil, fmt.Errorf("cactus: invalid audio embedding size %d", size)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	output := make([]float32, int(size))
	code := api.embedAudio(&pcm[0], int32(len(pcm)), output, size)
	if code < 0 {
		return nil, api.failure("embed audio", code, "")
	}
	if code != size {
		return nil, fmt.Errorf("cactus: audio embedding length %d, want %d", code, size)
	}
	return output, nil
}

// Complete transcribes PCM and completes a raw Needle 3 turn inside the engine.
// It returns tool calls without executing handlers or applying ValidateResponse;
// Validation is what the engine reports.
// textAgent must be a Needle 3 Agent created by New that shares this engine.
func (w *Whistle) Complete(ctx context.Context, textAgent *Agent, pcm []float32, options AudioOptions, maxNewTokens int) (Response, error) {
	if err := ctx.Err(); err != nil {
		return Response{}, err
	}
	a := textAgent
	if a == nil || a.generation != 3 || a.runtime != w.runtime {
		return Response{}, errors.New("cactus: audio completion requires a Needle 3 agent sharing the speech engine")
	}
	if maxNewTokens == 0 {
		maxNewTokens = DefaultMaxNewTokens
	}
	if maxNewTokens < 1 || maxNewTokens > math.MaxInt32 {
		return Response{}, fmt.Errorf("cactus: invalid max new tokens %d", maxNewTokens)
	}
	language, keywords, timestamps, err := w.prepareAudio(pcm, options)
	if err != nil {
		return Response{}, err
	}
	w.runtime.mu.Lock()
	defer w.runtime.mu.Unlock()
	if err := ctx.Err(); err != nil {
		return Response{}, err
	}
	if w.runtime.stream != nil {
		return Response{}, ErrStreamActive
	}
	if err := w.bindLocked(); err != nil {
		return Response{}, err
	}
	if a.stateless {
		a.history = nil
	}
	if len(a.history) == 0 {
		a.startLocked()
	}
	if err := w.runtime.bindLocked(a); err != nil {
		return Response{}, err
	}
	api := w.runtime.api
	if a.stateless {
		api.reset()
	}
	api.setAudio(bytePointer(language), bytePointer(keywords), timestamps)
	defer api.setAudio(nil, nil, 0)
	clear(a.buffer)
	code := api.completeAudio(nil, pcmPointer(pcm), int32(len(pcm)), int32(maxNewTokens), a.buffer, int32(len(a.buffer)))
	response, err := a.decodeResponse(code)
	if code >= 0 {
		// The engine keeps an accepted audio turn; it replays as its transcript,
		// or as an empty turn when there is none, such as for silence.
		var transcript string
		if err == nil && response.AudioText != nil {
			transcript = *response.AudioText
		}
		a.history = append(a.history, turn{input: append([]byte(transcript), 0), maxNewTokens: int32(maxNewTokens)})
	}
	return response, err
}

// reserve grows the output buffer for long clips, as upstream does, so a
// transcript with word timestamps fits. The caller must hold the runtime mutex.
func (w *Whistle) reserve(samples int) {
	if needed := samples / SpeechSampleRate * speechOutputBytesPerSecond; needed > len(w.buffer) {
		w.buffer = make([]byte, needed)
	}
}

func checkPCM(pcm []float32) error {
	if len(pcm) > math.MaxInt32 {
		return fmt.Errorf("cactus: audio has %d samples; want at most %d", len(pcm), math.MaxInt32)
	}
	for i, sample := range pcm {
		if sample != sample || sample < -1 || sample > 1 {
			return fmt.Errorf("cactus: invalid PCM sample at index %d; want finite values in [-1, 1]", i)
		}
	}
	return nil
}

func (w *Whistle) prepareAudio(pcm []float32, options AudioOptions) ([]byte, []byte, int32, error) {
	if err := checkPCM(pcm); err != nil {
		return nil, nil, 0, err
	}
	if options.Language != "" && !slices.Contains(w.supportedLanguages(), options.Language) {
		return nil, nil, 0, fmt.Errorf("cactus: unsupported speech language %q; want one of %s",
			options.Language, strings.Join(w.supportedLanguages(), ", "))
	}
	language, err := cString("speech language", options.Language, true)
	if err != nil {
		return nil, nil, 0, err
	}
	keywords, err := cString("speech keywords", strings.Join(options.Keywords, "\n"), true)
	if err != nil {
		return nil, nil, 0, err
	}
	var timestamps int32
	if options.WordTimestamps {
		timestamps = 1
	}
	return language, keywords, timestamps, nil
}

func pcmPointer(pcm []float32) *float32 {
	if len(pcm) == 0 {
		// Audio completion requires nonnull PCM even for an empty clip.
		return new(float32)
	}
	return &pcm[0]
}
