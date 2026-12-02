package cactus

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"unsafe"
)

// Metadata fixture only; native tests use the pinned published speech archive.
func testSpeechArchive() []byte {
	blob := testHeadArchive(nil, false)
	const directory, index = 196 + 28*4, 13 + 2*27
	record := blob[directory+index*44:]
	record[0], record[1] = 2, 1
	binary.LittleEndian.PutUint32(record[4:], 13)
	binary.LittleEndian.PutUint64(record[20:], uint64(len(blob)))
	binary.LittleEndian.PutUint64(record[28:], 52)
	blob = append(blob, make([]byte, 52)...)
	for i, value := range []float32{3246, 1, 8192, 8, 4, 9, 128, 3, 80, SpeechSampleRate, 512, 400, 160} {
		binary.LittleEndian.PutUint32(blob[len(blob)-52+i*4:], math.Float32bits(value))
	}
	// The encoder follows the manifest in the speech archive.
	binary.LittleEndian.PutUint32(blob[4:], index+2)
	return blob
}

func TestWeightsKind(t *testing.T) {
	t.Parallel()
	for _, blob := range [][]byte{testHeadArchive(nil, false), testHeadArchive([]uint16{0x4000}, true)} {
		if kind := weightsKind(blob); kind != modelText {
			t.Fatalf("text archive kind = %d", kind)
		}
	}
	blob := testSpeechArchive()
	if kind := weightsKind(blob); kind != modelSpeech {
		t.Fatalf("speech archive kind = %d", kind)
	}
	for size := range len(blob) {
		if weightsKind(blob[:size]) == modelSpeech {
			t.Fatalf("truncated speech archive of %d bytes accepted", size)
		}
	}
	const directory, index = 196 + 28*4, 13 + 2*27
	for name, mutate := range map[string]func([]byte){
		"huge count":       func(b []byte) { binary.LittleEndian.PutUint32(b[4:], math.MaxUint32) },
		"huge layers":      func(b []byte) { binary.LittleEndian.PutUint32(b[40:], math.MaxUint32) },
		"bad offset":       func(b []byte) { binary.LittleEndian.PutUint64(b[directory+index*44+20:], math.MaxUint64) },
		"bad length":       func(b []byte) { binary.LittleEndian.PutUint64(b[directory+index*44+28:], math.MaxUint64) },
		"directory data":   func(b []byte) { binary.LittleEndian.PutUint64(b[directory+index*44+20:], 196) },
		"unknown version":  func(b []byte) { binary.LittleEndian.PutUint32(b[len(b)-48:], math.Float32bits(2)) },
		"unknown rate":     func(b []byte) { binary.LittleEndian.PutUint32(b[len(b)-16:], math.Float32bits(48000)) },
		"unknown manifest": func(b []byte) { binary.LittleEndian.PutUint32(b[len(b)-52:], math.Float32bits(3247)) },
	} {
		t.Run(name, func(t *testing.T) {
			b := append([]byte(nil), blob...)
			mutate(b)
			if kind := weightsKind(b); kind != 0 {
				t.Fatalf("invalid archive kind = %d", kind)
			}
		})
	}
}

func FuzzWeightsKind(f *testing.F) {
	f.Add(testSpeechArchive())
	f.Add(testHeadArchive([]uint16{0x4000}, true))
	f.Fuzz(func(t *testing.T, blob []byte) { weightsKind(blob) })
}

func newTestWhistle(t *testing.T, r *processRuntime) *Whistle {
	t.Helper()
	path := filepath.Join(t.TempDir(), "speech.cact")
	if err := os.WriteFile(path, testSpeechArchive(), 0o600); err != nil {
		t.Fatal(err)
	}
	if r.api.transcribe == nil {
		r.api.transcribe = func(_ *float32, _ int32, _, _ *byte, _ int32, out []byte, _ int32) int32 {
			copy(out, `{"text":"","language":"","ttft_ms":0,"decode_tps":0}`)
			return 0
		}
	}
	r.api.setAudio = func(*byte, *byte, int32) {}
	r.api.completeAudio = func(_ *byte, _ *float32, _ int32, tokens int32, output []byte, capacity int32) int32 {
		return r.api.complete(nil, tokens, output, capacity)
	}
	return &Whistle{runtime: r, weightsPath: path, buffer: make([]byte, DefaultSpeechBufferSize)}
}

func TestWhistleTranscribeAndIndependentWeights(t *testing.T) {
	t.Parallel()
	fake := &fakeNative{}
	a, r := newTestAgent(t, fake, Config{})
	w := newTestWhistle(t, r)
	r.api.transcribe = func(pcm *float32, count int32, language, keywords *byte, timestamps int32, out []byte, capacity int32) int32 {
		if r.mu.TryLock() {
			r.mu.Unlock()
			t.Fatal("transcribe outside shared mutex")
		}
		if count != 2 || !reflect.DeepEqual(unsafe.Slice(pcm, count), []float32{0.5, -0.25}) || readCString(language) != "de" || readCString(keywords) != "Paris\nAda" || timestamps != 1 || capacity != DefaultSpeechBufferSize {
			t.Fatal("incorrect transcription arguments")
		}
		copy(out, `{"text":"Hallo Paris","language":"de","words":[{"word":"Hallo","start":0.1,"end":0.3,"probability":0.9}],"ttft_ms":12,"decode_tps":30}`)
		return 2 // Token count, not the length of the JSON.
	}
	transcript, err := w.Transcribe(context.Background(), []float32{0.5, -0.25}, AudioOptions{Language: "de", Keywords: []string{"Paris", "Ada"}, WordTimestamps: true})
	if err != nil || transcript.Text != "Hallo Paris" || transcript.Language != "de" || len(transcript.Words) != 1 || transcript.Words[0].Probability != 0.9 || transcript.TTFTMS != 12 || transcript.DecodeTPS != 30 {
		t.Fatalf("Transcribe()=%+v, %v", transcript, err)
	}
	if r.active != a || r.activeWeights != "" || fake.loads != 1 || len(fake.systems) != 1 {
		t.Fatal("speech load altered the text conversation")
	}
	// A second speech model switches independently of the text model.
	second := newTestWhistle(t, r)
	r.mu.Lock()
	for _, speech := range []*Whistle{second, w} {
		if err := speech.bindLocked(); err != nil {
			t.Fatal(err)
		}
	}
	r.mu.Unlock()
	if fake.loads != 3 || r.speechWeights != w.weightsPath || !reflect.DeepEqual(fake.loaded, testSpeechArchive()) || r.active != a {
		t.Fatal("speech switching failed or changed the text model")
	}
}

func TestWhistleRejectsWrongKindWithoutNativeLoad(t *testing.T) {
	t.Parallel()
	fake := &fakeNative{}
	a, r := newTestAgent(t, fake, Config{})
	w := newTestWhistle(t, r)
	r.mu.Lock()
	if err := w.bindLocked(); err != nil {
		t.Fatal(err)
	}
	r.mu.Unlock()
	wrongSpeech := newTestWhistle(t, r)
	if err := os.WriteFile(wrongSpeech.weightsPath, testHeadArchive([]uint16{0x4000}, true), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := wrongSpeech.Transcribe(context.Background(), nil, AudioOptions{}); err == nil || !strings.Contains(err.Error(), "not a recognized speech model") {
		t.Fatalf("text-as-speech error = %v", err)
	}
	wrongText, err := prepareAgent(Config{WeightsPath: w.weightsPath})
	if err != nil {
		t.Fatal(err)
	}
	wrongText.runtime = r
	if _, err := wrongText.Complete(context.Background(), "hello", 1); err == nil || !strings.Contains(err.Error(), "not a recognized text model") {
		t.Fatalf("speech-as-text error = %v", err)
	}
	if fake.loads != 1 || r.active != a || r.speechWeights != w.weightsPath || !reflect.DeepEqual(fake.loaded, testSpeechArchive()) {
		t.Fatal("wrong-kind rejection mutated loaded models")
	}
}

func TestWhistleCompleteIsolatesAudioOptions(t *testing.T) {
	t.Parallel()
	fake := &fakeNative{}
	a, r := newTestAgent(t, fake, Config{Stateless: true})
	w := newTestWhistle(t, r)
	var events []string
	r.api.setAudio = func(language, keywords *byte, timestamps int32) {
		if r.mu.TryLock() {
			r.mu.Unlock()
			t.Fatal("audio options outside shared mutex")
		}
		events = append(events, fmt.Sprintf("%s/%s/%d", readCString(language), readCString(keywords), timestamps))
	}
	code := int32(3)
	r.api.lastError = func() string { events = append(events, "error"); return "audio detail" }
	r.api.completeAudio = func(input *byte, pcm *float32, samples, tokens int32, out []byte, capacity int32) int32 {
		if input != nil || pcm == nil || samples != 0 || tokens != DefaultMaxNewTokens || capacity != DefaultBufferSize {
			t.Fatal("invalid empty audio completion ABI")
		}
		events = append(events, "complete")
		copy(out, `{"type":"call","function_calls":[],"audio_text":"","audio_language":"","audio_words":[],"audio_ttft_ms":0,"audio_decode_tps":0}`)
		return code
	}
	for _, options := range []AudioOptions{{Language: "fr", Keywords: []string{"Ada"}, WordTimestamps: true}, {}} {
		response, err := w.Complete(context.Background(), a, nil, options, 0)
		if err != nil || response.AudioText == nil || *response.AudioText != "" || response.AudioLanguage == nil || response.AudioTTFTMS == nil || response.AudioDecodeTPS == nil {
			t.Fatalf("empty audio response = %+v, %v", response, err)
		}
	}
	code = -7
	if _, err := w.Complete(context.Background(), a, nil, AudioOptions{Language: "de"}, 0); err == nil || !strings.Contains(err.Error(), "audio detail") {
		t.Fatalf("audio error = %v", err)
	}
	want := []string{"fr/Ada/1", "complete", "//0", "//0", "complete", "//0", "de//0", "complete", "error", "//0"}
	if !reflect.DeepEqual(events, want) || fake.resets != 3 {
		t.Fatalf("events=%v want=%v resets=%d", events, want, fake.resets)
	}
}

func TestWhistleInvalidInputAndErrors(t *testing.T) {
	t.Parallel()
	fake := &fakeNative{}
	a, r := newTestAgent(t, fake, Config{})
	w := newTestWhistle(t, r)
	for _, test := range []struct {
		name    string
		pcm     []float32
		options AudioOptions
	}{
		{"NaN", []float32{float32(math.NaN())}, AudioOptions{}},
		{"infinity", []float32{float32(math.Inf(1))}, AudioOptions{}},
		{"outside range", []float32{-1.01}, AudioOptions{}},
		{"language", nil, AudioOptions{Language: "sr"}},
		{"keyword NUL", nil, AudioOptions{Keywords: []string{"Ada\x00"}}},
	} {
		t.Run(test.name, func(t *testing.T) {
			if _, err := w.Transcribe(context.Background(), test.pcm, test.options); err == nil {
				t.Fatal("invalid transcription accepted")
			}
			if _, err := w.Complete(context.Background(), a, test.pcm, test.options, 1); err == nil {
				t.Fatal("invalid audio completion accepted")
			}
		})
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := w.Transcribe(ctx, nil, AudioOptions{}); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled transcription = %v", err)
	}
	if _, err := w.Complete(ctx, a, nil, AudioOptions{}, 1); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled audio = %v", err)
	}
	if _, err := w.Complete(context.Background(), a, nil, AudioOptions{}, -1); err == nil {
		t.Fatal("negative token count accepted")
	}
	if _, err := w.Complete(context.Background(), nil, nil, AudioOptions{}, 1); err == nil {
		t.Fatal("missing text agent accepted")
	}
	if fake.loads != 0 || fake.resets != 0 {
		t.Fatal("invalid inputs touched native model state")
	}
	for _, output := range []string{"invalid JSON", strings.Repeat("x", DefaultSpeechBufferSize)} {
		r.api.transcribe = func(_ *float32, _ int32, _, _ *byte, _ int32, out []byte, _ int32) int32 { copy(out, output); return 0 }
		if _, err := w.Transcribe(context.Background(), nil, AudioOptions{}); err == nil {
			t.Fatal("invalid transcript accepted")
		}
	}
	r.api.lastError = func() string { return "transcription detail" }
	r.api.transcribe = func(_ *float32, _ int32, _, _ *byte, _ int32, _ []byte, _ int32) int32 { return -2 }
	if _, err := w.Transcribe(context.Background(), nil, AudioOptions{}); err == nil || !strings.Contains(err.Error(), "transcription detail") {
		t.Fatalf("native error = %v", err)
	}
	for _, size := range []int{1, int(math.MaxInt32) + 1} {
		if _, err := NewWhistle(context.Background(), WhistleConfig{BufferSize: size}); err == nil {
			t.Fatal("invalid buffer size accepted")
		}
	}
}

func TestFetchWhistleUsesVerifiedCacheWithoutTextWeights(t *testing.T) {
	t.Parallel()
	cache := t.TempDir()
	platform := PlatformDarwinARM64
	for _, artifact := range []engineArtifact{artifacts[platform], speechWeights} {
		content := []byte("cached artifact " + artifact.libraryName)
		path := filepath.Join(cache, artifact.libraryName)
		if err := os.WriteFile(path, content, 0o600); err != nil {
			t.Fatal(err)
		}
		hash := sha256.Sum256(content)
		if err := os.WriteFile(path+".sha256", []byte(fmt.Sprintf("%s\n%x\n", artifact.checksum, hash)), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	client := &http.Client{Transport: rejectCacheDownload{}}
	path, err := FetchWhistle(context.Background(), FetchOptions{Platform: platform, CacheDir: cache, Client: client})
	if err != nil || path != filepath.Join(cache, artifacts[platform].libraryName) {
		t.Fatalf("offline Whistle path=%q err=%v", path, err)
	}
	if _, err := os.Stat(filepath.Join(cache, baseWeights.libraryName)); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("unexpected text weights: %v", err)
	}
	if _, err := FetchWhistle(context.Background(), FetchOptions{Generation: 2}); err == nil {
		t.Fatal("Needle 2 speech accepted")
	}
}

func TestNativeWhistle(t *testing.T) {
	if os.Getenv("CACTUS_TEST_NATIVE") != "1" {
		t.Skip("set CACTUS_TEST_NATIVE=1 to test native speech")
	}
	ctx := context.Background()
	w, err := NewWhistle(ctx, WhistleConfig{})
	if err != nil {
		t.Fatal(err)
	}
	// A 40 s clip exceeds one 30 s window and runs as consecutive windows.
	for _, pcm := range [][]float32{nil, make([]float32, SpeechSampleRate), make([]float32, 40*SpeechSampleRate)} {
		transcript, err := w.Transcribe(ctx, pcm, AudioOptions{WordTimestamps: true})
		if err != nil || transcript.Text != "" || transcript.Language != "" || len(transcript.Words) != 0 {
			t.Fatalf("silence transcript = %+v, %v", transcript, err)
		}
	}
	// 512-float encoder rows, about one per 80 ms; a partial frame counts
	// once it holds a full 10 ms hop.
	for samples, rows := range map[int]int{1: 1, 1280: 1, 1439: 1, 1440: 2, SpeechSampleRate: 13, 30 * SpeechSampleRate: 375} {
		features, err := w.Embed(ctx, make([]float32, samples))
		if err != nil || len(features) != rows*512 {
			t.Fatalf("%d samples: Embed() length=%d err=%v, want %d rows", samples, len(features), err, rows)
		}
	}
	var native *NativeError
	if _, err := w.Embed(ctx, make([]float32, 31*SpeechSampleRate)); !errors.As(err, &native) {
		t.Fatalf("31 s Embed() error = %v, want native limit", err)
	}
	speechBlob, err := os.ReadFile(w.runtime.speechWeights)
	if err != nil {
		t.Fatal(err)
	}
	if weightsKind(speechBlob) != modelSpeech {
		t.Fatal("published speech archive kind not recognized")
	}
	if got := w.Languages(); !reflect.DeepEqual(got, defaultSpeechLanguages) {
		t.Fatalf("published Languages() = %q", got)
	}
	if got := speechLanguages(bytes.NewReader(speechBlob), int64(len(speechBlob))); !reflect.DeepEqual(got, defaultSpeechLanguages) {
		t.Fatalf("published tokenizer languages = %q", got)
	}
	type weatherArguments struct {
		City string `json:"city"`
	}
	a, err := New(ctx, Config{Tools: []Tool{{Schema: SchemaFor[weatherArguments]("get_weather", "Current weather for a city.")}}})
	if err != nil {
		t.Fatal(err)
	}
	if weightsKind(w.runtime.activeBlob) != modelText {
		t.Fatal("published text archive kind not recognized")
	}
	// Speech reload/transcription must preserve a pending text tool call.
	path := filepath.Join(t.TempDir(), "speech.cact")
	if err := os.WriteFile(path, speechBlob, 0o600); err != nil {
		t.Fatal(err)
	}
	var baseline Response
	for _, interrupt := range []bool{false, true} {
		if err := a.Reset(ctx); err != nil {
			t.Fatal(err)
		}
		initial, err := a.Complete(ctx, "what is the weather in Paris?", DefaultMaxNewTokens)
		if err != nil || len(initial.FunctionCalls) != 1 || initial.FunctionCalls[0].Name != "get_weather" {
			t.Fatalf("initial call=%+v err=%v", initial, err)
		}
		if interrupt {
			other, err := NewWhistle(ctx, WhistleConfig{WeightsPath: path})
			if err != nil {
				t.Fatal(err)
			}
			if _, err := other.Transcribe(ctx, nil, AudioOptions{}); err != nil {
				t.Fatal(err)
			}
		}
		final, err := a.Complete(ctx, `[{"city":"Paris","weather":"rain, 14C"}]`, DefaultMaxNewTokens)
		if err != nil || !final.Success || final.Type != ResponseRespond {
			t.Fatalf("continuation=%+v err=%v", final, err)
		}
		if interrupt && (final.Type != baseline.Type || final.Reasoning != baseline.Reasoning || !reflect.DeepEqual(final.FunctionCalls, baseline.FunctionCalls) || !reflect.DeepEqual(final.Confidence, baseline.Confidence)) {
			t.Fatalf("speech changed conversation: got=%+v baseline=%+v", final, baseline)
		}
		baseline = final
	}
	// Both kinds are already loaded: a bitmask alone cannot reject these swaps.
	if _, err := New(ctx, Config{WeightsPath: path}); err == nil || !strings.Contains(err.Error(), "not a recognized text model") {
		t.Fatalf("speech as text: %v", err)
	}
	if _, err := NewWhistle(ctx, WhistleConfig{WeightsPath: w.runtime.activeWeights}); err == nil || !strings.Contains(err.Error(), "not a recognized speech model") {
		t.Fatalf("text as speech: %v", err)
	}
	for _, pcm := range [][]float32{nil, make([]float32, SpeechSampleRate)} {
		if err := a.Reset(ctx); err != nil {
			t.Fatal(err)
		}
		response, err := w.Complete(ctx, a, pcm, AudioOptions{Language: "en", WordTimestamps: true}, DefaultMaxNewTokens)
		if err != nil || !response.Success || response.AudioText == nil || *response.AudioText != "" || response.AudioLanguage == nil || response.AudioTTFTMS == nil || response.AudioDecodeTPS == nil {
			t.Fatalf("silence audio completion=%+v err=%v", response, err)
		}
	}
	// Text switches preserve speech just as speech switches preserve text.
	other, err := New(ctx, Config{System: "device: test"})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := other.Complete(ctx, "hello", DefaultMaxNewTokens); err != nil {
		t.Fatal(err)
	}
	if transcript, err := w.Transcribe(ctx, nil, AudioOptions{}); err != nil || transcript.Text != "" {
		t.Fatalf("speech after text switch=%+v err=%v", transcript, err)
	}
	// Live transcription: one-second chunks of silence, then the tail.
	stream, err := w.Stream(AudioOptions{Language: "en"})
	if err != nil {
		t.Fatal(err)
	}
	for i := range 3 {
		step, err := stream.Process(ctx, make([]float32, SpeechSampleRate))
		if err != nil || step.Text != "" || step.Received <= 0 {
			t.Fatalf("chunk %d step=%+v err=%v", i, step, err)
		}
	}
	if _, err := w.Transcribe(ctx, nil, AudioOptions{}); !errors.Is(err, ErrStreamActive) {
		t.Fatalf("Transcribe() during stream error = %v", err)
	}
	if tail, err := stream.Stop(ctx); err != nil || tail.Text != "" || tail.Pending != "" {
		t.Fatalf("tail=%+v err=%v", tail, err)
	}
	if transcript, err := w.Transcribe(ctx, nil, AudioOptions{}); err != nil || transcript.Text != "" {
		t.Fatalf("speech after stream=%+v err=%v", transcript, err)
	}
}

func TestWhistleClose(t *testing.T) {
	t.Parallel()
	fake := &fakeNative{}
	a, r := newTestAgent(t, fake, Config{})
	w := newTestWhistle(t, r)
	if err := w.Close(); err != nil {
		t.Fatalf("Close() error = %v", err)
	}
	if err := w.Close(); err != nil {
		t.Fatalf("second Close() error = %v", err)
	}
	ctx := context.Background()
	if _, err := w.Transcribe(ctx, nil, AudioOptions{}); !errors.Is(err, ErrClosed) {
		t.Fatalf("Transcribe() error = %v", err)
	}
	if _, err := w.Complete(ctx, a, nil, AudioOptions{}, 0); !errors.Is(err, ErrClosed) {
		t.Fatalf("Complete() error = %v", err)
	}
	if fake.loads != 0 {
		t.Fatal("closed Whistle loaded weights")
	}
}

func TestWhistleTranscribeGrowsBufferForLongClips(t *testing.T) {
	t.Parallel()
	fake := &fakeNative{}
	_, r := newTestAgent(t, fake, Config{})
	w := newTestWhistle(t, r)
	var capacities []int32
	r.api.transcribe = func(_ *float32, count int32, _, _ *byte, _ int32, out []byte, capacity int32) int32 {
		if int(capacity) != len(out) {
			t.Fatalf("capacity %d != buffer %d", capacity, len(out))
		}
		capacities = append(capacities, capacity)
		copy(out, `{"text":"","language":""}`)
		return 0
	}
	ctx := context.Background()
	for _, seconds := range []int{10, 100, 20} {
		if _, err := w.Transcribe(ctx, make([]float32, seconds*SpeechSampleRate), AudioOptions{}); err != nil {
			t.Fatal(err)
		}
	}
	// Short clips use the default buffer; a long clip grows it and the
	// larger buffer is kept.
	want := []int32{DefaultSpeechBufferSize, 100 * speechOutputBytesPerSecond, 100 * speechOutputBytesPerSecond}
	if !reflect.DeepEqual(capacities, want) {
		t.Fatalf("capacities = %v, want %v", capacities, want)
	}
}

func TestWhistleEmbed(t *testing.T) {
	t.Parallel()
	fake := &fakeNative{}
	a, r := newTestAgent(t, fake, Config{})
	w := newTestWhistle(t, r)
	var calls int
	r.api.embedAudio = func(pcm *float32, samples int32, output []float32, capacity int32) int32 {
		if r.mu.TryLock() {
			r.mu.Unlock()
			t.Fatal("audio embedding outside shared mutex")
		}
		calls++
		if samples != 2 || !reflect.DeepEqual(unsafe.Slice(pcm, samples), []float32{0.5, -0.25}) {
			t.Fatal("incorrect audio embedding arguments")
		}
		if output == nil {
			if capacity != 0 {
				t.Fatal("size query has nonzero capacity")
			}
			return 3
		}
		copy(output, []float32{1, 2, 3})
		return 3
	}
	ctx := context.Background()
	features, err := w.Embed(ctx, []float32{0.5, -0.25})
	if err != nil || !reflect.DeepEqual(features, []float32{1, 2, 3}) || calls != 2 {
		t.Fatalf("Embed() = %v, %v; calls=%d", features, err, calls)
	}
	if r.active != a || fake.loads != 1 {
		t.Fatal("audio embedding altered the text conversation")
	}

	for _, pcm := range [][]float32{nil, {2}} {
		if _, err := w.Embed(ctx, pcm); err == nil {
			t.Fatalf("Embed(%v) accepted invalid audio", pcm)
		}
	}
	r.api.embedAudio = func(*float32, int32, []float32, int32) int32 { return -1 }
	r.api.lastError = func() string { return "embedding audio limit is 30 s" }
	var native *NativeError
	if _, err := w.Embed(ctx, []float32{0.5, -0.25}); !errors.As(err, &native) || native.Detail != "embedding audio limit is 30 s" {
		t.Fatalf("native failure = %v", err)
	}
	r.api.embedAudio = func(_ *float32, _ int32, output []float32, _ int32) int32 {
		if output == nil {
			return 3
		}
		return 2
	}
	if _, err := w.Embed(ctx, []float32{0.5}); err == nil || !strings.Contains(err.Error(), "length 2, want 3") {
		t.Fatalf("short write error = %v", err)
	}
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := w.Embed(canceled, []float32{0.5}); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled Embed() error = %v", err)
	}
	r.mu.Lock()
	r.stream = &Stream{}
	r.mu.Unlock()
	if _, err := w.Embed(ctx, []float32{0.5}); !errors.Is(err, ErrStreamActive) {
		t.Fatalf("Embed() during stream error = %v", err)
	}
	r.mu.Lock()
	r.stream = nil
	r.mu.Unlock()
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := w.Embed(ctx, []float32{0.5}); !errors.Is(err, ErrClosed) {
		t.Fatalf("closed Embed() error = %v", err)
	}
}

func testTokenizer(pieces ...string) []byte {
	data := make([]byte, 24)
	binary.LittleEndian.PutUint32(data, uint32(len(pieces)))
	for _, piece := range pieces {
		entry := make([]byte, 7)
		binary.LittleEndian.PutUint16(entry[5:], uint16(len(piece)))
		data = append(append(data, entry...), piece...)
	}
	return data
}

// testSpeechArchiveWithTokenizer stores a tokenizer as the raw tensor after
// the audio manifest.
func testSpeechArchiveWithTokenizer(pieces ...string) []byte {
	blob := testSpeechArchive()
	const directory, index = 196 + 28*4, 13 + 2*27
	tokenizer := testTokenizer(pieces...)
	record := blob[directory+(index+1)*44:]
	record[0], record[1] = 4, 0
	binary.LittleEndian.PutUint64(record[20:], uint64(len(blob)))
	binary.LittleEndian.PutUint64(record[28:], uint64(len(tokenizer)))
	return append(blob, tokenizer...)
}

func TestSpeechLanguages(t *testing.T) {
	t.Parallel()
	for name, test := range map[string]struct {
		pieces []string
		want   []string
	}{
		"published":       {[]string{"<|im_start|>", "<|im_end|>", "a", "b", "<|en|>", "<|de|>"}, []string{"en", "de"}},
		"specials reset":  {[]string{"<|pt|>", "word", "<|en|>"}, []string{"en"}},
		"trailing word":   {[]string{"<|en|>", "word"}, nil},
		"empty code":      {[]string{"<|en|>", "<||>"}, nil},
		"no vocabulary":   {nil, nil},
		"custom language": {[]string{"x", "<|pt-BR|>", "<|en|>"}, []string{"pt-BR", "en"}},
	} {
		blob := testSpeechArchiveWithTokenizer(test.pieces...)
		if weightsKind(blob) != modelSpeech {
			t.Fatalf("%s: archive is not a speech archive", name)
		}
		if got := speechLanguages(bytes.NewReader(blob), int64(len(blob))); !reflect.DeepEqual(got, test.want) {
			t.Fatalf("%s: speechLanguages() = %q, want %q", name, got, test.want)
		}
	}
	blob := testSpeechArchiveWithTokenizer("<|en|>")
	for size := range len(blob) {
		if got := speechLanguages(bytes.NewReader(blob[:size]), int64(size)); got != nil {
			t.Fatalf("truncated archive of %d bytes = %q", size, got)
		}
	}
	tokenizer := testTokenizer("<|en|>")
	binary.LittleEndian.PutUint32(tokenizer, math.MaxUint32)
	if got := tokenizerLanguages(tokenizer); got != nil {
		t.Fatalf("huge piece count = %q", got)
	}
	if got := speechLanguages(bytes.NewReader(testSpeechArchive()), int64(len(testSpeechArchive()))); got != nil {
		t.Fatalf("archive without tokenizer = %q", got)
	}
}

func FuzzSpeechLanguages(f *testing.F) {
	f.Add(testSpeechArchiveWithTokenizer("a", "<|en|>", "<|de|>"))
	f.Add(testSpeechArchive())
	f.Fuzz(func(t *testing.T, blob []byte) {
		for _, code := range speechLanguages(bytes.NewReader(blob), int64(len(blob))) {
			if code == "" {
				t.Fatal("empty language code")
			}
		}
	})
}

func TestWhistleLanguagesFromWeights(t *testing.T) {
	t.Parallel()
	fake := &fakeNative{}
	_, r := newTestAgent(t, fake, Config{})
	w := newTestWhistle(t, r)
	if got := w.Languages(); !reflect.DeepEqual(got, defaultSpeechLanguages) {
		t.Fatalf("default Languages() = %q", got)
	}
	w.Languages()[0] = "xx"
	if defaultSpeechLanguages[0] != "en" {
		t.Fatal("Languages() exposed the default list")
	}
	path := filepath.Join(t.TempDir(), "custom.cact")
	if err := os.WriteFile(path, testSpeechArchiveWithTokenizer("a", "<|pt|>", "<|en|>"), 0o600); err != nil {
		t.Fatal(err)
	}
	w.weightsPath, w.languages = path, readSpeechLanguages(path)
	if got := w.Languages(); !reflect.DeepEqual(got, []string{"pt", "en"}) {
		t.Fatalf("custom Languages() = %q", got)
	}
	ctx := context.Background()
	if _, err := w.Transcribe(ctx, []float32{0}, AudioOptions{Language: "pt"}); err != nil {
		t.Fatalf("custom language rejected: %v", err)
	}
	if _, err := w.Transcribe(ctx, []float32{0}, AudioOptions{Language: "de"}); err == nil || !strings.Contains(err.Error(), "want one of pt, en") {
		t.Fatalf("language outside the weights error = %v", err)
	}
	if _, err := w.Stream(AudioOptions{Language: "de"}); err == nil {
		t.Fatal("stream accepted a language outside the weights")
	}
	if readSpeechLanguages(filepath.Join(t.TempDir(), "missing.cact")) != nil {
		t.Fatal("missing weights returned languages")
	}
}

func TestWhistleCompleteRecordsTranscript(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	for _, test := range []struct {
		transcript string
		want       []string
	}{
		{"set it to 21", []string{"", "two", "set it to 21", "[{}]"}},
		{"", []string{"", "two", "", "[{}]"}},
	} {
		fake := &fakeNative{responses: [][]byte{
			[]byte(`{"type":"call","function_calls":[],"audio_text":"` + test.transcript + `"}`),
		}}
		runtime, agents, _ := conversationRuntime(t, fake, Config{System: "user: a"}, Config{System: "user: b"})
		a, b := agents[0], agents[1]
		w := newTestWhistle(t, runtime)
		if _, err := w.Complete(ctx, a, []float32{0}, AudioOptions{}, 1); err != nil {
			t.Fatal(err)
		}
		if _, err := b.Complete(ctx, "two", 1); err != nil {
			t.Fatal(err)
		}
		if _, err := a.Complete(ctx, "[{}]", 1); err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(fake.inputs, test.want) {
			t.Fatalf("transcript %q: inputs = %q, want %q", test.transcript, fake.inputs, test.want)
		}
	}
}

func TestWhistleCompleteRecordsUndecodableAndRejectedTurns(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	for _, test := range []struct {
		name     string
		rejected bool
		want     []string
	}{
		// An accepted turn whose response does not decode replays as empty.
		{"undecodable", false, []string{"", "two", "", "[{}]"}},
		// A rejected turn leaves the conversation as it was.
		{"rejected", true, []string{"", "two", "[{}]"}},
	} {
		fake := &fakeNative{}
		if !test.rejected {
			fake.responses = [][]byte{[]byte("not json")}
		}
		runtime, agents, fail := conversationRuntime(t, fake, Config{System: "user: a"}, Config{System: "user: b"})
		a, b := agents[0], agents[1]
		w := newTestWhistle(t, runtime)
		if test.rejected {
			*fail = func(input string) bool { return input == "" }
		}
		_, err := w.Complete(ctx, a, []float32{0}, AudioOptions{}, 1)
		*fail = nil
		if err == nil || !test.rejected && !strings.Contains(err.Error(), "decode response") {
			t.Fatalf("%s: Complete() error = %v", test.name, err)
		}
		if _, err := b.Complete(ctx, "two", 1); err != nil {
			t.Fatal(err)
		}
		if _, err := a.Complete(ctx, "[{}]", 1); err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(fake.inputs, test.want) {
			t.Fatalf("%s: inputs = %q, want %q", test.name, fake.inputs, test.want)
		}
	}
}

// TestNativeSilentTurn checks that a silent audio turn replays after a switch:
// the switched agent answers like one that sent the same turns alone.
func TestNativeSilentTurn(t *testing.T) {
	if os.Getenv("CACTUS_TEST_NATIVE") != "1" {
		t.Skip("set CACTUS_TEST_NATIVE=1 to test silent turns on the engine")
	}
	type city struct {
		City string `json:"city"`
	}
	type alarm struct {
		Hour int `json:"hour"`
	}
	ctx := context.Background()
	w, err := NewWhistle(ctx, WhistleConfig{})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = w.Close() })
	newAgent := func(tool Tool) *Agent {
		a, err := New(ctx, Config{Tools: []Tool{tool}, System: "date: 2026-11-23 Mon 10:00"})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = a.Close() })
		return a
	}
	weather := Tool{Schema: SchemaFor[city]("get_weather", "Get the current weather for a city.")}
	const query = "what's the weather in Oslo"
	silence := make([]float32, SpeechSampleRate)
	complete := func(a *Agent, text string) Response {
		t.Helper()
		response, err := a.Complete(ctx, text, 0)
		if err != nil {
			t.Fatalf("Complete(%q) error = %v", text, err)
		}
		return response
	}
	silent := func(a *Agent) {
		t.Helper()
		response, err := w.Complete(ctx, a, silence, AudioOptions{}, 0)
		if err != nil || response.AudioText != nil && *response.AudioText != "" {
			t.Fatalf("silent Complete() = %+v, %v, want no transcript", response, err)
		}
	}

	alone := newAgent(weather)
	silent(alone)
	expected := complete(alone, query)

	switched := newAgent(weather)
	silent(switched)
	complete(newAgent(Tool{Schema: SchemaFor[alarm]("set_alarm", "Set an alarm for an hour of the day.")}), "set an alarm for 7")
	got := complete(switched, query)
	if expected.Confidence == nil || got.Confidence == nil {
		t.Fatalf("confidence alone=%v switched=%v, want both", expected.Confidence, got.Confidence)
	}
	t.Logf("alone=%s %s %.4f switched=%s %s %.4f", expected.Type, callsJSON(expected.FunctionCalls), *expected.Confidence,
		got.Type, callsJSON(got.FunctionCalls), *got.Confidence)
	if got.Type != expected.Type || callsJSON(got.FunctionCalls) != callsJSON(expected.FunctionCalls) ||
		math.Abs(*got.Confidence-*expected.Confidence) > 1e-6 {
		t.Fatal("the switched agent answered differently")
	}
}
