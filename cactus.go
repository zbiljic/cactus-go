// Package cactus provides Go access to the Cactus on-device models: Needle
// tool calling, Whistle speech and Mirage vision.
package cactus

import (
	"context"
	"encoding/json"
	"time"
)

const (
	// DefaultGeneration is used when no generation or custom weights are selected.
	DefaultGeneration = 3
	// DefaultMaxSteps is the default maximum number of tool-calling rounds.
	DefaultMaxSteps = 8
	// DefaultMaxNewTokens is the default generation limit for each completion.
	DefaultMaxNewTokens = 512
	// DefaultBufferSize is the default native response buffer size.
	DefaultBufferSize = 64 * 1024
)

// ResponseType identifies the action returned by Needle.
type ResponseType string

const (
	ResponseCall    ResponseType = "call"
	ResponseRespond ResponseType = "respond"
	ResponseRefuse  ResponseType = "refuse"
	ResponseText    ResponseType = "text"
)

// StopReason says why Run stopped.
type StopReason string

const (
	// StopDone means the model answered without calls, including a refusal.
	StopDone StopReason = "done"
	// StopRepeated means the last turn calls a tool an earlier turn executed.
	StopRepeated StopReason = "repeated"
	// StopTruncated means the last turn ran out of max new tokens.
	StopTruncated StopReason = "truncated"
	// StopMaxSteps means the steps ran out with the last turn's calls unexecuted.
	StopMaxSteps StopReason = "max_steps"
	// StopRejected means validation rejected the last turn; Run also returns
	// the error.
	StopRejected StopReason = "rejected"
)

// FunctionCall is a tool invocation selected by the model.
type FunctionCall struct {
	Name      string          `json:"name"`
	Arguments json.RawMessage `json:"arguments"`
}

// Validation contains the engine's warnings and the rules it applied.
type Validation struct {
	Ungrounded []string `json:"ungrounded"`
	Negation   bool     `json:"negation"`
	// Rules names the engine rules that changed the answer.
	Rules []string `json:"rules,omitempty"`
}

// Response is the structured response envelope returned by Needle.
type Response struct {
	Type          ResponseType   `json:"type"`
	Success       bool           `json:"success"`
	Error         *string        `json:"error"`
	ErrorCode     *string        `json:"error_code"`
	FunctionCalls []FunctionCall `json:"function_calls"`
	// SuppressedCalls are withheld by the engine and must not be executed automatically.
	SuppressedCalls []FunctionCall  `json:"suppressed_calls,omitempty"`
	Reasoning       string          `json:"reasoning"`
	Confidence      *float64        `json:"confidence"`
	PrefillTPS      float64         `json:"prefill_tps"`
	DecodeTPS       float64         `json:"decode_tps"`
	PeakRAMMB       float64         `json:"peak_ram_mb"`
	Results         []any           `json:"results,omitempty"`
	StopReason      StopReason      `json:"stop_reason,omitempty"` // set only by Run
	Validation      *Validation     `json:"validation,omitempty"`
	AudioText       *string         `json:"audio_text,omitempty"`
	AudioLanguage   *string         `json:"audio_language,omitempty"`
	AudioWords      []WordTimestamp `json:"audio_words,omitempty"`
	AudioTTFTMS     *float64        `json:"audio_ttft_ms,omitempty"`
	AudioDecodeTPS  *float64        `json:"audio_decode_tps,omitempty"`
}

// ToolSchema describes a function that the model may call.
type ToolSchema struct {
	Name        string `json:"name"`
	Description string `json:"description,omitempty"`
	// Parameters is the JSON Schema object of the arguments; empty or null
	// means none. The engine receives it as written, key order included, and
	// the model reads that order. Write type, properties and required, in
	// that order; within a property, type, then enum or items, description
	// and constraints. SchemaFor writes this order.
	Parameters json.RawMessage `json:"parameters"`
	// Triggers opt into native regex routing and can bypass the confidence floor.
	Triggers []string `json:"triggers,omitempty"`
}

// ToolHandler executes a model-selected function call.
type ToolHandler func(context.Context, json.RawMessage) (any, error)

// Tool pairs a JSON schema with an optional Go implementation. A tool without
// a handler can be used with Complete, while Run reports it as unknown if the
// model selects it.
type Tool struct {
	Schema  ToolSchema
	Handler ToolHandler
}

// Config configures an Agent.
type Config struct {
	Tools  []Tool
	System string
	// Stateless resets the conversation before each Complete or Run request.
	// Run preserves context between tool rounds. The default is stateful; use
	// stateful mode for manual tool loops that continue through Complete.
	Stateless bool
	// AutoDate puts the local date fact (see DateFact) in front of System, or
	// a "date" member first in a JSON object of facts, unless System already
	// carries a date. The date is taken when the agent is created, at the first
	// request after creation or Reset, and on every stateless request; it does
	// not change within a conversation.
	AutoDate bool
	// Generation selects 2 or 3. Zero defaults to 3; WeightsPath takes precedence.
	Generation int
	// WeightsPath selects custom .cact weights and determines the generation.
	// Custom Needle 3 weights retain confidence when their archive carries a
	// recognized confidence head; other custom weights report nil. The header
	// and model-kind metadata are checked before loading. Remaining model bytes
	// and engine revision compatibility are validated by the native loader.
	WeightsPath   string
	ToolIndexPath string
	BufferSize    int

	// LibraryPath selects a trusted shared library for the selected generation.
	// When empty, New checks the variables named by LibraryPathEnv
	// (CACTUS_LIB_PATH for generation 3; NEEDLE2_LIB_PATH, then
	// NEEDLE_LIB_PATH for generation 2), then fetches the engine.
	LibraryPath string
	// CacheDir overrides the engine and base-weight download directory.
	CacheDir string

	// now replaces time.Now in tests.
	now func() time.Time
}

// Agent is a Needle conversation bound to a process-global native runtime.
// Create one with New. Methods are safe for concurrent use; native calls for
// one generation are serialized. Each agent keeps its own conversation: after
// another agent of its generation was created or ran, its next request first
// sends its turns since the last Reset again.
type Agent struct {
	runtime       *processRuntime
	generation    int
	tuned         bool
	calibrated    bool
	stateless     bool
	handlers      map[string]ToolHandler
	system        []byte
	facts         string
	autoDate      bool
	now           func() time.Time
	tools         []byte
	weightsPath   string
	toolIndexPath []byte
	buffer        []byte
	closed        bool
	// history holds the turns the engine accepted since the conversation
	// started, guarded by the runtime mutex.
	history []turn
}

// turn is an input the engine accepted, kept NUL-terminated for replay.
type turn struct {
	input        []byte
	maxNewTokens int32
}
