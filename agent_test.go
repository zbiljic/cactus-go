package cactus

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"
	"unsafe"
)

type fakeNative struct {
	initCode     int32
	completeCode int32
	loadCode     int32
	responses    [][]byte
	inputs       []string
	tokens       []int32
	systems      []string
	tools        []string
	indexes      []*string
	loaded       []byte
	loads        int
	resets       int
}

func (f *fakeNative) api() *nativeAPI {
	return &nativeAPI{
		init: func(system, tools, index *byte) int32 {
			f.systems = append(f.systems, readCString(system))
			f.tools = append(f.tools, readCString(tools))
			if index == nil {
				f.indexes = append(f.indexes, nil)
			} else {
				value := readCString(index)
				f.indexes = append(f.indexes, &value)
			}
			return f.initCode
		},
		complete: func(input *byte, tokens int32, output []byte, _ int32) int32 {
			f.inputs = append(f.inputs, readCString(input))
			f.tokens = append(f.tokens, tokens)
			if len(f.responses) > 0 {
				copy(output, f.responses[0])
				f.responses = f.responses[1:]
			}
			return f.completeCode
		},
		reset: func() { f.resets++ },
		load: func(blob []byte, size uint64) int32 {
			f.loads++
			f.loaded = append([]byte(nil), blob[:size]...)
			return f.loadCode
		},
	}
}

func newTestAgent(t *testing.T, fake *fakeNative, config Config) (*Agent, *processRuntime) {
	t.Helper()
	prepared, err := prepareAgent(config)
	if err != nil {
		t.Fatalf("prepareAgent() error = %v", err)
	}
	runtime := &processRuntime{api: fake.api(), libraryPath: "test"}
	prepared.runtime = runtime
	runtime.mu.Lock()
	err = runtime.bindLocked(prepared)
	runtime.mu.Unlock()
	if err != nil {
		t.Fatalf("bindLocked() error = %v", err)
	}
	return prepared, runtime
}

func TestPrepareAgentConfiguresNativeSession(t *testing.T) {
	t.Parallel()

	fake := &fakeNative{}
	tool := Tool{
		Schema:  ToolSchema{Name: "weather", Description: "Get the weather."},
		Handler: func(context.Context, json.RawMessage) (any, error) { return nil, nil },
	}
	agent, _ := newTestAgent(t, fake, Config{
		Tools:         []Tool{tool},
		System:        "device: phone",
		ToolIndexPath: "tools.idx",
	})
	if agent == nil {
		t.Fatal("agent is nil")
	}
	if fake.systems[0] != "device: phone" {
		t.Fatalf("system = %q", fake.systems[0])
	}
	if fake.indexes[0] == nil || *fake.indexes[0] != "tools.idx" {
		t.Fatalf("tool index = %#v", fake.indexes[0])
	}
	var schemas []ToolSchema
	if err := json.Unmarshal([]byte(fake.tools[0]), &schemas); err != nil {
		t.Fatalf("tools JSON error = %v", err)
	}
	if len(schemas) != 1 || schemas[0].Name != "weather" {
		t.Fatalf("tools = %#v", schemas)
	}
	if got := string(schemas[0].Parameters); got != `{"type":"object","properties":{}}` {
		t.Fatalf("default parameters = %s", got)
	}
}

func TestPrepareAgentSerializesToolTriggers(t *testing.T) {
	t.Parallel()
	for _, test := range []struct {
		name     string
		triggers []string
	}{
		{name: "unset"},
		{name: "empty", triggers: []string{}},
		{name: "patterns", triggers: []string{`\bweather\b`, `\bforecast\b`}},
	} {
		t.Run(test.name, func(t *testing.T) {
			fake := &fakeNative{}
			tool := NewTool[typedToolArguments, typedToolResult]("weather", "Get the weather.", nil)
			tool.Schema.Triggers = test.triggers
			newTestAgent(t, fake, Config{Tools: []Tool{tool}})
			var schemas []map[string]json.RawMessage
			if err := json.Unmarshal([]byte(fake.tools[0]), &schemas); err != nil {
				t.Fatal(err)
			}
			if len(schemas) != 1 {
				t.Fatalf("tools = %s, want one tool", fake.tools[0])
			}
			raw, exists := schemas[0]["triggers"]
			if len(test.triggers) == 0 {
				if exists {
					t.Fatalf("unset triggers were serialized: %s", fake.tools[0])
				}
				return
			}
			var triggers []string
			if err := json.Unmarshal(raw, &triggers); err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(triggers, test.triggers) {
				t.Fatalf("triggers = %#v, want %#v", triggers, test.triggers)
			}
		})
	}
}

func TestPrepareAgentValidatesConfig(t *testing.T) {
	t.Parallel()

	handler := func(context.Context, json.RawMessage) (any, error) { return nil, nil }
	tests := []struct {
		name   string
		config Config
		want   string
	}{
		{name: "empty tool name", config: Config{Tools: []Tool{{Handler: handler}}}},
		{name: "duplicate tool", config: Config{Tools: []Tool{
			{Schema: ToolSchema{Name: "one"}},
			{Schema: ToolSchema{Name: "one"}},
		}}},
		{name: "invalid schema", config: Config{Tools: []Tool{{
			Schema: ToolSchema{Name: "bad", Parameters: json.RawMessage(`{"type":`)},
		}}}, want: `cactus: tool "bad": parameters are not valid JSON`},
		{name: "array schema", config: Config{Tools: []Tool{{
			Schema: ToolSchema{Name: "list", Parameters: json.RawMessage(` []`)},
		}}}, want: `cactus: tool "list": parameters are not a JSON object`},
		{name: "non-JSON whitespace", config: Config{Tools: []Tool{{
			Schema: ToolSchema{Name: "nbsp", Parameters: json.RawMessage("\u00a0{}")},
		}}}, want: `cactus: tool "nbsp": parameters are not valid JSON`},
		{name: "small buffer", config: Config{BufferSize: 1}},
		{name: "large buffer", config: Config{BufferSize: int(^uint32(0))}},
		{name: "NUL system", config: Config{System: "bad\x00value"}},
		{name: "invalid generation", config: Config{Generation: 4}},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()
			_, err := prepareAgent(test.config)
			if err == nil || test.want != "" && err.Error() != test.want {
				t.Fatalf("prepareAgent() error = %v, want %q", err, test.want)
			}
		})
	}
}

func TestPrepareAgentDefaultsEmptyParameters(t *testing.T) {
	t.Parallel()

	for _, parameters := range []string{"", " ", "null", " null\n"} {
		fake := &fakeNative{}
		newTestAgent(t, fake, Config{Tools: []Tool{{Schema: ToolSchema{Name: "ping", Parameters: json.RawMessage(parameters)}}}})
		if want := `[{"name":"ping","parameters":{"type":"object","properties":{}}}]`; fake.tools[0] != want {
			t.Errorf("parameters %q: tools JSON = %s", parameters, fake.tools[0])
		}
	}
}

func TestCompleteDecodesResponseAndDefaultsTokenLimit(t *testing.T) {
	t.Parallel()

	fake := &fakeNative{responses: [][]byte{[]byte(`{"type":"call","success":true,"function_calls":[{"name":"weather","arguments":{"city":"Paris"}}],"confidence":0.94}`)}}
	agent, _ := newTestAgent(t, fake, Config{})
	response, err := agent.Complete(context.Background(), "weather in Paris", 0)
	if err != nil {
		t.Fatalf("Complete() error = %v", err)
	}
	if response.Type != ResponseCall || len(response.FunctionCalls) != 1 {
		t.Fatalf("Complete() response = %#v", response)
	}
	if fake.tokens[0] != DefaultMaxNewTokens {
		t.Fatalf("max tokens = %d, want %d", fake.tokens[0], DefaultMaxNewTokens)
	}
}

func TestCompleteStateless(t *testing.T) {
	t.Parallel()
	for _, stateless := range []bool{false, true} {
		t.Run(map[bool]string{false: "stateful", true: "stateless"}[stateless], func(t *testing.T) {
			fake := &fakeNative{responses: [][]byte{
				[]byte(`{"type":"respond"}`), []byte(`{"type":"respond"}`),
			}}
			a, runtime := newTestAgent(t, fake, Config{Stateless: stateless})
			reset := runtime.api.reset
			runtime.api.reset = func() {
				if runtime.active != a {
					t.Fatal("reset before binding agent")
				}
				if runtime.mu.TryLock() {
					runtime.mu.Unlock()
					t.Fatal("reset outside runtime lock")
				}
				reset()
			}
			for i, query := range []string{"first", "second"} {
				// Exercise rebinding as well as an already active agent.
				if i == 0 {
					runtime.active = nil
				}
				if _, err := a.Complete(context.Background(), query, 0); err != nil {
					t.Fatal(err)
				}
				want := 0
				if stateless {
					want = i + 1
				}
				if fake.resets != want {
					t.Fatalf("reset calls = %d, want %d", fake.resets, want)
				}
			}
		})
	}
}

func TestStatelessInvalidRequestsDoNotReset(t *testing.T) {
	t.Parallel()
	for _, method := range []string{"Complete", "Run"} {
		for _, input := range []struct {
			name, text    string
			tokens, steps int
			cancel        bool
		}{
			{name: "canceled", cancel: true},
			{name: "NUL", text: "bad\x00input"},
			{name: "negative tokens", tokens: -1},
			{name: "overflow tokens", tokens: int(^uint32(0))},
			{name: "negative steps", steps: -1},
		} {
			if method == "Complete" && input.steps != 0 {
				continue
			}
			t.Run(method+"/"+input.name, func(t *testing.T) {
				fake := &fakeNative{}
				a, runtime := newTestAgent(t, fake, Config{Stateless: true})
				runtime.active = nil
				ctx, cancel := context.WithCancel(context.Background())
				defer cancel()
				if input.cancel {
					cancel()
				}
				var err error
				if method == "Complete" {
					_, err = a.Complete(ctx, input.text, input.tokens)
				} else {
					_, err = a.Run(ctx, input.text, input.steps, input.tokens)
				}
				if err == nil || fake.resets != 0 || len(fake.inputs) != 0 || len(fake.systems) != 1 || runtime.active != nil {
					t.Fatalf("error=%v resets=%d completions=%d initializations=%d active=%v",
						err, fake.resets, len(fake.inputs), len(fake.systems), runtime.active != nil)
				}
			})
		}
	}
}

func TestCompleteErrors(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name       string
		fake       *fakeNative
		config     Config
		input      string
		maxTokens  int
		cancel     bool
		wantPhrase string
	}{
		{name: "native failure", fake: &fakeNative{completeCode: -3}, wantPhrase: "code -3"},
		{name: "invalid JSON", fake: &fakeNative{responses: [][]byte{[]byte("invalid")}}, wantPhrase: "decode response"},
		{name: "missing type", fake: &fakeNative{responses: [][]byte{[]byte(`{"success":true}`)}}, wantPhrase: "response type"},
		{name: "short buffer", fake: &fakeNative{responses: [][]byte{[]byte(`12345678`)}}, config: Config{BufferSize: 8}, wantPhrase: "exceeds buffer"},
		{name: "NUL input", fake: &fakeNative{}, input: "bad\x00input", wantPhrase: "contains NUL"},
		{name: "negative tokens", fake: &fakeNative{}, maxTokens: -1, wantPhrase: "invalid max new tokens"},
		{name: "canceled", fake: &fakeNative{}, cancel: true, wantPhrase: "context canceled"},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()
			agent, _ := newTestAgent(t, test.fake, test.config)
			ctx := context.Background()
			if test.cancel {
				canceled, cancel := context.WithCancel(ctx)
				cancel()
				ctx = canceled
			}
			_, err := agent.Complete(ctx, test.input, test.maxTokens)
			if err == nil || !strings.Contains(err.Error(), test.wantPhrase) {
				t.Fatalf("Complete() error = %v, want %q", err, test.wantPhrase)
			}
		})
	}
}

func TestCompleteNativeErrorDetail(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name      string
		code      int32
		response  []byte
		config    Config
		wantError string
	}{
		{
			name:      "ordinary diagnostic",
			code:      -3,
			response:  []byte("  native failure  "),
			wantError: "cactus: complete failed with code -3: native failure",
		},
		{
			name:      "detail stops at NUL",
			code:      -4,
			response:  []byte("native failure\x00ignored"),
			wantError: "cactus: complete failed with code -4: native failure",
		},
		{
			name:      "fully occupied buffer",
			code:      -5,
			response:  []byte("bounded"),
			config:    Config{BufferSize: len("bounded")},
			wantError: "cactus: complete failed with code -5: bounded",
		},
		{
			name:      "empty detail",
			code:      -6,
			response:  []byte("\x00ignored"),
			wantError: "cactus: complete failed with code -6",
		},
		{
			name:      "whitespace detail",
			code:      -7,
			response:  []byte(" \t\n\x00ignored"),
			wantError: "cactus: complete failed with code -7",
		},
		{
			name:      "invalid UTF-8",
			code:      -8,
			response:  []byte("bad\xfftext"),
			wantError: "cactus: complete failed with code -8: bad�text",
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			fake := &fakeNative{completeCode: test.code, responses: [][]byte{test.response}}
			agent, _ := newTestAgent(t, fake, test.config)
			response, err := agent.Complete(context.Background(), "test", 1)
			if err == nil || err.Error() != test.wantError {
				t.Fatalf("Complete() error = %v, want %q", err, test.wantError)
			}
			if !reflect.DeepEqual(response, Response{}) {
				t.Fatalf("Complete() response = %#v, want empty response", response)
			}
		})
	}

	t.Run("clears stale response", func(t *testing.T) {
		fake := &fakeNative{responses: [][]byte{[]byte(`{"type":"respond"}`)}}
		agent, _ := newTestAgent(t, fake, Config{})
		response, err := agent.Complete(context.Background(), "first", 1)
		if err != nil || response.Type != ResponseRespond {
			t.Fatalf("first Complete() = %#v, %v", response, err)
		}
		fake.completeCode = -9
		response, err = agent.Complete(context.Background(), "second", 1)
		if err == nil || err.Error() != "cactus: complete failed with code -9" {
			t.Fatalf("second Complete() error = %v", err)
		}
		if !reflect.DeepEqual(response, Response{}) {
			t.Fatalf("second Complete() response = %#v, want empty response", response)
		}
	})
}

func TestNativeLastErrorDiagnostics(t *testing.T) {
	for _, operation := range []string{"complete", "initialize", "load weights"} {
		for _, detail := range []string{" native\xffdetail ", ""} {
			t.Run(operation+"/"+detail, func(t *testing.T) {
				fake := &fakeNative{}
				a, runtime := newTestAgent(t, fake, Config{})
				runtime.api.lastError = func() string {
					if runtime.mu.TryLock() {
						runtime.mu.Unlock()
						t.Fatal("last error read outside runtime lock")
					}
					return detail
				}
				var err error
				switch operation {
				case "complete":
					fake.completeCode = -7
					fake.responses = [][]byte{[]byte("buffer detail")}
					_, err = a.Complete(context.Background(), "hello", 1)
				case "initialize":
					fake.initCode = -7
					runtime.active = nil
					err = a.Reset(context.Background())
				case "load weights":
					a.weightsPath = filepath.Join(t.TempDir(), "weights.cact")
					if err := os.WriteFile(a.weightsPath, testHeadArchive(nil, false), 0o600); err != nil {
						t.Fatal(err)
					}
					fake.loadCode = -7
					runtime.active = nil
					err = a.Reset(context.Background())
				}
				want := "cactus: " + operation + " failed with code -7"
				if detail != "" {
					want += ": native�detail"
				} else if operation == "complete" {
					want += ": buffer detail"
				}
				if err == nil || err.Error() != want {
					t.Fatalf("error = %v, want %q", err, want)
				}
			})
		}
	}
}

func TestRunExecutesToolsUntilResponse(t *testing.T) {
	t.Parallel()

	fake := &fakeNative{responses: [][]byte{
		[]byte(`{"type":"call","function_calls":[{"name":"weather","arguments":{"city":"Lagos"}}]}`),
		[]byte(`{"type":"respond","function_calls":[]}`),
	}}
	tool := Tool{
		Schema: ToolSchema{Name: "weather"},
		Handler: func(_ context.Context, arguments json.RawMessage) (any, error) {
			var input struct {
				City string `json:"city"`
			}
			if err := json.Unmarshal(arguments, &input); err != nil {
				return nil, err
			}
			return map[string]any{"city": input.City, "temp_c": 27}, nil
		},
	}
	agent, _ := newTestAgent(t, fake, Config{Tools: []Tool{tool}})
	response, err := agent.Run(context.Background(), "weather in Lagos", 0, 0)
	if err != nil {
		t.Fatalf("Run() error = %v", err)
	}
	if response.Type != ResponseRespond || len(response.Results) != 1 {
		t.Fatalf("Run() response = %#v", response)
	}
	if got, want := fake.inputs[1], `[{"city":"Lagos","temp_c":27}]`; got != want {
		t.Fatalf("tool result input = %s, want %s", got, want)
	}
}

func TestRunStatelessPreservesToolRounds(t *testing.T) {
	t.Parallel()
	ok := func(context.Context, json.RawMessage) (any, error) {
		return "ok", nil
	}
	for _, stateless := range []bool{false, true} {
		t.Run(map[bool]string{false: "stateful", true: "stateless"}[stateless], func(t *testing.T) {
			fake := &fakeNative{responses: [][]byte{
				[]byte(`{"type":"call","function_calls":[{"name":"ping","arguments":{}}]}`),
				[]byte(`{"type":"call","function_calls":[{"name":"pong","arguments":{}}]}`),
				[]byte(`{"type":"respond"}`),
			}}
			a, runtime := newTestAgent(t, fake, Config{
				Stateless: stateless,
				Tools: []Tool{
					{Schema: ToolSchema{Name: "ping"}, Handler: ok},
					{Schema: ToolSchema{Name: "pong"}, Handler: ok},
				},
			})
			wantResets := 0
			if stateless {
				wantResets = 1
			}
			complete := runtime.api.complete
			runtime.api.complete = func(input *byte, tokens int32, output []byte, capacity int32) int32 {
				if fake.resets != wantResets {
					t.Fatalf("reset calls before completion = %d, want %d", fake.resets, wantResets)
				}
				return complete(input, tokens, output, capacity)
			}
			response, err := a.Run(context.Background(), "ping twice", 0, 0)
			if err != nil {
				t.Fatal(err)
			}
			if response.Type != ResponseRespond || !reflect.DeepEqual(response.Results, []any{"ok", "ok"}) {
				t.Fatalf("Run() response = %#v", response)
			}
			if !reflect.DeepEqual(fake.inputs, []string{"ping twice", `["ok"]`, `["ok"]`}) || fake.resets != wantResets {
				t.Fatalf("inputs=%#v resets=%d, want %d", fake.inputs, fake.resets, wantResets)
			}
		})
	}
}

func TestRunReportsToolErrors(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name      string
		callName  string
		tool      Tool
		wantInput string
		wantError string
	}{
		{
			name:      "unknown tool",
			callName:  "missing",
			tool:      Tool{Schema: ToolSchema{Name: "known"}},
			wantInput: `[{"error":"unknown tool: missing"}]`,
			wantError: "unknown tool: missing",
		},
		{
			name:     "handler failure",
			callName: "known",
			tool: Tool{Schema: ToolSchema{Name: "known"}, Handler: func(context.Context, json.RawMessage) (any, error) {
				return nil, errors.New("offline")
			}},
			wantInput: `[{"error":"offline"}]`,
			wantError: "offline",
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()
			call, _ := json.Marshal(map[string]any{
				"type":           "call",
				"function_calls": []any{map[string]any{"name": test.callName, "arguments": map[string]any{}}},
			})
			fake := &fakeNative{responses: [][]byte{call, []byte(`{"type":"respond"}`)}}
			agent, _ := newTestAgent(t, fake, Config{Tools: []Tool{test.tool}})
			response, err := agent.Run(context.Background(), "query", 1, 1)
			if err != nil {
				t.Fatalf("Run() error = %v", err)
			}
			if fake.inputs[1] != test.wantInput {
				t.Fatalf("tool error input = %s, want %s", fake.inputs[1], test.wantInput)
			}
			wantResult := []any{map[string]string{"error": test.wantError}}
			if !reflect.DeepEqual(response.Results, wantResult) {
				t.Fatalf("Run() results = %#v, want %#v", response.Results, wantResult)
			}
		})
	}
}

func TestRunValidation(t *testing.T) {
	t.Parallel()

	call := func(name, arguments string, validation string) []byte {
		return []byte(`{"type":"call","function_calls":[{"name":"` + name +
			`","arguments":` + arguments + `}]` + validation + `}`)
	}
	validCall := call("tool", `{}`, "")
	tests := []struct {
		name           string
		responses      [][]byte
		maxSteps       int
		wantError      string
		wantHandlers   int
		wantCompletes  int
		wantQueued     int
		wantResults    int
		wantValidation *Validation
	}{
		{
			name:          "nil validation",
			responses:     [][]byte{validCall, []byte(`{"type":"respond"}`)},
			maxSteps:      1,
			wantHandlers:  1,
			wantCompletes: 2,
			wantResults:   1,
		},
		{
			name: "negation",
			responses: [][]byte{
				call("tool", `{}`, `,"confidence":0.933,"validation":{"negation":true}`),
			},
			wantError:      "negation",
			wantCompletes:  1,
			wantValidation: &Validation{Negation: true},
		},
		{
			name: "flagged number written in query",
			responses: [][]byte{
				call("tool", `{"total":1200}`, `,"validation":{"ungrounded":["tool.total"]}`),
			},
			wantError:      "tool.total",
			wantCompletes:  1,
			wantValidation: &Validation{Ungrounded: []string{"tool.total"}},
		},
		{
			name: "flagged string",
			responses: [][]byte{
				call("tool", `{"total":"1200"}`, `,"validation":{"ungrounded":["tool.total"]}`),
			},
			wantError:      "tool.total",
			wantCompletes:  1,
			wantValidation: &Validation{Ungrounded: []string{"tool.total"}},
		},
		{
			name: "unknown field on empty calls",
			responses: [][]byte{
				[]byte(`{"type":"call","function_calls":[],"validation":{"ungrounded":["unknown.path"]}}`),
			},
			wantError:      "unknown.path",
			wantCompletes:  1,
			wantValidation: &Validation{Ungrounded: []string{"unknown.path"}},
		},
		{
			name: "warning on response envelope",
			responses: [][]byte{
				[]byte(`{"type":"respond","validation":{"negation":true}}`),
			},
			wantError:      "negation",
			wantCompletes:  1,
			wantValidation: &Validation{Negation: true},
		},
		{
			name: "two calls whole turn rejected",
			responses: [][]byte{
				[]byte(`{"type":"call","function_calls":[{"name":"tool","arguments":{}},{"name":"tool","arguments":{}}],"validation":{"ungrounded":["tool.value"]}}`),
			},
			wantError:      "tool.value",
			wantCompletes:  1,
			wantValidation: &Validation{Ungrounded: []string{"tool.value"}},
		},
		{
			name: "prior results retained and retry untouched",
			responses: [][]byte{
				validCall,
				call("tool", `{}`, `,"validation":{"negation":true}`),
				[]byte(`{"type":"respond"}`),
			},
			maxSteps:       2,
			wantError:      "negation",
			wantHandlers:   1,
			wantCompletes:  2,
			wantQueued:     1,
			wantResults:    1,
			wantValidation: &Validation{Negation: true},
		},
		{
			name: "flagged number written in query in later round",
			responses: [][]byte{
				validCall,
				call("next", `{"total":1200}`, `,"validation":{"ungrounded":["next.total"]}`),
				[]byte(`{"type":"respond"}`),
			},
			maxSteps:       2,
			wantError:      "next.total",
			wantHandlers:   1,
			wantCompletes:  2,
			wantQueued:     1,
			wantResults:    1,
			wantValidation: &Validation{Ungrounded: []string{"next.total"}},
		},
		{
			name: "final completion after max steps rejected",
			responses: [][]byte{
				validCall,
				[]byte(`{"type":"respond","validation":{"ungrounded":["final.answer"]}}`),
			},
			maxSteps:       1,
			wantError:      "final.answer",
			wantHandlers:   1,
			wantCompletes:  2,
			wantResults:    1,
			wantValidation: &Validation{Ungrounded: []string{"final.answer"}},
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()
			fake := &fakeNative{responses: append([][]byte(nil), test.responses...)}
			handlers := 0
			handler := func(context.Context, json.RawMessage) (any, error) {
				handlers++
				return "ok", nil
			}
			agent, _ := newTestAgent(t, fake, Config{
				Tools: []Tool{
					{Schema: ToolSchema{Name: "tool"}, Handler: handler},
					{Schema: ToolSchema{Name: "next"}, Handler: handler},
				},
			})
			response, err := agent.Run(context.Background(), "$1,200.00 and order ID 1200", test.maxSteps, 1)
			if (test.wantError == "") != (err == nil) || err != nil &&
				(!strings.Contains(err.Error(), "cactus: run:") ||
					!strings.Contains(err.Error(), test.wantError)) {
				t.Fatalf("Run() error = %v, want %q", err, test.wantError)
			}
			if handlers != test.wantHandlers || len(fake.inputs) != test.wantCompletes ||
				len(fake.responses) != test.wantQueued || len(response.Results) != test.wantResults {
				t.Fatalf("handlers=%d completes=%d queued=%d results=%#v",
					handlers, len(fake.inputs), len(fake.responses), response.Results)
			}
			if !reflect.DeepEqual(response.Validation, test.wantValidation) {
				t.Fatalf("validation = %#v, want %#v", response.Validation, test.wantValidation)
			}
			var wantResponse Response
			if err := json.Unmarshal(test.responses[test.wantCompletes-1], &wantResponse); err != nil {
				t.Fatal(err)
			}
			wantResponse.StopReason = StopDone
			if test.wantError != "" {
				wantResponse.StopReason = StopRejected
			}
			wantResponse.Results = make([]any, test.wantResults)
			for i := range wantResponse.Results {
				wantResponse.Results[i] = "ok"
			}
			if !reflect.DeepEqual(response, wantResponse) {
				t.Fatalf("Run() response = %#v, want %#v", response, wantResponse)
			}
		})
	}
}

func TestReset(t *testing.T) {
	t.Parallel()

	fake := &fakeNative{}
	agent, _ := newTestAgent(t, fake, Config{})
	if err := agent.Reset(context.Background()); err != nil {
		t.Fatalf("Reset() error = %v", err)
	}
	if fake.resets != 1 {
		t.Fatalf("reset calls = %d, want 1", fake.resets)
	}
}

func TestRuntimeRebindsAgents(t *testing.T) {
	t.Parallel()

	fake := &fakeNative{}
	runtime := &processRuntime{api: fake.api(), libraryPath: "test"}
	first, err := prepareAgent(Config{System: "user: first"})
	if err != nil {
		t.Fatal(err)
	}
	second, err := prepareAgent(Config{System: "user: second"})
	if err != nil {
		t.Fatal(err)
	}
	first.runtime, second.runtime = runtime, runtime
	fake.responses = [][]byte{[]byte(`{"type":"respond"}`), []byte(`{"type":"respond"}`)}
	if _, err := first.Complete(context.Background(), "one", 1); err != nil {
		t.Fatal(err)
	}
	if _, err := second.Complete(context.Background(), "two", 1); err != nil {
		t.Fatal(err)
	}
	if got, want := fake.systems, []string{"user: first", "user: second"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("initialized systems = %#v, want %#v", got, want)
	}
}

func TestRuntimeRetainsTunedWeights(t *testing.T) {
	t.Parallel()

	weightsPath := t.TempDir() + "/tuned.cact"
	weights := append([]byte{0x83, 0x2a, 0xe1, 0x05}, []byte("weights")...)
	if err := os.WriteFile(weightsPath, weights, 0o600); err != nil {
		t.Fatal(err)
	}
	fake := &fakeNative{}
	runtime := &processRuntime{api: fake.api(), libraryPath: "test"}
	tuned, err := prepareAgent(Config{WeightsPath: weightsPath})
	if err != nil {
		t.Fatal(err)
	}
	tuned.runtime = runtime
	runtime.mu.Lock()
	err = runtime.bindLocked(tuned)
	runtime.mu.Unlock()
	if err != nil {
		t.Fatalf("bind tuned agent: %v", err)
	}
	if !reflect.DeepEqual(fake.loaded, weights) || !reflect.DeepEqual(runtime.activeBlob, weights) {
		t.Fatalf("loaded weights = %q, retained = %q", fake.loaded, runtime.activeBlob)
	}
	if fake.loads != 1 {
		t.Fatalf("load calls = %d, want 1", fake.loads)
	}

	base, err := prepareAgent(Config{Generation: 2})
	if err != nil {
		t.Fatal(err)
	}
	base.runtime = runtime
	runtime.mu.Lock()
	err = runtime.bindLocked(base)
	runtime.mu.Unlock()
	if err == nil || !strings.Contains(err.Error(), "cannot be unloaded") {
		t.Fatalf("bind base agent error = %v", err)
	}
}

func TestRejectWeightsGeneration(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name      string
		blob      []byte
		missing   bool
		loadCode  int32
		wantError string
		wantLoads int
	}{
		{
			name:      "missing",
			missing:   true,
			wantError: "cactus: read weights:",
		},
		{
			name:      "empty",
			blob:      []byte{},
			wantError: "cactus: weights file is empty",
		},
		{
			name:      "one header byte",
			blob:      []byte{0x83},
			wantError: "cactus: weights header is truncated",
		},
		{
			name:      "two header bytes",
			blob:      []byte{0x83, 0x2a},
			wantError: "cactus: weights header is truncated",
		},
		{
			name:      "three header bytes",
			blob:      []byte{0x83, 0x2a, 0xe1},
			wantError: "cactus: weights header is truncated",
		},
		{
			name:      "unknown",
			blob:      []byte{0, 0, 0, 1},
			wantError: "cactus: unknown weights header 0x01000000",
		},
		{
			name:      "wrong byte order",
			blob:      []byte{0x05, 0xe1, 0x2a, 0x83},
			wantError: "cactus: unknown weights header 0x832ae105",
		},
		{
			name:      "load failure",
			blob:      []byte{0x83, 0x2a, 0xe1, 0x05, 1},
			loadCode:  -7,
			wantError: "cactus: load weights failed with code -7",
			wantLoads: 1,
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			dir := t.TempDir()
			weightsPath := dir + "/tuned.cact"
			if !test.missing {
				if err := os.WriteFile(weightsPath, test.blob, 0o600); err != nil {
					t.Fatal(err)
				}
			}
			fake := &fakeNative{loadCode: test.loadCode}
			runtime := &processRuntime{api: fake.api(), libraryPath: "test"}
			prepared, err := prepareAgent(Config{WeightsPath: weightsPath})
			if err == nil {
				prepared.runtime = runtime
				runtime.mu.Lock()
				err = runtime.bindLocked(prepared)
				runtime.mu.Unlock()
			}
			if err == nil || !strings.Contains(err.Error(), test.wantError) {
				t.Fatalf("bindLocked() error = %v, want %q", err, test.wantError)
			}
			if test.missing && !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("bindLocked() error = %v, want wrapped os.ErrNotExist", err)
			}
			if fake.loads != test.wantLoads || len(fake.systems) != 0 {
				t.Fatalf(
					"load calls = %d, init calls = %d, want %d, 0",
					fake.loads,
					len(fake.systems),
					test.wantLoads,
				)
			}
			if runtime.active != nil || runtime.activeWeights != "" || runtime.activeBlob != nil {
				t.Fatalf(
					"active state changed: agent=%p weights=%q blob=%q",
					runtime.active,
					runtime.activeWeights,
					runtime.activeBlob,
				)
			}
		})
	}

	t.Run("active tuned agent unchanged", func(t *testing.T) {
		dir := t.TempDir()
		validPath := dir + "/valid.cact"
		invalidPath := dir + "/invalid.cact"
		validBlob := []byte{0x83, 0x2a, 0xe1, 0x05, 1}
		if err := os.WriteFile(validPath, validBlob, 0o600); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(invalidPath, validBlob, 0o600); err != nil {
			t.Fatal(err)
		}
		fake := &fakeNative{}
		runtime := &processRuntime{api: fake.api(), libraryPath: "test"}
		active, err := prepareAgent(Config{WeightsPath: validPath})
		if err != nil {
			t.Fatal(err)
		}
		active.runtime = runtime
		runtime.mu.Lock()
		err = runtime.bindLocked(active)
		runtime.mu.Unlock()
		if err != nil {
			t.Fatal(err)
		}
		originalBlob := append([]byte(nil), runtime.activeBlob...)

		invalid, err := prepareAgent(Config{WeightsPath: invalidPath})
		if err != nil {
			t.Fatal(err)
		}
		invalid.runtime = runtime
		// Detect a weights file replaced with another generation after preparation.
		if err := os.WriteFile(invalidPath, []byte{0x84, 0x2a, 0xe1, 0x05}, 0o600); err != nil {
			t.Fatal(err)
		}
		runtime.mu.Lock()
		err = runtime.bindLocked(invalid)
		runtime.mu.Unlock()
		if err == nil || !strings.Contains(err.Error(), "weights generation changed") {
			t.Fatalf("bindLocked() error = %v", err)
		}
		if runtime.active != active ||
			runtime.activeWeights != validPath ||
			!reflect.DeepEqual(runtime.activeBlob, originalBlob) {
			t.Fatalf(
				"active state changed: agent=%p weights=%q blob=%q",
				runtime.active,
				runtime.activeWeights,
				runtime.activeBlob,
			)
		}
		if fake.loads != 1 || len(fake.systems) != 1 {
			t.Fatalf(
				"load calls = %d, init calls = %d, want 1, 1",
				fake.loads,
				len(fake.systems),
			)
		}
	})
}

func TestGenerationSelectionAndUncalibratedCustomWeights(t *testing.T) {
	t.Parallel()
	for _, generation := range []int{2, 3} {
		path := t.TempDir() + "/weights.cact"
		blob := []byte{byte(0x81 + generation), 0x2a, 0xe1, 0x05, 1}
		if generation == 3 {
			blob = testHeadArchive(nil, false)
		}
		if err := os.WriteFile(path, blob, 0o600); err != nil {
			t.Fatal(err)
		}
		base, err := prepareAgent(Config{Generation: generation})
		if err != nil {
			t.Fatal(err)
		}
		// A configured weights header takes precedence over the generation option.
		tuned, err := prepareAgent(Config{
			Generation:  5 - generation,
			WeightsPath: path,
		})
		if err != nil {
			t.Fatal(err)
		}
		if tuned.generation != generation || !tuned.tuned || base.tuned {
			t.Fatalf("generation %d: base=%+v tuned=%+v", generation, base, tuned)
		}
		fake := &fakeNative{loadCode: 1}
		runtime := &processRuntime{api: fake.api()}
		base.runtime, tuned.runtime = runtime, runtime
		if generation == 3 {
			base.weightsPath = path
		}
		init := runtime.api.init
		runtime.api.init = func(system, tools, index *byte) int32 {
			if generation == 3 && fake.loads == 0 {
				t.Fatal("init ran before base weights loaded")
			}
			return init(system, tools, index)
		}
		for _, a := range []*Agent{base, tuned, base} {
			// One response per replayed turn, then one for this request.
			for range len(a.history) + 1 {
				fake.responses = append(fake.responses,
					[]byte(`{"type":"call","confidence":0.9,"function_calls":[]}`),
				)
			}
			r, err := a.Complete(context.Background(), "hello", 0)
			if generation == 2 && a == base && fake.loads > 0 {
				if err == nil || !strings.Contains(err.Error(), "cannot be unloaded") {
					t.Fatalf("v2 base after tuned: %v", err)
				}
				continue
			}
			if err != nil {
				t.Fatal(err)
			}
			if (r.Confidence == nil) != a.tuned {
				t.Fatalf("tuned=%v confidence=%v", a.tuned, r.Confidence)
			}
		}
		if fake.loads != 1 || !reflect.DeepEqual(runtime.activeBlob, blob) {
			t.Fatalf("v%d loads=%d retained=%v", generation, fake.loads, runtime.activeBlob)
		}
	}
	base, err := prepareAgent(Config{})
	if err != nil || base.generation != 3 || runtimes[2] == runtimes[3] {
		t.Fatalf("default generation or runtime isolation: %+v, %v", base, err)
	}
}

func TestLibraryOverridesByGeneration(t *testing.T) {
	t.Setenv("NEEDLE_LIB_PATH", "/legacy/v2")
	t.Setenv("NEEDLE2_LIB_PATH", "")
	t.Setenv("NEEDLE3_LIB_PATH", "/ignored/v3")
	t.Setenv("CACTUS_LIB_PATH", "/current/v3")
	for _, test := range []struct {
		generation     int
		explicit, want string
	}{
		{0, "", "/current/v3"},
		{2, "", "/legacy/v2"},
		{3, "", "/current/v3"},
		{3, "/explicit/v3", "/explicit/v3"},
	} {
		got, err := resolveLibraryPath(context.Background(), Config{
			Generation:  test.generation,
			LibraryPath: test.explicit,
		})
		want, _ := filepath.Abs(test.want)
		if err != nil || got != want {
			t.Fatalf("generation %d: got %q, %v; want %q", test.generation, got, err, want)
		}
	}
	t.Setenv("NEEDLE2_LIB_PATH", "/current/v2")
	got, err := resolveLibraryPath(context.Background(), Config{Generation: 2})
	want, _ := filepath.Abs("/current/v2")
	if err != nil || got != want {
		t.Fatalf("v2 override: %q, %v", got, err)
	}
	for generation, want := range map[int][]string{
		0: {"CACTUS_LIB_PATH"},
		2: {"NEEDLE2_LIB_PATH", "NEEDLE_LIB_PATH"},
		3: {"CACTUS_LIB_PATH"},
	} {
		if got, err := LibraryPathEnv(generation); err != nil || !reflect.DeepEqual(got, want) {
			t.Fatalf("LibraryPathEnv(%d) = %v, %v; want %v", generation, got, err, want)
		}
	}
	if _, err := LibraryPathEnv(4); !errors.Is(err, ErrUnsupportedGeneration) {
		t.Fatalf("LibraryPathEnv(4) error = %v", err)
	}
}

func TestRunPreservesSuppressedCallsWithoutExecution(t *testing.T) {
	t.Parallel()
	fake := &fakeNative{responses: [][]byte{
		[]byte(`{"type":"call","function_calls":[],"suppressed_calls":[{"name":"action","arguments":{}}]}`),
	}}
	a, _ := newTestAgent(t, fake, Config{
		Tools: []Tool{{
			Schema: ToolSchema{Name: "action"},
			Handler: func(context.Context, json.RawMessage) (any, error) {
				t.Fatal("executed a suppressed call")
				return nil, nil
			},
		}},
	})
	r, err := a.Run(context.Background(), "query", 0, 0)
	if err != nil || len(r.SuppressedCalls) != 1 || len(r.Results) != 0 {
		t.Fatalf("response=%+v err=%v", r, err)
	}
	data, err := json.Marshal(r)
	if err != nil || !strings.Contains(string(data), `"suppressed_calls"`) {
		t.Fatalf("JSON=%s err=%v", data, err)
	}
}

func readCString(pointer *byte) string {
	if pointer == nil {
		return ""
	}
	data := make([]byte, 0, 64)
	for offset := uintptr(0); ; offset++ {
		value := *(*byte)(unsafe.Add(unsafe.Pointer(pointer), offset))
		if value == 0 {
			return string(data)
		}
		data = append(data, value)
	}
}

func TestClose(t *testing.T) {
	t.Parallel()
	fake := &fakeNative{responses: [][]byte{[]byte(`{"type":"respond"}`)}}
	a, runtime := newTestAgent(t, fake, Config{})
	if err := a.Close(); err != nil {
		t.Fatalf("Close() error = %v", err)
	}
	if runtime.active != nil {
		t.Fatal("closed agent is still bound")
	}
	if err := a.Close(); err != nil {
		t.Fatalf("second Close() error = %v", err)
	}
	ctx := context.Background()
	if _, err := a.Complete(ctx, "hello", 0); !errors.Is(err, ErrClosed) {
		t.Fatalf("Complete() error = %v", err)
	}
	if _, err := a.Run(ctx, "hello", 0, 0); !errors.Is(err, ErrClosed) {
		t.Fatalf("Run() error = %v", err)
	}
	if _, err := a.Embed(ctx, "hello"); !errors.Is(err, ErrClosed) {
		t.Fatalf("Embed() error = %v", err)
	}
	if err := a.Reset(ctx); !errors.Is(err, ErrClosed) {
		t.Fatalf("Reset() error = %v", err)
	}
	if fake.resets != 0 || len(fake.inputs) != 0 {
		t.Fatal("closed agent reached the engine")
	}
	// The next agent reinitializes the native session.
	other, err := prepareAgent(Config{})
	if err != nil {
		t.Fatal(err)
	}
	other.runtime = runtime
	if _, err := other.Complete(ctx, "hello", 0); err != nil {
		t.Fatalf("Complete() after close error = %v", err)
	}
	if len(fake.systems) != 2 || runtime.active != other {
		t.Fatalf("init calls = %d, active = %p", len(fake.systems), runtime.active)
	}
}

func TestSetThreads(t *testing.T) {
	r := runtimes[3]
	r.mu.Lock()
	savedAPI, savedThreads := r.api, r.threads
	r.api = nil
	r.mu.Unlock()
	t.Cleanup(func() {
		r.mu.Lock()
		r.api, r.threads = savedAPI, savedThreads
		r.mu.Unlock()
	})

	// Before the engine loads, the count is kept for the load.
	if err := SetThreads(4); err != nil {
		t.Fatal(err)
	}
	if r.threads != 4 {
		t.Fatalf("stored threads = %d, want 4", r.threads)
	}

	var calls []int32
	r.mu.Lock()
	r.api = &nativeAPI{setThreads: func(count int32) { calls = append(calls, count) }}
	r.mu.Unlock()
	if err := SetThreads(2); err != nil {
		t.Fatal(err)
	}
	if err := SetThreads(0); err != nil {
		t.Fatal(err)
	}
	for _, bad := range []int{-1, math.MaxInt32 + 1} {
		if err := SetThreads(bad); err == nil || !strings.Contains(err.Error(), "threads") {
			t.Fatalf("SetThreads(%d) error = %v", bad, err)
		}
	}
	if !reflect.DeepEqual(calls, []int32{2, 0}) || r.threads != 0 {
		t.Fatalf("set_threads calls = %v, stored = %d", calls, r.threads)
	}
}

func TestPrepareAgentSendsParametersAsWritten(t *testing.T) {
	t.Parallel()

	fake := &fakeNative{}
	newTestAgent(t, fake, Config{Tools: []Tool{{Schema: ToolSchema{
		Name:       "lights",
		Parameters: json.RawMessage(`{"type": "object", "properties": {"zone": {"type": "string"}, "action": {"type": "string"}}}`),
	}}}})
	want := `[{"name":"lights","parameters":{"type":"object","properties":{"zone":{"type":"string"},"action":{"type":"string"}}}}]`
	if fake.tools[0] != want {
		t.Fatalf("tools JSON = %s, want %s", fake.tools[0], want)
	}
}

// conversationRuntime returns agents with the given system facts on one fake
// runtime. A request with no queued response answers {"type":"respond"}, and
// fail, when set, makes the engine fail an input with a diagnostic.
func conversationRuntime(t *testing.T, fake *fakeNative, configs ...Config) (*processRuntime, []*Agent, *func(string) bool) {
	t.Helper()
	runtime := &processRuntime{api: fake.api(), libraryPath: "test"}
	var fail func(string) bool
	complete := runtime.api.complete
	runtime.api.complete = func(input *byte, tokens int32, output []byte, capacity int32) int32 {
		if fail != nil && fail(readCString(input)) {
			fake.inputs = append(fake.inputs, readCString(input))
			fake.tokens = append(fake.tokens, tokens)
			copy(output, "replay detail\x00")
			return -3
		}
		queued := len(fake.responses) > 0
		code := complete(input, tokens, output, capacity)
		if !queued {
			copy(output, `{"type":"respond"}`+"\x00")
		}
		return code
	}
	agents := make([]*Agent, len(configs))
	for i, config := range configs {
		a, err := prepareAgent(config)
		if err != nil {
			t.Fatal(err)
		}
		a.runtime = runtime
		agents[i] = a
	}
	return runtime, agents, &fail
}

func TestAgentsKeepTheirConversations(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	send := func(t *testing.T, a *Agent, text string, tokens int) {
		t.Helper()
		if _, err := a.Complete(ctx, text, tokens); err != nil {
			t.Fatalf("Complete(%q) error = %v", text, err)
		}
	}
	inputs := func(t *testing.T, fake *fakeNative, want ...string) {
		t.Helper()
		if !reflect.DeepEqual(fake.inputs, want) {
			t.Fatalf("inputs = %q, want %q", fake.inputs, want)
		}
	}
	pair := func(t *testing.T, fake *fakeNative, stateless bool) (*processRuntime, *Agent, *Agent, *func(string) bool) {
		runtime, agents, fail := conversationRuntime(t, fake,
			Config{System: "user: a", Stateless: stateless}, Config{System: "user: b"})
		return runtime, agents[0], agents[1], fail
	}

	t.Run("switch replays", func(t *testing.T) {
		fake := &fakeNative{}
		_, a, b, _ := pair(t, fake, false)
		send(t, a, "one", 7)
		send(t, b, "two", 1)
		send(t, a, "three", 1)
		inputs(t, fake, "one", "two", "one", "three")
		if got, want := fake.systems, []string{"user: a", "user: b", "user: a"}; !reflect.DeepEqual(got, want) {
			t.Fatalf("systems = %q, want %q", got, want)
		}
		if got, want := fake.tokens, []int32{7, 1, 7, 1}; !reflect.DeepEqual(got, want) {
			t.Fatalf("tokens = %v, want %v", got, want)
		}
	})
	t.Run("no replay while active", func(t *testing.T) {
		fake := &fakeNative{}
		_, a, _, _ := pair(t, fake, false)
		send(t, a, "one", 1)
		send(t, a, "two", 1)
		inputs(t, fake, "one", "two")
	})
	t.Run("reset forgets", func(t *testing.T) {
		fake := &fakeNative{}
		_, a, b, _ := pair(t, fake, false)
		send(t, a, "one", 1)
		if err := a.Reset(ctx); err != nil {
			t.Fatal(err)
		}
		send(t, b, "two", 1)
		send(t, a, "three", 1)
		inputs(t, fake, "one", "two", "three")
	})
	t.Run("stateless keeps one request", func(t *testing.T) {
		fake := &fakeNative{}
		_, a, b, _ := pair(t, fake, true)
		send(t, a, "one", 1)
		send(t, b, "two", 1)
		send(t, a, "three", 1)
		send(t, b, "four", 1)
		send(t, b, "five", 1)
		inputs(t, fake, "one", "two", "three", "two", "four", "five")
	})
	t.Run("failed turn not replayed", func(t *testing.T) {
		fake := &fakeNative{}
		_, a, b, _ := pair(t, fake, false)
		send(t, a, "one", 1)
		fake.completeCode = -1
		if _, err := a.Complete(ctx, "refused", 1); err == nil {
			t.Fatal("refused turn succeeded")
		}
		fake.completeCode = 0
		send(t, b, "two", 1)
		send(t, a, "three", 1)
		inputs(t, fake, "one", "refused", "two", "one", "three")
	})
	t.Run("truncated turn replayed", func(t *testing.T) {
		fake := &fakeNative{responses: [][]byte{[]byte(`{"type":"respond","error_code":"truncated"}`)}}
		_, a, b, _ := pair(t, fake, false)
		send(t, a, "one", 3)
		send(t, b, "two", 1)
		send(t, a, "three", 1)
		inputs(t, fake, "one", "two", "one", "three")
		if fake.tokens[2] != 3 {
			t.Fatalf("replayed tokens = %d, want 3", fake.tokens[2])
		}
	})
	t.Run("failed restore", func(t *testing.T) {
		fake := &fakeNative{}
		runtime, a, b, fail := pair(t, fake, false)
		send(t, a, "one", 1)
		send(t, a, "two", 1)
		send(t, b, "other", 1)
		*fail = func(input string) bool { return input == "two" }
		_, err := a.Complete(ctx, "three", 1)
		var native *NativeError
		if !errors.As(err, &native) || native.Operation != "restore conversation" ||
			native.Detail != "replay detail" ||
			!strings.HasPrefix(err.Error(), "cactus: restore conversation failed") {
			t.Fatalf("Complete() error = %v", err)
		}
		if runtime.active != nil {
			t.Fatal("agent bound after a failed restore")
		}
		inputs(t, fake, "one", "two", "other", "one", "two")
		*fail = nil
		send(t, a, "three", 1)
		inputs(t, fake, "one", "two", "other", "one", "two", "one", "two", "three")
		if len(fake.systems) != 4 {
			t.Fatalf("initializations = %d, want 4", len(fake.systems))
		}
	})
	t.Run("close clears", func(t *testing.T) {
		fake := &fakeNative{}
		_, a, _, _ := pair(t, fake, false)
		send(t, a, "one", 1)
		if err := a.Close(); err != nil {
			t.Fatal(err)
		}
		if a.history != nil {
			t.Fatalf("history = %v after Close", a.history)
		}
	})
}

func TestRunRestoresConversationAfterHandlerUsesAnotherAgent(t *testing.T) {
	t.Parallel()
	for _, stateless := range []bool{false, true} {
		fake := &fakeNative{responses: [][]byte{
			[]byte(`{"type":"call","function_calls":[{"name":"lookup","arguments":{}}]}`),
		}}
		var other *Agent
		lookup := func(ctx context.Context, _ json.RawMessage) (any, error) {
			if _, err := other.Complete(ctx, "b", 1); err != nil {
				return nil, err
			}
			return "found", nil
		}
		_, agents, _ := conversationRuntime(t, fake,
			Config{System: "user: a", Stateless: stateless,
				Tools: []Tool{{Schema: ToolSchema{Name: "lookup"}, Handler: lookup}}},
			Config{System: "user: b"})
		other = agents[1]
		if _, err := agents[0].Run(context.Background(), "query", 0, 1); err != nil {
			t.Fatalf("stateless=%v: Run() error = %v", stateless, err)
		}
		if got, want := fake.inputs, []string{"query", "b", "query", `["found"]`}; !reflect.DeepEqual(got, want) {
			t.Fatalf("stateless=%v: inputs = %q, want %q", stateless, got, want)
		}
		if got, want := fake.systems, []string{"user: a", "user: b", "user: a"}; !reflect.DeepEqual(got, want) {
			t.Fatalf("stateless=%v: systems = %q, want %q", stateless, got, want)
		}
	}
}

func TestEmbedRestoresConversation(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	fake := &fakeNative{}
	runtime, agents, _ := conversationRuntime(t, fake, Config{System: "user: a"}, Config{System: "user: b"})
	runtime.api.embed = func(_ *byte, output []float32, _ int32) int32 {
		if len(output) > 0 {
			output[0] = 1
		}
		return 1
	}
	a, b := agents[0], agents[1]
	for _, step := range []func() error{
		func() error { _, err := a.Complete(ctx, "one", 1); return err },
		func() error { _, err := b.Complete(ctx, "two", 1); return err },
		func() error { _, err := a.Embed(ctx, "x"); return err },
		func() error { _, err := a.Complete(ctx, "three", 1); return err },
	} {
		if err := step(); err != nil {
			t.Fatal(err)
		}
	}
	if got, want := fake.inputs, []string{"one", "two", "one", "three"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("inputs = %q, want %q", got, want)
	}
}

// autoDateAgents returns agents on one fake runtime whose clock the test moves,
// starting at 2026-07-21 14:30. The first agent is bound as New binds it. The
// log lists every init, input and reset in order.
func autoDateAgents(t *testing.T, configs ...Config) (*processRuntime, []*Agent, *time.Time, *[]string) {
	t.Helper()
	clock := time.Date(2026, time.July, 21, 14, 30, 0, 0, time.Local)
	for i := range configs {
		configs[i].now = func() time.Time { return clock }
	}
	fake := &fakeNative{}
	runtime, agents, _ := conversationRuntime(t, fake, configs...)
	var log []string
	initialize, complete := runtime.api.init, runtime.api.complete
	runtime.api.init = func(system, tools, index *byte) int32 {
		log = append(log, "init "+readCString(system))
		return initialize(system, tools, index)
	}
	runtime.api.complete = func(input *byte, tokens int32, output []byte, capacity int32) int32 {
		log = append(log, readCString(input))
		return complete(input, tokens, output, capacity)
	}
	runtime.api.reset = func() { log = append(log, "reset") }
	runtime.mu.Lock()
	err := runtime.bindLocked(agents[0])
	runtime.mu.Unlock()
	if err != nil {
		t.Fatal(err)
	}
	return runtime, agents, &clock, &log
}

func TestAutoDate(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	const day1, day2 = "init date: 2026-07-21 Tue 14:30; locale: en-US", "init date: 2026-07-22 Wed 14:30; locale: en-US"
	send := func(t *testing.T, a *Agent, text string) {
		t.Helper()
		if _, err := a.Complete(ctx, text, 1); err != nil {
			t.Fatalf("Complete(%q) error = %v", text, err)
		}
	}
	check := func(t *testing.T, log *[]string, want ...string) {
		t.Helper()
		if !reflect.DeepEqual(*log, want) {
			t.Fatalf("log = %q, want %q", *log, want)
		}
	}
	config := Config{System: "locale: en-US", AutoDate: true}

	t.Run("off sends system as written", func(t *testing.T) {
		_, agents, clock, log := autoDateAgents(t, Config{System: "locale: en-US"})
		*clock = clock.AddDate(0, 0, 1)
		send(t, agents[0], "one")
		check(t, log, "init locale: en-US", "one")
	})
	t.Run("at creation", func(t *testing.T) {
		_, agents, _, log := autoDateAgents(t, config)
		send(t, agents[0], "one")
		check(t, log, day1, "one")
	})
	t.Run("first request on later day", func(t *testing.T) {
		_, agents, clock, log := autoDateAgents(t, config)
		*clock = clock.AddDate(0, 0, 1)
		send(t, agents[0], "one")
		check(t, log, day1, day2, "one")
	})
	t.Run("keeps date within conversation", func(t *testing.T) {
		_, agents, clock, log := autoDateAgents(t, config)
		send(t, agents[0], "one")
		*clock = clock.AddDate(0, 0, 1)
		send(t, agents[0], "two")
		check(t, log, day1, "one", "two")
	})
	t.Run("keeps date when restoring conversation", func(t *testing.T) {
		_, agents, clock, log := autoDateAgents(t, config, Config{System: "user: b"})
		send(t, agents[0], "one")
		send(t, agents[1], "other")
		*clock = clock.AddDate(0, 0, 1)
		send(t, agents[0], "two")
		check(t, log, day1, "one", "init user: b", "other", day1, "one", "two")
	})
	t.Run("refreshes on reset", func(t *testing.T) {
		_, agents, clock, log := autoDateAgents(t, config)
		send(t, agents[0], "one")
		*clock = clock.AddDate(0, 0, 1)
		if err := agents[0].Reset(ctx); err != nil {
			t.Fatal(err)
		}
		send(t, agents[0], "two")
		check(t, log, day1, "one", day2, "reset", "two")
	})
	t.Run("stateless", func(t *testing.T) {
		stateless := config
		stateless.Stateless = true
		_, agents, clock, log := autoDateAgents(t, stateless)
		send(t, agents[0], "one")
		*clock = clock.AddDate(0, 0, 1)
		send(t, agents[0], "two")
		check(t, log, day1, "reset", "one", day2, "reset", "two")
	})
	t.Run("whistle stateless", func(t *testing.T) {
		stateless := config
		stateless.Stateless = true
		runtime, agents, clock, log := autoDateAgents(t, stateless)
		w := newTestWhistle(t, runtime)
		for range 2 {
			if _, err := w.Complete(ctx, agents[0], []float32{0}, AudioOptions{}, 1); err != nil {
				t.Fatal(err)
			}
			*clock = clock.AddDate(0, 0, 1)
		}
		check(t, log, day1, "reset", "", day2, "reset", "")
	})
	t.Run("whistle keeps date within conversation", func(t *testing.T) {
		runtime, agents, clock, log := autoDateAgents(t, config)
		w := newTestWhistle(t, runtime)
		runtime.api.completeAudio = func(_ *byte, _ *float32, _, _ int32, output []byte, _ int32) int32 {
			*log = append(*log, "audio")
			copy(output, `{"type":"respond","audio_text":"hi"}`+"\x00")
			return 0
		}
		for range 2 {
			if _, err := w.Complete(ctx, agents[0], []float32{0}, AudioOptions{}, 1); err != nil {
				t.Fatal(err)
			}
			*clock = clock.AddDate(0, 0, 1)
		}
		check(t, log, day1, "audio", "audio")
	})
}
