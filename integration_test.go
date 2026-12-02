package cactus

import (
	"context"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"testing"
)

func TestNativeEmbeddings(t *testing.T) {
	if os.Getenv("CACTUS_TEST_NATIVE") != "1" {
		t.Skip("set CACTUS_TEST_NATIVE=1 to test native embeddings")
	}
	ctx := context.Background()
	type weatherArguments struct {
		City string `json:"city"`
		Day  string `json:"day,omitempty" jsonschema:"enum=today,enum=tomorrow,enum=weekend"`
	}
	a, err := New(ctx, Config{Tools: []Tool{{Schema: SchemaFor[weatherArguments]("get_weather", "Current or forecast weather for a city.")}}})
	if err != nil {
		t.Fatal(err)
	}
	first, err := a.Embed(ctx, "turn on the kitchen lights")
	if err != nil || len(first) == 0 {
		t.Fatalf("Embed() length=%d err=%v", len(first), err)
	}
	second, err := a.Embed(ctx, "turn on the kitchen lights")
	if err != nil || !reflect.DeepEqual(first, second) {
		t.Fatalf("embedding is not repeatable: %v", err)
	}
	for _, value := range first {
		if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
			t.Fatalf("non-finite embedding value %v", value)
		}
	}
	// Compare a manual tool loop with and without an embedding between turns.
	var baseline Response
	for _, insertEmbedding := range []bool{false, true} {
		if err := a.Reset(ctx); err != nil {
			t.Fatal(err)
		}
		initial, err := a.Complete(ctx, "what's the weather in Paris tomorrow", DefaultMaxNewTokens)
		if err != nil || initial.Type != ResponseCall || len(initial.FunctionCalls) != 1 || initial.FunctionCalls[0].Name != "get_weather" {
			t.Fatalf("initial tool call: response=%+v err=%v", initial, err)
		}
		if insertEmbedding {
			if _, err := a.Embed(ctx, "Find Ada Lovelace in my contacts."); err != nil {
				t.Fatal(err)
			}
		}
		final, err := a.Complete(ctx, `[{"city":"Paris","tomorrow":"rain, 14C"}]`, DefaultMaxNewTokens)
		if err != nil || final.Type != ResponseRespond || !final.Success {
			t.Fatalf("tool-result continuation: response=%+v err=%v", final, err)
		}
		if insertEmbedding && (final.Type != baseline.Type || final.Reasoning != baseline.Reasoning || !reflect.DeepEqual(final.FunctionCalls, baseline.FunctionCalls) || !reflect.DeepEqual(final.Confidence, baseline.Confidence)) {
			t.Fatalf("embedding changed continuation: got=%+v baseline=%+v", final, baseline)
		}
		baseline = final
	}
}

// TestNativePendingCalls checks that the engine waits for the results of a
// call turn: another prompt is refused until the results arrive or the agent
// resets.
func TestNativePendingCalls(t *testing.T) {
	if os.Getenv("CACTUS_TEST_NATIVE") != "1" {
		t.Skip("set CACTUS_TEST_NATIVE=1 to test pending calls on the engine")
	}
	ctx := context.Background()
	type weatherArguments struct {
		City string `json:"city"`
		Day  string `json:"day,omitempty" jsonschema:"enum=today,enum=tomorrow,enum=weekend"`
	}
	a, err := New(ctx, Config{Tools: []Tool{{Schema: SchemaFor[weatherArguments]("get_weather", "Current or forecast weather for a city.")}}})
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	const prompt = "what's the weather in Paris tomorrow"
	call := func() {
		t.Helper()
		response, err := a.Complete(ctx, prompt, DefaultMaxNewTokens)
		if err != nil || response.Type != ResponseCall || len(response.FunctionCalls) != 1 {
			t.Fatalf("tool call: response=%+v err=%v", response, err)
		}
	}
	refused := func() {
		t.Helper()
		if _, err := a.Complete(ctx, "turn on the kitchen lights", DefaultMaxNewTokens); err == nil ||
			!strings.Contains(err.Error(), "waiting for their results") {
			t.Fatalf("prompt while calls are pending: err=%v", err)
		}
	}
	// Each call starts a fresh conversation, so the test does not depend on
	// the model calling again after it has seen a result.
	call()
	refused()
	if err := a.Reset(ctx); err != nil {
		t.Fatal(err)
	}
	call()
	refused()
	if _, err := a.Complete(ctx, `[{"city":"Paris","tomorrow":"rain, 14C"}]`, DefaultMaxNewTokens); err != nil {
		t.Fatalf("results after a refused prompt: %v", err)
	}
}

func TestNativeEngine(t *testing.T) {
	libraryPath := os.Getenv("CACTUS_TEST_LIBRARY")
	if libraryPath == "" {
		t.Skip("CACTUS_TEST_LIBRARY is not set")
	}
	agent, err := New(context.Background(), Config{LibraryPath: libraryPath})
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}
	response, err := agent.Complete(context.Background(), "hello", 32)
	if err != nil {
		t.Fatalf("Complete() error = %v", err)
	}
	if response.Type == "" {
		t.Fatal("Complete() returned an empty response type")
	}
}

func TestNativeGenerations(t *testing.T) {
	if os.Getenv("CACTUS_TEST_NATIVE") != "1" {
		t.Skip("set CACTUS_TEST_NATIVE=1 to test both generations in one process")
	}
	ctx := context.Background()
	var agents []*Agent
	for _, generation := range []int{2, 3} {
		a, err := New(ctx, Config{Generation: generation})
		if err != nil {
			t.Fatalf("generation %d: %v", generation, err)
		}
		agents = append(agents, a)
		api := runtimes[generation].api
		if (api.completeAudio != nil) != (generation == 3) || (generation == 3 && api.lastError == nil) {
			t.Fatalf("generation %d: unexpected native ABI", generation)
		}
	}
	// Alternate generations after both libraries have been loaded.
	for range 2 {
		for i, a := range agents {
			if err := a.Reset(ctx); err != nil {
				t.Fatal(err)
			}
			r, err := a.Complete(ctx, "hello", DefaultMaxNewTokens)
			if err != nil || !r.Success || r.Type != ResponseCall || len(r.FunctionCalls) != 0 {
				t.Fatalf("generation %d: response=%+v err=%v", i+2, r, err)
			}
			if i == 1 && r.Confidence == nil {
				t.Fatal("v3 base model lost confidence")
			}
		}
	}
	// Reuse the published archive as a custom model to exercise real reloads
	// without needing a separately fine-tuned fixture.
	blob, err := os.ReadFile(runtimes[3].activeWeights)
	if err != nil {
		t.Fatal(err)
	}
	customPath := filepath.Join(t.TempDir(), "custom.cact")
	if err := os.WriteFile(customPath, blob, 0o600); err != nil {
		t.Fatal(err)
	}
	custom, err := New(ctx, Config{Generation: 2, WeightsPath: customPath})
	if err != nil {
		t.Fatal(err)
	}
	for _, a := range []*Agent{custom, agents[1]} {
		r, err := a.Complete(ctx, "hello", DefaultMaxNewTokens)
		if err != nil || !r.Success || r.Confidence == nil {
			t.Fatalf("custom=%v response=%+v err=%v", a == custom, r, err)
		}
	}
}

func TestNativeEngineDiagnostics(t *testing.T) {
	if os.Getenv("CACTUS_TEST_NATIVE") != "1" {
		t.Skip("set CACTUS_TEST_NATIVE=1 to test native diagnostics")
	}
	_, err := New(context.Background(), Config{System: strings.Repeat("long context ", 10000)})
	if err == nil {
		t.Fatal("oversized system prompt was accepted")
	}
	_, detail, ok := strings.Cut(err.Error(), "initialize failed with code ")
	if !ok || !strings.Contains(detail, ": ") {
		t.Fatalf("native initialization diagnostic = %v", err)
	}
}

func TestNativeThreads(t *testing.T) {
	if os.Getenv("CACTUS_TEST_NATIVE") != "1" {
		t.Skip("set CACTUS_TEST_NATIVE=1 to test native thread control")
	}
	// The engine reads the count when it loads weights, so set it first.
	ctx := context.Background()
	if err := SetThreads(1); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = SetThreads(0) })
	a, err := New(ctx, Config{})
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	response, err := a.Complete(ctx, "hello", 32)
	if err != nil || !response.Success {
		t.Fatalf("response=%+v err=%v", response, err)
	}
}

// TestNativeEngineGrounding checks the engine's own grounding: a written
// amount and a written or relative date are not flagged, and a date is flagged
// when its year is not the one the query writes.
func TestNativeEngineGrounding(t *testing.T) {
	if os.Getenv("CACTUS_TEST_NATIVE") != "1" {
		t.Skip("set CACTUS_TEST_NATIVE=1 to test grounding on the engine")
	}
	type payment struct {
		Amount float64 `json:"amount"`
		To     string  `json:"to"`
	}
	type event struct {
		Title string `json:"title"`
		Date  string `json:"date" jsonschema:"format=date"`
	}
	ctx := context.Background()
	agent, err := New(ctx, Config{
		Tools: []Tool{
			{Schema: SchemaFor[payment]("pay", "Send money to a person.")},
			{Schema: SchemaFor[event]("create_event", "Create a calendar event.")},
		},
		System:    "date: 2026-11-25 Wed 14:30",
		Stateless: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer agent.Close()
	checked := 0
	for _, test := range []struct {
		query string
		tool  string
		// flagged reports whether the engine should flag the call's arguments.
		flagged func(t *testing.T, arguments json.RawMessage) (path string, want bool, ok bool)
	}{
		{"send $25.50 to Tom", "pay", func(t *testing.T, raw json.RawMessage) (string, bool, bool) {
			var arguments payment
			if err := json.Unmarshal(raw, &arguments); err != nil || arguments.Amount != 25.5 {
				return "", false, false
			}
			return "pay.amount", false, true
		}},
		{"add review on 5th September 2031", "create_event", func(t *testing.T, raw json.RawMessage) (string, bool, bool) {
			var arguments event
			if err := json.Unmarshal(raw, &arguments); err != nil || len(arguments.Date) < 4 {
				t.Fatalf("create_event arguments = %s", raw)
			}
			year, _ := strconv.Atoi(arguments.Date[:4])
			return "create_event.date", year != 2031, true
		}},
		{"schedule dentist tomorrow", "create_event", func(*testing.T, json.RawMessage) (string, bool, bool) {
			return "create_event.date", false, true
		}},
	} {
		response, err := agent.Complete(ctx, test.query, 0)
		if err != nil {
			t.Fatalf("Complete(%q) error = %v", test.query, err)
		}
		t.Logf("%q -> calls=%s validation=%+v", test.query, callsJSON(response.FunctionCalls), response.Validation)
		if len(response.FunctionCalls) != 1 || response.FunctionCalls[0].Name != test.tool {
			t.Logf("Complete(%q) did not return one %s call; not checked", test.query, test.tool)
			continue
		}
		path, want, ok := test.flagged(t, response.FunctionCalls[0].Arguments)
		if !ok {
			t.Logf("Complete(%q) arguments %s; not checked", test.query, response.FunctionCalls[0].Arguments)
			continue
		}
		flagged := response.Validation != nil && slices.Contains(response.Validation.Ungrounded, path)
		if flagged != want {
			t.Errorf("Complete(%q) %s flagged = %v, want %v", test.query, path, flagged, want)
		}
		checked++
	}
	if checked == 0 {
		t.Fatal("no case returned a single call to check")
	}
}

func callsJSON(calls []FunctionCall) string {
	data, _ := json.Marshal(calls)
	return string(data)
}

// TestNativeConversations checks that an agent continues its own conversation
// after another agent used the engine: its answer to the tool results matches
// an agent that sent the same turns alone.
func TestNativeConversations(t *testing.T) {
	if os.Getenv("CACTUS_TEST_NATIVE") != "1" {
		t.Skip("set CACTUS_TEST_NATIVE=1 to test conversations on the engine")
	}
	type city struct {
		City string `json:"city"`
	}
	type alarm struct {
		Hour int `json:"hour"`
	}
	ctx := context.Background()
	const system = "date: 2026-11-23 Mon 10:00"
	weatherTools := []Tool{{Schema: SchemaFor[city]("get_weather", "Get the current weather for a city.")}}
	newAgent := func(tools []Tool) *Agent {
		a, err := New(ctx, Config{Tools: tools, System: system})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = a.Close() })
		return a
	}
	const query, results = "what's the weather in Oslo", `[{"city":"Oslo","temp_c":21}]`
	complete := func(a *Agent, text string) Response {
		t.Helper()
		response, err := a.Complete(ctx, text, 0)
		if err != nil {
			t.Fatalf("Complete(%q) error = %v", text, err)
		}
		return response
	}

	alone := newAgent(weatherTools)
	if first := complete(alone, query); len(first.FunctionCalls) == 0 {
		t.Skipf("the model did not call a tool for %q: %+v", query, first)
	}
	expected := complete(alone, results)

	weather := newAgent(weatherTools)
	alarms := newAgent([]Tool{{Schema: SchemaFor[alarm]("set_alarm", "Set an alarm for an hour of the day.")}})
	complete(weather, query)
	complete(alarms, "set an alarm for 7")
	got := complete(weather, results)
	t.Logf("alone=%s %s switched=%s %s", expected.Type, callsJSON(expected.FunctionCalls), got.Type, callsJSON(got.FunctionCalls))
	if len(got.FunctionCalls) != len(expected.FunctionCalls) {
		t.Fatalf("calls = %s, want %s", callsJSON(got.FunctionCalls), callsJSON(expected.FunctionCalls))
	}
	for i, call := range got.FunctionCalls {
		var have, want any
		if json.Unmarshal(call.Arguments, &have) != nil ||
			json.Unmarshal(expected.FunctionCalls[i].Arguments, &want) != nil ||
			call.Name != expected.FunctionCalls[i].Name || !reflect.DeepEqual(have, want) {
			t.Fatalf("calls = %s, want %s", callsJSON(got.FunctionCalls), callsJSON(expected.FunctionCalls))
		}
	}
	if got.Type != expected.Type {
		t.Fatalf("type = %q, want %q", got.Type, expected.Type)
	}
}

// TestNativeRender checks the engine's rendering and that rendering leaves the
// active conversation as it was.
func TestNativeRender(t *testing.T) {
	if os.Getenv("CACTUS_TEST_NATIVE") != "1" {
		t.Skip("set CACTUS_TEST_NATIVE=1 to test rendering on the engine")
	}
	ctx := context.Background()
	weather := ToolSchema{
		Name:        "get_weather",
		Description: "Get the weather for a city.",
		Parameters: json.RawMessage(`{"type":"object","properties":{` +
			`"city":{"type":"string","description":"City name."},` +
			`"days":{"type":"integer","minimum":1,"maximum":7}},"required":["city"]}`),
	}
	rendered, err := Render(ctx, RenderOptions{
		System: `{"locale":"en-US","date":"2026-07-21T14:30"}`,
		Tools:  []ToolSchema{weather},
		Calls:  []FunctionCall{{Name: "get_weather", Arguments: json.RawMessage(`{"city":"Oslo"}`)}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(rendered.Tools, "Must be between 1 and 7.") || !rendered.Valid {
		t.Errorf("rendered = %+v", rendered)
	}
	if want := "date: 2026-07-21 Tue 14:30; locale: en-US"; rendered.System != want {
		t.Errorf("system = %q, want %q", rendered.System, want)
	}
	unknown, err := Render(ctx, RenderOptions{Tools: []ToolSchema{weather}, Calls: []FunctionCall{{Name: "send_email"}}})
	if err != nil || unknown.Valid || unknown.Calls == "" {
		t.Errorf("unknown call = %+v, %v", unknown, err)
	}

	system, tools, calls, err := renderInputs(RenderOptions{Tools: []ToolSchema{weather}})
	if err != nil {
		t.Fatal(err)
	}
	runtimes[3].mu.Lock()
	small, err := renderLocked(runtimes[3].api, system, tools, calls, 16)
	runtimes[3].mu.Unlock()
	if err != nil || small.Tools != unknown.Tools || small.Calls != "[]" {
		t.Errorf("16-byte buffer = %+v, %v", small, err)
	}

	newAgent := func() *Agent {
		a, err := New(ctx, Config{Tools: []Tool{{Schema: weather}}, System: "date: 2026-11-23 Mon 10:00"})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = a.Close() })
		return a
	}
	turns := func(a *Agent, render bool) Response {
		t.Helper()
		var response Response
		for i, text := range []string{"what's the weather in Oslo", `[{"city":"Oslo","temp_c":21}]`, "and tomorrow?"} {
			if render && i == 2 {
				other := RenderOptions{
					System: "date: 2030-01-01 Tue 09:00; locale: de-DE",
					Tools:  []ToolSchema{{Name: "set_alarm", Description: "Set an alarm."}},
					Calls:  []FunctionCall{{Name: "set_alarm", Arguments: json.RawMessage(`{}`)}},
				}
				if _, err := Render(ctx, other); err != nil {
					t.Fatal(err)
				}
			}
			if response, err = a.Complete(ctx, text, 0); err != nil {
				t.Fatalf("Complete(%q) error = %v", text, err)
			}
		}
		return response
	}
	answer := func(r Response) string { return string(r.Type) + " " + callsJSON(r.FunctionCalls) }
	want := answer(turns(newAgent(), false))
	if !strings.Contains(want, "Oslo") {
		t.Skipf("the follow-up does not use the conversation: %s", want)
	}
	if got := answer(turns(newAgent(), true)); got != want {
		t.Errorf("after Render the follow-up gives %s, want %s", got, want)
	}
}
