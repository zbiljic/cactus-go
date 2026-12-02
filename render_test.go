package cactus

import (
	"context"
	"encoding/json"
	"errors"
	"reflect"
	"testing"
)

// renderCall is one call the fake engine received.
type renderCall struct {
	system, tools, calls string
	capacity             int32
}

// fakeRender returns an engine whose render answers with replies in order;
// a reply that starts with "!" fails with the rest as the last error.
func fakeRender(replies ...string) (*nativeAPI, *[]renderCall) {
	var calls []renderCall
	var lastError string
	api := &nativeAPI{
		render: func(system, tools, callsJSON *byte, out []byte, capacity int32) int32 {
			calls = append(calls, renderCall{readCString(system), readCString(tools), readCString(callsJSON), capacity})
			reply := replies[0]
			replies = replies[1:]
			if reply[0] == '!' {
				lastError = reply[1:]
				return -1
			}
			copy(out, reply+"\x00")
			return 0
		},
		lastError: func() string { return lastError },
	}
	return api, &calls
}

const renderReply = `{"system":"locale: en-US","tools":"[]","calls":"[]","valid":true}`

func TestRenderInputs(t *testing.T) {
	t.Parallel()

	tools := []ToolSchema{
		{Name: "weather", Description: "Get the weather."},
		{Name: "pay", Parameters: json.RawMessage(`{"type":"object","properties":{"amount":{"type":"number"}}}`)},
	}
	options := RenderOptions{
		System: "locale: en-US",
		Tools:  tools,
		Calls: []FunctionCall{
			{Name: "weather", Arguments: json.RawMessage(" null ")},
			{Name: "pay", Arguments: json.RawMessage(`{"amount":5}`)},
		},
	}
	system, toolsJSON, callsJSON, err := renderInputs(options)
	if err != nil {
		t.Fatal(err)
	}
	api, calls := fakeRender(renderReply)
	if _, err := renderLocked(api, system, toolsJSON, callsJSON, renderBufferSize); err != nil {
		t.Fatal(err)
	}
	agent, err := prepareAgent(Config{Tools: []Tool{{Schema: tools[0]}, {Schema: tools[1]}}})
	if err != nil {
		t.Fatal(err)
	}
	want := renderCall{
		system:   "locale: en-US",
		tools:    readCString(&agent.tools[0]),
		calls:    `[{"name":"weather","arguments":{}},{"name":"pay","arguments":{"amount":5}}]`,
		capacity: renderBufferSize,
	}
	if got := (*calls)[0]; got != want {
		t.Fatalf("engine got %+v, want %+v", got, want)
	}

	for _, arguments := range []string{"\u00a0null", " \t"} {
		if _, _, _, err := renderInputs(RenderOptions{Calls: []FunctionCall{{Name: "x", Arguments: json.RawMessage(arguments)}}}); err == nil {
			t.Fatalf("arguments %q were accepted", arguments)
		}
	}

	_, _, callsJSON, err = renderInputs(RenderOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if got := readCString(&callsJSON[0]); got != "[]" {
		t.Fatalf("nil calls = %q, want []", got)
	}
}

func TestRenderDecodes(t *testing.T) {
	t.Parallel()

	api, _ := fakeRender(`{"system":"date: x","tools":"[1]","calls":"[2]","valid":true,"later":1}`)
	got, err := renderLocked(api, nil, nil, nil, renderBufferSize)
	if err != nil {
		t.Fatal(err)
	}
	if want := (RenderedPrompt{System: "date: x", Tools: "[1]", Calls: "[2]", Valid: true}); got != want {
		t.Fatalf("rendered = %+v, want %+v", got, want)
	}
}

func TestRenderBufferRetry(t *testing.T) {
	t.Parallel()

	tooSmall := func(n string) string { return "!output buffer is too small: " + n + " bytes needed" }
	for _, test := range []struct {
		name       string
		replies    []string
		capacities []int32
		wantErr    bool
	}{
		{name: "retries once", replies: []string{tooSmall("344"), renderReply}, capacities: []int32{16, 344}},
		{name: "fails twice", replies: []string{tooSmall("344"), tooSmall("400")}, capacities: []int32{16, 344}, wantErr: true},
		{name: "above the cap", replies: []string{tooSmall("16777217")}, capacities: []int32{16}, wantErr: true},
		{name: "other failure", replies: []string{"!tools_json is not valid JSON"}, capacities: []int32{16}, wantErr: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()

			api, calls := fakeRender(test.replies...)
			_, err := renderLocked(api, nil, nil, nil, 16)
			var native *NativeError
			if test.wantErr != errors.As(err, &native) {
				t.Fatalf("error = %v, want native error %v", err, test.wantErr)
			}
			if native != nil && native.Detail != test.replies[len(*calls)-1][1:] {
				t.Fatalf("detail = %q", native.Detail)
			}
			var capacities []int32
			for _, call := range *calls {
				capacities = append(capacities, call.capacity)
			}
			if !reflect.DeepEqual(capacities, test.capacities) {
				t.Fatalf("capacities = %v, want %v", capacities, test.capacities)
			}
		})
	}
}

func TestRenderFailsBeforeEngine(t *testing.T) {
	t.Parallel()

	duplicate := []ToolSchema{{Name: "a"}, {Name: "a"}}
	if _, err := Render(context.Background(), RenderOptions{Tools: duplicate}); err == nil || err.Error() != `cactus: duplicate tool "a"` {
		t.Fatalf("duplicate tools error = %v", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := Render(ctx, RenderOptions{}); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled error = %v", err)
	}
}
