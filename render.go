package cactus

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"regexp"
	"strconv"
)

const (
	renderBufferSize    = 64 << 10
	maxRenderBufferSize = 16 << 20
)

// bytesNeeded finds the size the engine asks for when the buffer is too small.
var bytesNeeded = regexp.MustCompile(`(\d+) bytes needed`)

// RenderOptions selects what Render shows. The engine is the Cactus engine
// (generation 3); LibraryPath and CacheDir work as in Config.
type RenderOptions struct {
	System      string
	Tools       []ToolSchema
	Calls       []FunctionCall
	LibraryPath string
	CacheDir    string
}

// RenderedPrompt is how the engine presents facts, tools and calls to the
// model.
type RenderedPrompt struct {
	System string `json:"system"`
	Tools  string `json:"tools"`
	Calls  string `json:"calls"`
	// Valid reports whether the calls fit the tools.
	Valid bool `json:"valid"`
}

// Render returns the engine's rendering of the system facts, tools and calls.
// It needs no weights. Tools are encoded as New sends them.
func Render(ctx context.Context, options RenderOptions) (RenderedPrompt, error) {
	if err := ctx.Err(); err != nil {
		return RenderedPrompt{}, err
	}
	system, tools, calls, err := renderInputs(options)
	if err != nil {
		return RenderedPrompt{}, err
	}
	libraryPath, err := resolveLibraryPath(ctx, Config{Generation: 3, LibraryPath: options.LibraryPath, CacheDir: options.CacheDir})
	if err != nil {
		return RenderedPrompt{}, err
	}
	runtime := runtimes[3]
	runtime.mu.Lock()
	defer runtime.mu.Unlock()
	if err := ctx.Err(); err != nil {
		return RenderedPrompt{}, err
	}
	if err := runtime.ensureLibraryLocked(libraryPath, 3); err != nil {
		return RenderedPrompt{}, err
	}
	return renderLocked(runtime.api, system, tools, calls, renderBufferSize)
}

// renderInputs returns the NUL-terminated system, tools and calls.
func renderInputs(options RenderOptions) (system, tools, calls []byte, err error) {
	toolsJSON, err := encodeTools(options.Tools)
	if err != nil {
		return nil, nil, nil, err
	}
	list := make([]FunctionCall, 0, len(options.Calls))
	for _, call := range options.Calls {
		if len(call.Arguments) == 0 || string(bytes.Trim(call.Arguments, " \t\r\n")) == "null" {
			call.Arguments = json.RawMessage("{}")
		}
		list = append(list, call)
	}
	callsJSON, err := json.Marshal(list)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("cactus: encode calls: %w", err)
	}
	if system, err = cString("system", options.System, false); err != nil {
		return nil, nil, nil, err
	}
	return system, append(toolsJSON, 0), append(callsJSON, 0), nil
}

// renderLocked calls the engine with a buffer of size bytes, and once more
// with the size it asks for when that is too small. The caller must hold the
// runtime mutex.
func renderLocked(api *nativeAPI, system, tools, calls []byte, size int) (RenderedPrompt, error) {
	buffer := make([]byte, size)
	code := api.render(bytePointer(system), bytePointer(tools), bytePointer(calls), buffer, int32(len(buffer)))
	if code < 0 {
		err := api.failure("render", code, "")
		match := bytesNeeded.FindStringSubmatch(err.Error())
		if match == nil {
			return RenderedPrompt{}, err
		}
		needed, convErr := strconv.Atoi(match[1])
		if convErr != nil || needed <= len(buffer) || needed > maxRenderBufferSize {
			return RenderedPrompt{}, err
		}
		buffer = make([]byte, needed)
		code = api.render(bytePointer(system), bytePointer(tools), bytePointer(calls), buffer, int32(len(buffer)))
	}
	data, err := nativeOutput(api, "render", code, buffer)
	if err != nil {
		return RenderedPrompt{}, err
	}
	var rendered RenderedPrompt
	if err := json.Unmarshal(data, &rendered); err != nil {
		return RenderedPrompt{}, fmt.Errorf("cactus: decode rendered prompt: %w", err)
	}
	return rendered, nil
}
