package cactus

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"time"
)

type agent struct {
	runtime       *processRuntime
	generation    int
	tuned         bool
	calibrated    bool
	stateless     bool
	handlers      map[string]ToolHandler
	system        []byte
	tools         []byte
	weightsPath   string
	toolIndexPath []byte
	buffer        []byte
}

// New initializes an Agent, downloading the selected engine and any required
// base weights when they are not cached. Generation 3 is the default.
func New(ctx context.Context, config Config) (*Agent, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	prepared, err := prepareAgent(config)
	if err != nil {
		return nil, err
	}

	config.Generation = prepared.generation
	libraryPath, err := resolveLibraryPath(ctx, config)
	if err != nil {
		return nil, err
	}
	if prepared.generation == 3 && !prepared.tuned {
		prepared.weightsPath, err = fetchBaseWeights(ctx, FetchOptions{
			Generation: prepared.generation,
			CacheDir:   config.CacheDir,
		})
		if err != nil {
			return nil, err
		}
		prepared.weightsPath, err = filepath.Abs(prepared.weightsPath)
		if err != nil {
			return nil, fmt.Errorf("cactus: resolve base weights path: %w", err)
		}
	}
	prepared.runtime = runtimes[prepared.generation]

	prepared.runtime.mu.Lock()
	defer prepared.runtime.mu.Unlock()
	if err := prepared.runtime.ensureLibraryLocked(libraryPath, prepared.generation); err != nil {
		return nil, err
	}
	if err := prepared.runtime.bindLocked(prepared); err != nil {
		return nil, err
	}
	return prepared, nil
}

func prepareAgent(config Config) (*Agent, error) {
	generation := config.Generation
	if config.WeightsPath != "" {
		var err error
		generation, err = WeightsGeneration(config.WeightsPath)
		if err != nil {
			return nil, err
		}
	}
	release, err := releaseFor(generation)
	if err != nil {
		return nil, err
	}
	schemas := make([]ToolSchema, 0, len(config.Tools))
	handlers := make(map[string]ToolHandler, len(config.Tools))
	for _, tool := range config.Tools {
		schemas = append(schemas, tool.Schema)
		if tool.Handler != nil {
			handlers[tool.Schema.Name] = tool.Handler
		}
	}
	toolsJSON, err := encodeTools(schemas)
	if err != nil {
		return nil, err
	}
	system, err := cString("system", config.System, false)
	if err != nil {
		return nil, err
	}
	now := config.now
	if now == nil {
		now = time.Now
	}
	if config.AutoDate {
		system = append([]byte(withDateFact(config.System, now())), 0)
	}
	tools, err := cString("tools", string(toolsJSON), false)
	if err != nil {
		return nil, err
	}
	toolIndexPath, err := cString("tool index path", config.ToolIndexPath, true)
	if err != nil {
		return nil, err
	}

	weightsPath := config.WeightsPath
	if weightsPath != "" {
		weightsPath, err = filepath.Abs(weightsPath)
		if err != nil {
			return nil, fmt.Errorf("cactus: resolve weights path: %w", err)
		}
	}
	bufferSize := config.BufferSize
	if bufferSize == 0 {
		bufferSize = DefaultBufferSize
	}
	if bufferSize < 2 || bufferSize > math.MaxInt32 {
		return nil, fmt.Errorf("cactus: invalid buffer size %d", bufferSize)
	}

	return &Agent{
		generation:    release.generation,
		tuned:         config.WeightsPath != "",
		calibrated:    config.WeightsPath == "",
		stateless:     config.Stateless,
		handlers:      handlers,
		system:        system,
		facts:         config.System,
		autoDate:      config.AutoDate,
		now:           now,
		tools:         tools,
		weightsPath:   weightsPath,
		toolIndexPath: toolIndexPath,
		buffer:        make([]byte, bufferSize),
	}, nil
}

// encodeTools validates tool schemas and encodes them as the engine reads
// them, with empty parameters as an empty object.
func encodeTools(schemas []ToolSchema) ([]byte, error) {
	encoded := make([]ToolSchema, 0, len(schemas))
	seen := make(map[string]struct{}, len(schemas))
	for _, schema := range schemas {
		if schema.Name == "" {
			return nil, errors.New("cactus: tool name is empty")
		}
		if _, exists := seen[schema.Name]; exists {
			return nil, fmt.Errorf("cactus: duplicate tool %q", schema.Name)
		}
		seen[schema.Name] = struct{}{}
		parameters := bytes.Trim(schema.Parameters, " \t\r\n")
		switch {
		case len(parameters) == 0 || bytes.Equal(parameters, []byte("null")):
			schema.Parameters = json.RawMessage(`{"type":"object","properties":{}}`)
		case !json.Valid(parameters):
			return nil, fmt.Errorf("cactus: tool %q: parameters are not valid JSON", schema.Name)
		case parameters[0] != '{':
			return nil, fmt.Errorf("cactus: tool %q: parameters are not a JSON object", schema.Name)
		}
		encoded = append(encoded, schema)
	}
	data, err := json.Marshal(encoded)
	if err != nil {
		return nil, fmt.Errorf("cactus: encode tools: %w", err)
	}
	return data, nil
}

func resolveLibraryPath(ctx context.Context, config Config) (string, error) {
	path := config.LibraryPath
	if path == "" {
		variables, err := LibraryPathEnv(config.Generation)
		if err != nil {
			return "", err
		}
		for _, variable := range variables {
			if path = os.Getenv(variable); path != "" {
				break
			}
		}
	}
	if path != "" {
		absolute, err := filepath.Abs(path)
		if err != nil {
			return "", fmt.Errorf("cactus: resolve library path: %w", err)
		}
		return absolute, nil
	}
	return fetchEngineLibrary(ctx, FetchOptions{
		Generation: config.Generation,
		CacheDir:   config.CacheDir,
	})
}

// Complete performs raw inference without applying response validation;
// Validation is what the engine reports.
func (a *Agent) Complete(ctx context.Context, text string, maxNewTokens int) (Response, error) {
	return a.complete(ctx, text, maxNewTokens, a.stateless)
}

func (a *Agent) complete(ctx context.Context, text string, maxNewTokens int, reset bool) (Response, error) {
	if err := ctx.Err(); err != nil {
		return Response{}, err
	}
	if maxNewTokens == 0 {
		maxNewTokens = DefaultMaxNewTokens
	}
	if maxNewTokens < 1 || maxNewTokens > math.MaxInt32 {
		return Response{}, fmt.Errorf("cactus: invalid max new tokens %d", maxNewTokens)
	}
	input, err := cString("input", text, false)
	if err != nil {
		return Response{}, err
	}

	a.runtime.mu.Lock()
	defer a.runtime.mu.Unlock()
	if err := ctx.Err(); err != nil {
		return Response{}, err
	}
	if reset {
		// Clear first, so the bind does not replay turns about to be discarded.
		a.history = nil
	}
	if len(a.history) == 0 {
		a.startLocked()
	}
	if err := a.runtime.bindLocked(a); err != nil {
		return Response{}, err
	}
	if reset {
		a.runtime.api.reset()
	}
	clear(a.buffer)
	code := a.runtime.api.complete(
		bytePointer(input),
		int32(maxNewTokens),
		a.buffer,
		int32(len(a.buffer)),
	)
	if code >= 0 {
		// The engine keeps an accepted turn whatever its response says,
		// such as a truncated answer.
		a.history = append(a.history, turn{input: input, maxNewTokens: int32(maxNewTokens)})
	}
	return a.decodeResponse(code)
}

// decodeResponse is called with the runtime mutex held.
func (a *Agent) decodeResponse(code int32) (Response, error) {
	data, err := nativeOutput(a.runtime.api, "complete", code, a.buffer)
	if err != nil {
		return Response{}, err
	}
	var response Response
	if err := json.Unmarshal(data, &response); err != nil {
		return Response{}, fmt.Errorf("cactus: decode response: %w", err)
	}
	if response.Type == "" {
		return Response{}, errors.New("cactus: response type is empty")
	}
	if !a.calibrated {
		response.Confidence = nil
	}
	return response, nil
}

// nativeOutput reads diagnostics before any other native call can overwrite them.
// The caller must hold the runtime mutex.
func nativeOutput(api *nativeAPI, operation string, code int32, buffer []byte) ([]byte, error) {
	if code < 0 {
		return nil, api.failure(operation, code, cStringPrefix(buffer))
	}
	end := bytes.IndexByte(buffer, 0)
	if end < 0 {
		return nil, errors.New("cactus: engine response exceeds buffer")
	}
	return buffer[:end], nil
}

// cStringPrefix returns the bytes of buffer before its first NUL, or all of
// it without one.
func cStringPrefix(buffer []byte) string {
	if end := bytes.IndexByte(buffer, 0); end >= 0 {
		return string(buffer[:end])
	}
	return string(buffer)
}

// Run completes a query, rejects engine validation warnings, and executes
// accepted tool calls until the model returns a final response. It uses
// ValidateResponse to reject an entire flagged turn before executing any tool
// calls, without retrying, and returns the raw flagged response together with
// results from earlier completed rounds.
//
// The model emits the calls of a multi-step request together, and can call a
// tool again after seeing its result, often with altered arguments. It does so
// less when the result states the outcome, such as {"status":"created"}, than
// when it is nil, "ok" or empty. Run executes each tool in one turn at most,
// counting failed calls: it stops before a turn that calls a tool an earlier
// turn executed and returns that response, after validation, without an
// error. Its calls repeat completed work; do not execute them. A manual loop
// with Complete needs its own guard.
//
// When Run returns calls it did not execute, after a rejected turn, a
// repeated tool or the last step, a stateful agent on the Cactus engine waits
// for their results: send them, one per call in call order, with Complete,
// or call Reset before the next request. When Run fails after a call turn,
// such as on a cancelled context, call Reset.
//
// Response.StopReason says why Run stopped: StopDone when the model answered
// without calls, StopRepeated before a repeated tool, StopTruncated when the
// last turn ran out of tokens, StopMaxSteps when the steps ran out with calls
// left, and StopRejected, with the error, when validation rejected a turn.
func (a *Agent) Run(ctx context.Context, query string, maxSteps, maxNewTokens int) (Response, error) {
	if maxSteps == 0 {
		maxSteps = DefaultMaxSteps
	}
	if maxSteps < 1 {
		return Response{}, fmt.Errorf("cactus: invalid max steps %d", maxSteps)
	}

	response, err := a.Complete(ctx, query, maxNewTokens)
	if err != nil {
		return Response{}, err
	}
	executed := make([]any, 0)
	used := make(map[string]bool)
	if err := ValidateResponse(response); err != nil {
		response.Results = executed
		response.StopReason = StopRejected
		return response, fmt.Errorf("cactus: run: %w", err)
	}
	for range maxSteps {
		if response.Type != ResponseCall || len(response.FunctionCalls) == 0 ||
			usesTool(used, response.FunctionCalls) {
			break
		}

		results := make([]any, 0, len(response.FunctionCalls))
		for _, call := range response.FunctionCalls {
			result := a.execute(ctx, call)
			results = append(results, result)
			executed = append(executed, result)
		}
		for _, call := range response.FunctionCalls {
			used[call.Name] = true
		}
		payload, err := json.Marshal(results)
		if err != nil {
			return Response{}, fmt.Errorf("cactus: encode tool results: %w", err)
		}
		response, err = a.complete(ctx, string(payload), maxNewTokens, false)
		if err != nil {
			return Response{}, err
		}
		if err := ValidateResponse(response); err != nil {
			response.Results = executed
			response.StopReason = StopRejected
			return response, fmt.Errorf("cactus: run: %w", err)
		}
	}
	response.Results = executed
	response.StopReason = runStopReason(response, used)
	return response, nil
}

// runStopReason classifies the last response of a Run that was not rejected.
// A repeat comes first: more steps would not execute that turn either.
func runStopReason(response Response, used map[string]bool) StopReason {
	calls := response.Type == ResponseCall && len(response.FunctionCalls) > 0
	switch {
	case calls && usesTool(used, response.FunctionCalls):
		return StopRepeated
	case response.ErrorCode != nil && *response.ErrorCode == "truncated":
		return StopTruncated
	case calls:
		return StopMaxSteps
	default:
		return StopDone
	}
}

// usesTool reports whether a call in turn names a tool in used.
func usesTool(used map[string]bool, turn []FunctionCall) bool {
	for _, call := range turn {
		if used[call.Name] {
			return true
		}
	}
	return false
}

// Close releases the agent's native binding and response buffer. Later calls
// return ErrClosed. Close is idempotent and does not unload the engine or its
// weights, which remain available to other agents in the process.
func (a *Agent) Close() error {
	a.runtime.mu.Lock()
	defer a.runtime.mu.Unlock()
	if a.runtime.active == a {
		a.runtime.active = nil
	}
	a.closed = true
	a.buffer = nil
	a.history = nil
	return nil
}

// Reset rewinds the conversation.
func (a *Agent) Reset(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	a.runtime.mu.Lock()
	defer a.runtime.mu.Unlock()
	if err := ctx.Err(); err != nil {
		return err
	}
	a.history = nil
	a.startLocked()
	if err := a.runtime.bindLocked(a); err != nil {
		return err
	}
	a.runtime.api.reset()
	return nil
}

// startLocked takes the automatic date fact again when a conversation starts.
// A changed fact unbinds the agent, so the next bind initializes the engine
// with it. The caller must hold the runtime mutex.
func (a *Agent) startLocked() {
	if !a.autoDate {
		return
	}
	system := append([]byte(withDateFact(a.facts, a.now())), 0)
	if bytes.Equal(system, a.system) {
		return
	}
	a.system = system
	if a.runtime.active == a {
		a.runtime.active = nil
	}
}

func (a *Agent) execute(ctx context.Context, call FunctionCall) any {
	handler, ok := a.handlers[call.Name]
	if !ok {
		return map[string]string{"error": "unknown tool: " + call.Name}
	}
	arguments := call.Arguments
	if len(arguments) == 0 || bytes.Equal(arguments, []byte("null")) {
		arguments = json.RawMessage("{}")
	}
	result, err := handler(ctx, arguments)
	if err != nil {
		return map[string]string{"error": err.Error()}
	}
	return result
}

func cString(name, value string, nullable bool) ([]byte, error) {
	if strings.IndexByte(value, 0) >= 0 {
		return nil, fmt.Errorf("cactus: %s contains NUL", name)
	}
	if nullable && value == "" {
		return nil, nil
	}
	return append([]byte(value), 0), nil
}

func bytePointer(value []byte) *byte {
	if len(value) == 0 {
		return nil
	}
	return &value[0]
}
