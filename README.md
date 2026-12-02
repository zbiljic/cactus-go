# cactus-go

`cactus-go` is a community-maintained Go library for running
[Cactus](https://github.com/cactus-compute/cactus) on-device models: Needle
tool calling, Whistle speech and Mirage vision.

It provides:

- CGO-free native engine loading
- Needle 2 and Needle 3, with Needle 3 as the default
- automatic, checksum-verified engine and base-weight downloads
- high-level and manual completion loops
- typed Go tool handlers
- structured response extraction
- Needle 3 text embeddings
- opt-in Whistle speech transcription, live streaming and audio tool calling
- opt-in Mirage image description, text recognition and form extraction

> This project is in early development and its API may change.

## Install

Requires Go 1.25 or newer.

```sh
go get github.com/zbiljic/cactus-go
```

Engine builds are available for macOS, Linux (glibc and musl), and Windows on
amd64 and arm64.

## Quick Start

```go
package main

import (
	"context"
	"fmt"
	"log"

	"github.com/zbiljic/cactus-go"
)

type weatherArguments struct {
	City string `json:"city" jsonschema:"description=City whose weather should be returned."`
}

func main() {
	ctx := context.Background()
	weather := cactus.NewTool(
		"get_weather",
		"Get the current weather for a city.",
		func(_ context.Context, arguments weatherArguments) (string, error) {
			return "Clear in " + arguments.City, nil
		},
	)

	agent, err := cactus.New(ctx, cactus.Config{Tools: []cactus.Tool{weather}})
	if err != nil {
		log.Fatal(err)
	}
	response, err := agent.Run(
		ctx,
		"What is the weather in Lagos?",
		cactus.DefaultMaxSteps,
		cactus.DefaultMaxNewTokens,
	)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(response.Results)
}
```

By default, `cactus.New` downloads and caches the pinned
[Cactus engine](https://huggingface.co/Cactus-Compute/cactus) (4.2.2) and the
`needle3.cact` base weights (~35 MB) from the
[Needle 3 model repository](https://huggingface.co/Cactus-Compute/needle3).
Subsequent runs use the cached files. No Python installation is required.

## Tool triggers

Opt into regex routing by assigning triggers after `NewTool`, using the weather
tool above:

```go
weather.Schema.Triggers = []string{`\bweather\b`, `\bforecast\b`}
```

The native engine interprets the patterns and matches them case-insensitively.
Matching triggers can bypass the engine's confidence floor; application confidence
policies and response validation still apply.

## Independent requests

Agents retain conversation context by default. Set `Stateless: true` for
independent requests:

```go
agent, err := cactus.New(ctx, cactus.Config{Tools: tools, Stateless: true})
```

Each `Complete` or `Run` starts with a fresh conversation; `Run` retains context
between its tool rounds. Keep the default stateful mode for manual tool loops
that feed results back through `Complete`, and call `Reset` between independent
queries.

## System facts

`Config.System` carries environment state as facts, not instructions, such as
`date`, `locale`, `device`, `battery`, `network`, `location`, `user` and
`assistant`. The engine resolves relative dates such as "tomorrow" or
"March 4th" only against a `date:` fact; without one, they stay as written,
such as `"date":"tomorrow"`. `DateFact` writes it in the expected form:

```go
agent, err := cactus.New(ctx, cactus.Config{
	Tools:  tools,
	System: cactus.DateFact(time.Now()) + "; locale: en-US",
})
```

By default the agent sends `System` as written for its whole life. Set
`Config.AutoDate` to take the local date when each conversation starts: the
agent puts the date fact in front of `System` when the agent is created, at the
first request after creation or `Reset`, and on every stateless request. A
conversation keeps the date it started with. When `System` already carries a
date, a `date:` key or a date such as `2030-01-01`, it is sent as written. The
fact is stamped to the minute, and a new stamp initializes the engine again, so
a stateless agent does that on its first request in each new minute.
Upstream Cactus turns this on by default; here it is opt-in.

`System` may also be a JSON object. The engine reads its members as the same
facts, `date`, `locale` and the other known keys first and the rest after
them, and an ISO timestamp under `date` becomes the `date:` fact. `AutoDate`
adds a `"date"` member first and keeps the other members as written:

```go
agent, err := cactus.New(ctx, cactus.Config{
	Tools:    tools,
	System:   `{"locale":"en-US","device":"phone"}`,
	AutoDate: true,
})
```

## Inspecting the prompt

The model reads facts, tools and its own calls as the engine renders them, not
as they were written. `Render` returns that rendering from the Cactus engine
without loading weights, with the tools encoded as `New` sends them:

```go
rendered, err := cactus.Render(ctx, cactus.RenderOptions{
	System: `{"locale":"en-US","date":"2026-07-21T14:30"}`,
	Tools:  []cactus.ToolSchema{weather.Schema},
	Calls:  []cactus.FunctionCall{{Name: "get_weather", Arguments: json.RawMessage(`{"city":"Oslo"}`)}},
})
// rendered.System is "date: 2026-07-21 Tue 14:30; locale: en-US", rendered.Tools
// states constraints such as minimum and maximum as description phrases, and
// rendered.Valid reports whether the calls fit the tools.
```

Rendering leaves every agent's conversation as it was. Needle 2 has no
renderer.

## Validation

`Run` rejects a turn the engine flags as negated or ungrounded before executing
any of its calls. `Validation` is what the engine reports: a number the
conversation and system facts never state, a string an English request never
states, and a date whose year the conversation never writes while it writes
another. Manual loops call `ValidateResponse`:

```go
if err := cactus.ValidateResponse(response); err != nil {
	log.Fatal(err)
}
```

## Repeated calls

The model emits the calls of a multi-step request together, and can call a tool
again after seeing its result, often with altered arguments such as a different
year. It does so less when a handler's result states the outcome, such as
`{"status": "created", "title": "Dentist"}`, than when it is `nil`, `"ok"` or
empty.

`Run` executes each tool in one turn at most, counting failed calls: it stops
before a turn that calls a tool an earlier turn executed and returns that
response, after validation, without an error. Its calls repeat completed work,
so do not execute them. A manual loop with `Complete` needs its own guard.

`Run` sets `Response.StopReason` to say why it stopped: `StopDone` when the
model answered without calls, including a refusal; `StopRepeated` for this
stop; `StopTruncated` when `maxNewTokens` ran out; `StopMaxSteps` when the
steps ran out with calls left unexecuted; or `StopRejected` when validation
rejected a turn, with the error returned too.

## Pending calls

After a turn with calls, the Cactus engine waits for their results: the next
`Complete` must send a JSON array with one result per call, in call order.
Any other input, audio included, returns an error and leaves the conversation
as it was. When `Run` returns calls it did not execute, because it rejected the
turn, the turn repeats a tool or `maxSteps` ran out, a stateful agent is in
this state too: send the results or call `Reset` before the next request.
When `Run` fails after a call turn, such as on a cancelled context, call
`Reset`. `Stateless: true` agents reset before each request. The Needle 2 engine does
not enforce this.

## Closing

`Close` releases an agent's response buffer and native binding; later calls
return `ErrClosed`. The engine and loaded weights stay in the process for other
agents. `Whistle` and `Mirage` have the same `Close`.

## Threads

The Cactus engine picks a CPU thread count automatically. `SetThreads` sets a
process-wide count for the Needle 3, Whistle and Mirage weights loaded after
the call; zero restores the automatic count. The engine reads it when it loads
weights, and loaded weights keep the count they were loaded with, so call it
before the first `New`, `NewWhistle` or `NewMirage`:

```go
if err := cactus.SetThreads(2); err != nil {
	log.Fatal(err)
}
```

The Needle 2 engine ignores it. `cactusz` takes the same setting as `--threads`.

## Text embeddings

Needle 3 agents expose text features as `[]float32`:

```go
vector, err := agent.Embed(ctx, "turn on the kitchen lights")
```

`Embed` does not reset the conversation, including in stateless mode. Switching
agents still follows the conversation rules below. Needle 2 agents return
`ErrEmbeddingUnsupported`.

The base model uses confidence-head probe features rather than a trained
contrastive retrieval head. Evaluate similarity on your own data; this API does
not enable automatic tool retrieval. See the [cosine-ranking example](examples/embeddings)
and [upstream embedding notes](https://cactuscompute.com/blog/porting-needle).

To check finite, repeatable vectors and a tool-result continuation with an
embedding between turns against the real engine:

```sh
CACTUS_TEST_NATIVE=1 go test -run '^TestNativeEmbeddings$' -v .
```

## Speech

`NewWhistle` adds optional speech transcription, live streaming transcription,
audio tool calling and speech encoder features on the Cactus engine. It accepts 16 kHz mono `[]float32` PCM of
any length. Speech weights are downloaded only when requested.

See the [speech guide](docs/speech.md) for the API, supported languages and offline
setup, or try the [PCM example](examples/transcribe).

## Vision

`NewMirage` adds optional image understanding on the Cactus engine:

- `Describe` returns the scene, the objects with boxes, masks and attributes,
  the recognized text lines and the relations between objects.
- `Extract` fills an ordered form of choice, count and text fields.

It accepts any `image.Image`, or packed RGB through `*RGBImage`. Vision weights
are downloaded only when requested, and loading them keeps the loaded text and
speech models.

```go
vision, err := cactus.NewMirage(ctx, cactus.MirageConfig{})
if err != nil {
	log.Fatal(err)
}
description, err := vision.Describe(ctx, img, cactus.DescribeOptions{})
```

`DecodeImage` reads PNG, JPEG and GIF with the standard library and rotates
JPEG and PNG photos upright by their EXIF orientation, as upstream does.
See the [vision guide](docs/vision.md) for options, forms, coordinates and
offline setup, or try the [image example](examples/describe-image).

## Model generations

Use `Generation: 2` for the embedded Needle 2 model (engine 2.0.4):

```go
agent, err := cactus.New(ctx, cactus.Config{
	Generation: 2,
	Tools:      tools,
})
```

`Generation: 0` and `Generation: 3` select Needle 3, which runs on the Cactus
engine. A custom `WeightsPath` selects the compatible engine from the `.cact`
header, taking precedence over
`Generation`. Custom Needle 3 archives retain the engine's confidence scores
when their metadata carries a recognized confidence head, including platform
fine-tunes and the published base archive supplied through `WeightsPath`.
Custom Needle 2 weights and recognized text archives without a valid confidence
head report `Confidence == nil`. Unrecognized
model-kind metadata is rejected before loading. Automatically loaded
base weights retain the engine's confidence scores.

Both generations can run in the same process, with separate native runtimes.
Each agent keeps its own conversation. An agent that runs again after another
agent of its generation was created or ran first sends its turns since the last
`Reset` again (an audio turn as its transcript, or as an empty turn when it had
none, such as silence), so a switch costs about as much as those turns. Call
`Reset` or use `Stateless` to start over.
After loading custom Needle 2 weights, returning to its embedded base model
requires a separate process. Needle 3 can reload its base archive.

Use `LibraryPath` for an existing, trusted engine matching the selected
generation. When `LibraryPath` is empty, the environment overrides are
`CACTUS_LIB_PATH` for generation 3, and `NEEDLE2_LIB_PATH`, then
`NEEDLE_LIB_PATH`, for Needle 2 (`LibraryPathEnv` lists them). A Needle 3
library override still downloads missing base weights unless `WeightsPath` is
supplied.

Each generation binds one native ABI: `needle_*` from the Needle 2 engine and
`cactus_*` from the Cactus engine. A library missing any function of that ABI
is rejected with `ErrUnsupportedABI` before inference. Cactus engine failures
include the engine's detailed native message.

`FetchEngine` prepares the library and required base weights for offline use.
`FetchOptions.Generation` selects the generation. By default, engines are cached
under `~/.cache/cactus/<engine-version>/<platform>/` and model weights under
`~/.cache/cactus/models/<checksum-prefix>/`, so an engine upgrade reuses
unchanged weights. `CacheDir` selects one exact directory for both. Needle 2 uses `libneedle.*` and the
Cactus engine uses `libcactus.*`, so the generations can share a custom cache
directory for the same platform. For offline use, fetch for the
target platform and generation, preserve the `.sha256` marker files, and use
the same cache directory at runtime. Markers contain the downloaded artifact hash
and installed file hash; cached downloads verify both. `CachedEngine` checks only
for the library and trusts the caller's file.

## Errors

Errors wrap sentinels for `errors.Is`: `ErrValidation` (also wrapped by `Run`),
`ErrUnsupportedGeneration`, `ErrEmbeddingUnsupported`,
`ErrUnsupportedABI`, `ErrUnsupportedPlatform`, `ErrEngineNotFound`,
`ErrStreamActive` and `ErrClosed`. A failed engine call is a `*NativeError` with the operation, the
native code and any engine diagnostic, for `errors.As`.

## Native engine diagnostics

The optional `cactusz` command can fetch the engine and verify that it loads:

```sh
go run github.com/zbiljic/cactus-go/cmd/cactusz@latest fetch
go run github.com/zbiljic/cactus-go/cmd/cactusz@latest doctor --smoke
go run github.com/zbiljic/cactus-go/cmd/cactusz@latest test
go run github.com/zbiljic/cactus-go/cmd/cactusz@latest describe photo.png
```

To run the checks against Needle 2 from a repository checkout:

```sh
go run ./cmd/cactusz fetch --generation 2
go run ./cmd/cactusz doctor --generation 2 --smoke
go run ./cmd/cactusz test --generation 2
```

`cactusz eval` scores a tool set against JSONL cases. Six ready suites, smart
home, media player, productivity, wearable, kitchen appliance and data capture,
are in [cmd/cactusz/testdata/environments](cmd/cactusz/testdata/environments)
with their failing cases on the pinned engine. Each still fails a critical
case there, so the command exits with status 1:

```sh
go run ./cmd/cactusz eval \
  --tools cmd/cactusz/testdata/environments/smart_home/tools.json \
  --system-file cmd/cactusz/testdata/environments/smart_home/system.txt \
  --cases cmd/cactusz/testdata/environments/smart_home/cases.jsonl
```

Responses preserve `suppressed_calls` for inspection. `Run` executes only
`function_calls`; it never executes suppressed calls automatically.

`cactusz render` prints the rendering for a tool file, optional facts and calls:

```sh
go run ./cmd/cactusz render --tools cmd/cactusz/testdata/environments/smart_home/tools.json --field tools
```

## Examples

- [Typed tool calling](examples/tool-call)
- [Structured extraction](examples/structured-extraction)
- [Manual completion loop](examples/manual-loop)
- [Engine downloads](examples/fetch-engine)
- [Text similarity](examples/embeddings)
- [Speech transcription from PCM](examples/transcribe)
- [Image description and forms](examples/describe-image)

## License

Licensed under the [MIT License](LICENSE).
