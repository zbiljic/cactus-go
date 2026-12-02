package main

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/zbiljic/cactus-go"
)

// writeRenderFiles writes a tool list, session facts and calls for render.
func writeRenderFiles(t *testing.T) (toolsPath, systemPath, callsPath string) {
	t.Helper()
	dir := t.TempDir()
	toolsPath = filepath.Join(dir, "tools.json")
	callsPath = filepath.Join(dir, "calls.json")
	systemPath = filepath.Join(dir, "system.txt")
	for path, data := range map[string]string{
		toolsPath:  `[{"name":"weather","description":"Get the weather."}]`,
		callsPath:  `[{"name":"weather","arguments":{"city":"Oslo"}}]`,
		systemPath: "locale: en-US\n",
	} {
		if err := os.WriteFile(path, []byte(data), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	return toolsPath, systemPath, callsPath
}

func TestRender(t *testing.T) {
	t.Parallel()

	toolsPath, systemPath, _ := writeRenderFiles(t)
	rendered := cactus.RenderedPrompt{System: "locale: en-US", Tools: `[{"name":"weather"}]`, Calls: "[]", Valid: true}
	for _, test := range []struct {
		name       string
		args       []string
		renderErr  error
		wantCode   int
		wantStdout string
		wantStderr string
	}{
		{name: "json", args: []string{"--tools", toolsPath}, wantStdout: `{"system":"locale: en-US","tools":"[{\"name\":\"weather\"}]","calls":"[]","valid":true}` + "\n"},
		{name: "pretty", args: []string{"--pretty"}, wantStdout: "{\n  \"system\": \"locale: en-US\",\n  \"tools\": \"[{\\\"name\\\":\\\"weather\\\"}]\",\n  \"calls\": \"[]\",\n  \"valid\": true\n}\n"},
		{name: "field tools", args: []string{"--field", "tools"}, wantStdout: `[{"name":"weather"}]` + "\n"},
		{name: "field valid", args: []string{"--field", "valid"}, wantStdout: "true\n"},
		{name: "unknown field", args: []string{"--field", "prompt"}, wantCode: 2, wantStderr: `unknown --field "prompt"`},
		{name: "both system flags", args: []string{"--system", "x", "--system-file", systemPath}, wantCode: 2, wantStderr: "--system and --system-file are mutually exclusive"},
		{name: "positional argument", args: []string{"x"}, wantCode: 2, wantStderr: "render takes no arguments"},
		{name: "render error", renderErr: errors.New("cactus: render failed"), wantCode: 1, wantStderr: "cactusz: cactus: render failed"},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()

			app, stdout, stderr := testApplication("")
			app.deps.render = func(context.Context, cactus.RenderOptions) (cactus.RenderedPrompt, error) {
				return rendered, test.renderErr
			}
			code := app.run(context.Background(), append([]string{"render"}, test.args...))
			if code != test.wantCode || !strings.Contains(stderr.String(), test.wantStderr) {
				t.Fatalf("exit code = %d, stderr = %q", code, stderr.String())
			}
			if test.wantCode == 0 && stdout.String() != test.wantStdout {
				t.Fatalf("stdout = %q, want %q", stdout.String(), test.wantStdout)
			}
		})
	}
}

func TestFactsFlagsConflict(t *testing.T) {
	t.Parallel()

	_, systemPath, _ := writeRenderFiles(t)
	for _, args := range [][]string{
		{"complete", "--system", "x", "--system-file", systemPath, "prompt"},
		{"render", "--system", "x", "--system-file", systemPath},
	} {
		app, _, stderr := testApplication("")
		if code := app.run(context.Background(), args); code != 2 {
			t.Fatalf("%s exit code = %d, stderr = %q", args[0], code, stderr.String())
		}
	}
}

func TestRenderOptions(t *testing.T) {
	t.Parallel()

	toolsPath, systemPath, callsPath := writeRenderFiles(t)
	app, _, stderr := testApplication("")
	var got cactus.RenderOptions
	app.deps.render = func(_ context.Context, options cactus.RenderOptions) (cactus.RenderedPrompt, error) {
		got = options
		return cactus.RenderedPrompt{}, nil
	}
	code := app.run(context.Background(), []string{
		"render", "--tools", toolsPath, "--system-file", systemPath, "--calls", callsPath, "--library", "lib.dylib", "--cache", "cache",
	})
	if code != 0 {
		t.Fatalf("exit code = %d, stderr = %q", code, stderr.String())
	}
	want := cactus.RenderOptions{
		System:      "locale: en-US",
		Tools:       []cactus.ToolSchema{{Name: "weather", Description: "Get the weather."}},
		Calls:       []cactus.FunctionCall{{Name: "weather", Arguments: json.RawMessage(`{"city":"Oslo"}`)}},
		LibraryPath: "lib.dylib",
		CacheDir:    "cache",
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("options = %+v, want %+v", got, want)
	}
}
