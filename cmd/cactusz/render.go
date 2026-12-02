package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"

	"github.com/zbiljic/cactus-go"
)

func (a *application) runRender(ctx context.Context, args []string) error {
	flags := a.flagSet(
		"Print how the Cactus engine presents session facts, tools and calls to the model.\n"+
			"It needs no weights.",
		"render [options]",
	)
	toolsPath := flags.String("tools", "", "path to a JSON array of tool schemas")
	system := flags.String("system", "", "session facts supplied as text")
	systemFile := flags.String("system-file", "", "path to session facts")
	callsPath := flags.String("calls", "", `path to a JSON array of {"name","arguments"} calls`)
	libraryPath := flags.String("library", "", "path to the engine shared library")
	cacheDir := flags.String("cache", "", "engine cache directory")
	pretty := flags.Bool("pretty", false, "indent JSON")
	field := flags.String("field", "", "print one part as text: system, tools, calls or valid")
	if err := parseFlags(flags, args); err != nil {
		return err
	}
	if flags.NArg() != 0 {
		return usageError{errors.New("render takes no arguments")}
	}
	switch *field {
	case "", "system", "tools", "calls", "valid":
	default:
		return usageError{fmt.Errorf("unknown --field %q; want system, tools, calls or valid", *field)}
	}
	facts, err := readSystem(*system, *systemFile)
	if err != nil {
		return err
	}
	schemas, err := readToolSchemas(*toolsPath)
	if err != nil {
		return err
	}
	var calls []cactus.FunctionCall
	if *callsPath != "" {
		data, err := readFileLimited(*callsPath, maxInputSize)
		if err != nil {
			return fmt.Errorf("read calls: %w", err)
		}
		if err := json.Unmarshal(data, &calls); err != nil {
			return fmt.Errorf("decode calls: %w", err)
		}
	}
	rendered, err := a.deps.render(ctx, cactus.RenderOptions{
		System:      facts,
		Tools:       schemas,
		Calls:       calls,
		LibraryPath: *libraryPath,
		CacheDir:    *cacheDir,
	})
	if err != nil {
		return err
	}
	switch *field {
	case "system":
		_, err = fmt.Fprintln(a.stdout, rendered.System)
	case "tools":
		_, err = fmt.Fprintln(a.stdout, rendered.Tools)
	case "calls":
		_, err = fmt.Fprintln(a.stdout, rendered.Calls)
	case "valid":
		_, err = fmt.Fprintln(a.stdout, rendered.Valid)
	default:
		return writeJSON(a.stdout, rendered, *pretty)
	}
	return err
}
