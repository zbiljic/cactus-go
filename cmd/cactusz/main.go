package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"strings"

	"github.com/zbiljic/cactus-go"
)

const maxInputSize = 8 << 20

var version = "dev"

// session is the subset of *cactus.Agent the commands use, so tests can
// substitute a fake.
type session interface {
	Complete(ctx context.Context, text string, maxNewTokens int) (cactus.Response, error)
	Reset(ctx context.Context) error
}

type dependencies struct {
	newAgent        func(context.Context, cactus.Config) (session, error)
	newMirage       func(context.Context, cactus.MirageConfig) (describer, error)
	render          func(context.Context, cactus.RenderOptions) (cactus.RenderedPrompt, error)
	fetchEngine     func(context.Context, cactus.FetchOptions) (string, error)
	cachedEngine    func(cactus.FetchOptions) (string, error)
	currentPlatform func() (cactus.Platform, error)
}

type application struct {
	stdin       io.Reader
	stdout      io.Writer
	stderr      io.Writer
	interactive bool
	deps        dependencies
}

type usageError struct{ err error }

func (e usageError) Error() string { return e.err.Error() }
func (e usageError) Unwrap() error { return e.err }

func main() {
	interactive := false
	if info, err := os.Stdin.Stat(); err == nil {
		interactive = info.Mode()&os.ModeCharDevice != 0
	}
	app := application{
		stdin:       os.Stdin,
		stdout:      os.Stdout,
		stderr:      os.Stderr,
		interactive: interactive,
		deps: dependencies{
			newAgent: func(ctx context.Context, config cactus.Config) (session, error) {
				agent, err := cactus.New(ctx, config)
				if err != nil {
					return nil, err
				}
				return agent, nil
			},
			newMirage: func(ctx context.Context, config cactus.MirageConfig) (describer, error) {
				vision, err := cactus.NewMirage(ctx, config)
				if err != nil {
					return nil, err
				}
				return vision, nil
			},
			render:          cactus.Render,
			fetchEngine:     cactus.FetchEngine,
			cachedEngine:    cactus.CachedEngine,
			currentPlatform: cactus.CurrentPlatform,
		},
	}
	os.Exit(app.run(context.Background(), os.Args[1:]))
}

func (a *application) run(ctx context.Context, args []string) int {
	if len(args) == 0 {
		a.printUsage()
		return 2
	}
	var err error
	switch args[0] {
	case "help", "-h", "--help":
		a.printUsage()
		return 0
	case "fetch":
		err = a.runFetch(ctx, args[1:])
	case "complete":
		err = a.runComplete(ctx, args[1:])
	case "eval":
		err = a.runEval(ctx, args[1:])
	case "describe":
		err = a.runDescribe(ctx, args[1:])
	case "render":
		err = a.runRender(ctx, args[1:])
	case "repl":
		err = a.runREPL(ctx, args[1:])
	case "test":
		err = a.runTest(ctx, args[1:])
	case "doctor":
		err = a.runDoctor(ctx, args[1:])
	case "version":
		err = a.runVersion(args[1:])
	default:
		err = usageError{fmt.Errorf("unknown command %q", args[0])}
	}
	if err == nil {
		return 0
	}
	if errors.Is(err, flag.ErrHelp) {
		return 0
	}
	fmt.Fprintf(a.stderr, "cactusz: %v\n", err)
	var usage usageError
	if errors.As(err, &usage) {
		return 2
	}
	return 1
}

func (a *application) printUsage() {
	fmt.Fprint(a.stderr, `Usage: cactusz <command> [options]

Commands:
  fetch       Download and verify an engine and its required base weights
  complete    Perform one raw model completion
  eval        Evaluate a tool set against JSONL prompt cases
  describe    Describe an image or fill a form from it with Mirage
  render      Show how the engine presents facts, tools and calls
  repl        Exercise a persistent model session interactively
  test        Run behavioral conformance checks against the model
  doctor      Diagnose the local engine installation
  version     Print CLI, engine, and platform versions

Run "cactusz <command> -h" for command-specific options.
`)
}

func (a *application) flagSet(description, synopsis string) *flag.FlagSet {
	command := strings.Fields(synopsis)[0]
	flags := flag.NewFlagSet(command, flag.ContinueOnError)
	flags.SetOutput(a.stderr)
	flags.Usage = func() {
		fmt.Fprintf(a.stderr, "Usage: cactusz %s\n\n%s\n\nOptions:\n", synopsis, description)
		flags.PrintDefaults()
	}
	return flags
}

func parseFlags(flags *flag.FlagSet, args []string) error {
	if err := flags.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return err
		}
		return usageError{err}
	}
	return nil
}

func (a *application) runFetch(ctx context.Context, args []string) error {
	flags := a.flagSet(
		"Download the engine and required base weights for a desktop platform.",
		"fetch [options]",
	)
	generation := flags.Int("generation", cactus.DefaultGeneration, "model generation (2 or 3)")
	platform := flags.String("platform", "", "target platform; empty selects the current platform")
	cacheDir := flags.String("cache", "", "engine cache directory")
	list := flags.Bool("list", false, "list supported platforms without downloading")
	if err := parseFlags(flags, args); err != nil {
		return err
	}
	if flags.NArg() != 0 {
		return usageError{errors.New("fetch does not accept positional arguments")}
	}
	if _, err := cactus.EngineVersionFor(*generation); err != nil {
		return usageError{err}
	}
	if *list {
		for _, supported := range cactus.SupportedPlatforms() {
			fmt.Fprintln(a.stdout, supported)
		}
		return nil
	}
	path, err := a.deps.fetchEngine(ctx, cactus.FetchOptions{
		Generation: *generation,
		Platform:   cactus.Platform(*platform),
		CacheDir:   *cacheDir,
	})
	if err != nil {
		return fmt.Errorf("fetch engine: %w", err)
	}
	fmt.Fprintln(a.stdout, path)
	return nil
}

type agentOptions struct {
	generation  int
	libraryPath string
	cacheDir    string
	weightsPath string
	toolsPath   string
	system      string
	systemFile  string
	autoDate    bool
	toolIndex   string
	bufferSize  int
	maxTokens   int
	threads     int
}

const threadsUsage = "CPU threads for the Cactus engine; 0 uses the engine's automatic count"

func addAgentFlags(flags *flag.FlagSet, options *agentOptions) {
	flags.IntVar(
		&options.generation, "generation", cactus.DefaultGeneration,
		"model generation (2 or 3); custom weights take precedence",
	)
	flags.StringVar(&options.libraryPath, "library", "", "path to the engine shared library")
	flags.StringVar(&options.cacheDir, "cache", "", "engine cache directory")
	flags.StringVar(&options.weightsPath, "weights", "", "path to tuned .cact weights")
	flags.StringVar(&options.toolsPath, "tools", "", "path to a JSON array of tool schemas")
	flags.StringVar(&options.system, "system", "", "session facts supplied as text")
	flags.StringVar(&options.systemFile, "system-file", "", "path to session facts")
	flags.BoolVar(&options.autoDate, "auto-date", false, "put the local date fact in front of the session facts")
	flags.StringVar(&options.toolIndex, "tool-index", "", "path to persistent tool embeddings")
	flags.IntVar(&options.bufferSize, "buffer-size", 0, "native response buffer size")
	flags.IntVar(&options.maxTokens, "max-tokens", cactus.DefaultMaxNewTokens, "response token limit")
	flags.IntVar(&options.threads, "threads", 0, threadsUsage)
}

func (a *application) agentConfig(options agentOptions) (cactus.Config, error) {
	system, err := readSystem(options.system, options.systemFile)
	if err != nil {
		return cactus.Config{}, err
	}
	if err := cactus.SetThreads(options.threads); err != nil {
		return cactus.Config{}, usageError{err}
	}
	schemas, err := readToolSchemas(options.toolsPath)
	if err != nil {
		return cactus.Config{}, err
	}
	var tools []cactus.Tool
	if schemas != nil {
		tools = make([]cactus.Tool, 0, len(schemas))
		for _, schema := range schemas {
			tools = append(tools, cactus.Tool{Schema: schema})
		}
	}
	return cactus.Config{
		Generation:    options.generation,
		Tools:         tools,
		System:        system,
		AutoDate:      options.autoDate,
		WeightsPath:   options.weightsPath,
		ToolIndexPath: options.toolIndex,
		BufferSize:    options.bufferSize,
		LibraryPath:   options.libraryPath,
		CacheDir:      options.cacheDir,
	}, nil
}

func (a *application) runComplete(ctx context.Context, args []string) error {
	flags := a.flagSet("Perform one model turn and print its response envelope.", "complete [options] [prompt]")
	var options agentOptions
	addAgentFlags(flags, &options)
	pretty := flags.Bool("pretty", false, "indent response JSON")
	promptFlag := flags.String("prompt", "", "input prompt; alternatively use arguments or stdin")
	if err := parseFlags(flags, args); err != nil {
		return err
	}
	if *promptFlag != "" && flags.NArg() != 0 {
		return usageError{errors.New("use either --prompt or positional prompt arguments")}
	}
	prompt := *promptFlag
	if flags.NArg() != 0 {
		prompt = strings.Join(flags.Args(), " ")
	}
	if prompt == "" {
		data, err := readLimited(a.stdin, maxInputSize)
		if err != nil {
			return fmt.Errorf("read prompt: %w", err)
		}
		prompt = string(data)
	}
	if strings.TrimSpace(prompt) == "" {
		return usageError{errors.New("prompt is empty")}
	}
	config, err := a.agentConfig(options)
	if err != nil {
		return err
	}
	agent, err := a.deps.newAgent(ctx, config)
	if err != nil {
		return fmt.Errorf("initialize agent: %w", err)
	}
	response, err := agent.Complete(ctx, prompt, options.maxTokens)
	if err != nil {
		return fmt.Errorf("complete: %w", err)
	}
	return writeJSON(a.stdout, response, *pretty)
}

func (a *application) runREPL(ctx context.Context, args []string) error {
	flags := a.flagSet("Run a persistent manual completion session.", "repl [options]")
	var options agentOptions
	addAgentFlags(flags, &options)
	pretty := flags.Bool("pretty", false, "indent response JSON")
	if err := parseFlags(flags, args); err != nil {
		return err
	}
	if flags.NArg() != 0 {
		return usageError{errors.New("repl does not accept positional arguments")}
	}
	config, err := a.agentConfig(options)
	if err != nil {
		return err
	}
	agent, err := a.deps.newAgent(ctx, config)
	if err != nil {
		return fmt.Errorf("initialize agent: %w", err)
	}
	if a.interactive {
		fmt.Fprintln(a.stderr, "Enter prompts or tool-result JSON. Use .help for commands.")
	}
	scanner := bufio.NewScanner(a.stdin)
	scanner.Buffer(make([]byte, 64*1024), maxInputSize)
	// The exit status reports whether the last completion failed.
	lastFailed := false
	end := func() error {
		if lastFailed {
			return errors.New("last completion failed")
		}
		return nil
	}
	for {
		if a.interactive {
			fmt.Fprint(a.stderr, "cactusz> ")
		}
		if !scanner.Scan() {
			break
		}
		input := strings.TrimSpace(scanner.Text())
		if input == "" {
			continue
		}
		switch input {
		case ".quit", ".exit":
			return end()
		case ".help":
			fmt.Fprintln(a.stderr, ".reset  rewind the conversation")
			fmt.Fprintln(a.stderr, ".quit   exit cactusz")
			continue
		case ".reset":
			if err := agent.Reset(ctx); err != nil {
				return fmt.Errorf("reset: %w", err)
			}
			fmt.Fprintln(a.stderr, "session reset")
			continue
		}
		response, err := agent.Complete(ctx, input, options.maxTokens)
		if err != nil {
			// The engine refuses a prompt while calls wait for results; keep
			// the session so the user can send them or reset.
			var native *cactus.NativeError
			if ctx.Err() != nil || !errors.As(err, &native) {
				return fmt.Errorf("complete: %w", err)
			}
			fmt.Fprintf(a.stderr, "complete: %v\n", err)
			lastFailed = true
			continue
		}
		lastFailed = false
		if err := writeJSON(a.stdout, response, *pretty); err != nil {
			return err
		}
	}
	if err := scanner.Err(); err != nil {
		return fmt.Errorf("read input: %w", err)
	}
	return end()
}

func (a *application) runDoctor(ctx context.Context, args []string) error {
	flags := a.flagSet("Check local engine discovery, loading, and initialization.", "doctor [options]")
	generation := flags.Int(
		"generation", cactus.DefaultGeneration,
		"model generation (2 or 3); custom weights take precedence",
	)
	libraryPath := flags.String("library", "", "path to the engine shared library")
	cacheDir := flags.String("cache", "", "engine cache directory")
	weightsPath := flags.String("weights", "", "path to tuned .cact weights")
	bufferSize := flags.Int("buffer-size", 0, "native response buffer size")
	smoke := flags.Bool("smoke", false, "perform one no-tools completion")
	maxTokens := flags.Int("max-tokens", 32, "smoke-test response token limit")
	if err := parseFlags(flags, args); err != nil {
		return err
	}
	if flags.NArg() != 0 {
		return usageError{errors.New("doctor does not accept positional arguments")}
	}
	if *weightsPath != "" {
		var err error
		*generation, err = cactus.WeightsGeneration(*weightsPath)
		if err != nil {
			return err
		}
	}
	engineVersion, err := cactus.EngineVersionFor(*generation)
	if err != nil {
		return usageError{err}
	}
	platform, err := a.deps.currentPlatform()
	if err != nil {
		fmt.Fprintf(a.stdout, "✗ Platform: %s/%s\n", runtime.GOOS, runtime.GOARCH)
		return err
	}
	fmt.Fprintf(a.stdout, "✓ Platform: %s\n", platform)
	fmt.Fprintf(a.stdout, "✓ Engine version: %s\n", engineVersion)

	path, source, err := a.findLibrary(*libraryPath, *cacheDir, *generation)
	if err != nil {
		fmt.Fprintln(a.stdout, "✗ Library: not found")
		return fmt.Errorf("%w; run `cactusz fetch --generation %d`", err, *generation)
	}
	fmt.Fprintf(a.stdout, "✓ Library: %s (%s)\n", path, source)

	agent, err := a.deps.newAgent(ctx, cactus.Config{
		Generation:  *generation,
		CacheDir:    *cacheDir,
		LibraryPath: path,
		WeightsPath: *weightsPath,
		BufferSize:  *bufferSize,
	})
	if err != nil {
		fmt.Fprintln(a.stdout, "✗ Native ABI and initialization")
		return err
	}
	fmt.Fprintln(a.stdout, "✓ Native ABI and initialization")
	if err := agent.Reset(ctx); err != nil {
		fmt.Fprintln(a.stdout, "✗ Reset")
		return err
	}
	fmt.Fprintln(a.stdout, "✓ Reset")
	if !*smoke {
		fmt.Fprintln(a.stdout, "○ Smoke test: skipped (use --smoke)")
		return nil
	}
	response, err := agent.Complete(ctx, "hello", *maxTokens)
	if err != nil {
		fmt.Fprintln(a.stdout, "✗ Smoke test")
		return err
	}
	fmt.Fprintf(
		a.stdout,
		"✓ Smoke test: type=%s prefill=%.1f tok/s decode=%.1f tok/s peak_ram=%.1f MB\n",
		response.Type,
		response.PrefillTPS,
		response.DecodeTPS,
		response.PeakRAMMB,
	)
	return nil
}

func (a *application) findLibrary(
	configured, cacheDir string,
	generation int,
) (string, string, error) {
	if generation == 0 {
		generation = cactus.DefaultGeneration
	}
	path, source := configured, "--library"
	if path == "" {
		variables, err := cactus.LibraryPathEnv(generation)
		if err != nil {
			return "", "", err
		}
		for _, variable := range variables {
			if path, source = os.Getenv(variable), variable; path != "" {
				break
			}
		}
	}
	if path == "" {
		cached, err := a.deps.cachedEngine(cactus.FetchOptions{
			Generation: generation,
			CacheDir:   cacheDir,
		})
		if err != nil {
			return "", "", err
		}
		return cached, "cache", nil
	}
	absolute, err := filepath.Abs(path)
	if err != nil {
		return "", "", err
	}
	info, err := os.Stat(absolute)
	if err != nil {
		return "", "", err
	}
	if !info.Mode().IsRegular() {
		return "", "", fmt.Errorf("%s is not a regular file", absolute)
	}
	return absolute, source, nil
}

func (a *application) runVersion(args []string) error {
	flags := a.flagSet("Print version information.", "version")
	generation := flags.Int("generation", cactus.DefaultGeneration, "model generation (2 or 3)")
	if err := parseFlags(flags, args); err != nil {
		return err
	}
	if flags.NArg() != 0 {
		return usageError{errors.New("version does not accept positional arguments")}
	}
	engineVersion, err := cactus.EngineVersionFor(*generation)
	if err != nil {
		return usageError{err}
	}
	platform, err := a.deps.currentPlatform()
	if err != nil {
		platform = cactus.Platform(runtime.GOOS + "-" + runtime.GOARCH + " (unsupported)")
	}
	fmt.Fprintf(a.stdout, "cactusz %s\n", effectiveVersion())
	fmt.Fprintf(a.stdout, "engine %s\n", engineVersion)
	fmt.Fprintf(a.stdout, "platform %s\n", platform)
	return nil
}

func effectiveVersion() string {
	if version != "dev" {
		return version
	}
	if info, ok := debug.ReadBuildInfo(); ok && info.Main.Version != "" && info.Main.Version != "(devel)" {
		return info.Main.Version
	}
	return version
}

// readSystem returns the session facts given as text or as a file.
func readSystem(text, path string) (string, error) {
	if text != "" && path != "" {
		return "", usageError{errors.New("--system and --system-file are mutually exclusive")}
	}
	if path == "" {
		return text, nil
	}
	data, err := readFileLimited(path, maxInputSize)
	if err != nil {
		return "", fmt.Errorf("read system file: %w", err)
	}
	return strings.TrimRight(string(data), "\r\n"), nil
}

// readToolSchemas reads a JSON array of tool schemas; an empty path gives nil.
func readToolSchemas(path string) ([]cactus.ToolSchema, error) {
	if path == "" {
		return nil, nil
	}
	data, err := readFileLimited(path, maxInputSize)
	if err != nil {
		return nil, fmt.Errorf("read tools: %w", err)
	}
	var schemas []cactus.ToolSchema
	if err := json.Unmarshal(data, &schemas); err != nil {
		return nil, fmt.Errorf("decode tools: %w", err)
	}
	return schemas, nil
}

func writeJSON(output io.Writer, value any, pretty bool) error {
	encoder := json.NewEncoder(output)
	encoder.SetEscapeHTML(false)
	if pretty {
		encoder.SetIndent("", "  ")
	}
	if err := encoder.Encode(value); err != nil {
		return fmt.Errorf("write JSON: %w", err)
	}
	return nil
}

func readFileLimited(path string, limit int64) ([]byte, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	return readLimited(file, limit)
}

func readLimited(input io.Reader, limit int64) ([]byte, error) {
	data, err := io.ReadAll(io.LimitReader(input, limit+1))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) > limit {
		return nil, fmt.Errorf("input exceeds %d bytes", limit)
	}
	return data, nil
}
