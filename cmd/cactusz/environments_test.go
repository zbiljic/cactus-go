package main

import (
	"path/filepath"
	"slices"
	"testing"

	"github.com/zbiljic/cactus-go"
)

// TestEnvironmentBaselinesAreWellFormed checks every platform's baseline
// without the engine, since the native test reads only the current one.
func TestEnvironmentBaselinesAreWellFormed(t *testing.T) {
	t.Parallel()

	platforms := readEnvironmentBaselines(t)
	if len(platforms) == 0 {
		t.Fatal("baseline.json lists no platforms")
	}
	counts := make(map[string]int)
	for _, directory := range environmentSuites(t) {
		cases, err := readEvaluationCases(filepath.Join(directory, "cases.jsonl"))
		if err != nil {
			t.Fatal(err)
		}
		counts[filepath.Base(directory)] = len(cases)
	}
	for platform, baselines := range platforms {
		if !slices.Contains(cactus.SupportedPlatforms(), platform) {
			t.Errorf("%s is not a supported platform", platform)
		}
		if len(baselines) != len(counts) {
			t.Errorf("%s lists %d suites, want %d", platform, len(baselines), len(counts))
		}
		for suite, indexes := range baselines {
			count, ok := counts[suite]
			if !ok {
				t.Errorf("%s lists unknown suite %q", platform, suite)
				continue
			}
			seen := make(map[int]bool)
			for _, index := range indexes {
				if index < 1 || index > count || seen[index] {
					t.Errorf("%s %s: index %d is out of range or repeated", platform, suite, index)
				}
				seen[index] = true
			}
		}
	}
}
