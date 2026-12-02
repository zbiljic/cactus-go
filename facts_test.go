package cactus

import (
	"encoding/json"
	"fmt"
	"io"
	"strings"
	"testing"
	"time"
)

func TestDateFact(t *testing.T) {
	t.Parallel()

	at := time.Date(2026, time.July, 21, 14, 30, 59, 0, time.UTC)
	if got, want := DateFact(at), "date: 2026-07-21 Tue 14:30"; got != want {
		t.Fatalf("DateFact() = %q, want %q", got, want)
	}
}

func TestWithDateFact(t *testing.T) {
	t.Parallel()

	now := time.Date(2026, time.July, 21, 14, 30, 0, 0, time.Local)
	const stamp = "2026-07-21 Tue 14:30"
	tests := []struct {
		name, system, want string
		members            []string // JSON members in order, when want is an object
	}{
		{name: "empty", system: "", want: "date: " + stamp},
		{name: "whitespace", system: " \t\n", want: "date: " + stamp},
		{name: "plain facts", system: "locale: en-US", want: "date: " + stamp + "; locale: en-US"},
		{name: "date key", system: "date: 2030-01-01 Tue 09:00; x: y", want: "date: 2030-01-01 Tue 09:00; x: y"},
		{name: "iso date", system: "now 2030-01-01T09:00", want: "now 2030-01-01T09:00"},
		{name: "longer key ending in date", system: "update: weekly", want: "date: " + stamp + "; update: weekly"},
		{name: "non-ascii digits", system: "now ٢٠٣٠-٠١-٠١", want: "now ٢٠٣٠-٠١-٠١"},
		{
			name:    "object",
			system:  `{"locale":"en-US","device":"phone"}`,
			want:    `{"date":"` + stamp + `","locale":"en-US","device":"phone"}`,
			members: []string{"date", stamp, "locale", "en-US", "device", "phone"},
		},
		{name: "empty object", system: `{}`, want: `{"date":"` + stamp + `"}`, members: []string{"date", stamp}},
		{
			name:    "padded object",
			system:  ` {"a":1}`,
			want:    `{"date":"` + stamp + `","a":1}`,
			members: []string{"date", stamp, "a", "1"},
		},
		{name: "object with Date key", system: `{"Date":"x"}`, want: `{"Date":"x"}`},
		{name: "object with iso date", system: `{"a":"2030-01-01"}`, want: `{"a":"2030-01-01"}`},
		{name: "not json", system: `{not json`, want: `{not json`},
		{name: "truncated object", system: `{"a":`, want: `{"a":`},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()

			got := withDateFact(test.system, now)
			if got != test.want {
				t.Fatalf("withDateFact(%q) = %q, want %q", test.system, got, test.want)
			}
			if test.members != nil {
				if members := jsonMembers(t, got); strings.Join(members, "|") != strings.Join(test.members, "|") {
					t.Fatalf("members = %q, want %q", members, test.members)
				}
			}
		})
	}
}

// jsonMembers returns the keys and values of a flat JSON object in order.
func jsonMembers(t *testing.T, text string) []string {
	t.Helper()

	decoder := json.NewDecoder(strings.NewReader(text))
	decoder.UseNumber()
	var members []string
	for {
		token, err := decoder.Token()
		if err == io.EOF {
			return members
		}
		if err != nil {
			t.Fatalf("decode %q: %v", text, err)
		}
		if _, delim := token.(json.Delim); !delim {
			members = append(members, fmt.Sprint(token))
		}
	}
}
