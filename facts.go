package cactus

import (
	"encoding/json"
	"regexp"
	"strings"
	"time"
	"unicode"
)

// DateFact returns the date system fact for t, such as
// "date: 2026-07-21 Tue 14:30". The engine resolves relative dates, such as
// "tomorrow" or "March 4th", only against this fact; without it they stay as
// written. Config.AutoDate adds it when each conversation starts.
func DateFact(t time.Time) string {
	return "date: " + t.Format("2006-01-02 Mon 15:04")
}

// datePresent matches a date the caller already supplied, as upstream reads
// it: a date: key not after an ASCII letter, or an ISO date.
var datePresent = regexp.MustCompile(`(?:^|[^A-Za-z])date:|\p{Nd}{4}-\p{Nd}{2}-\p{Nd}{2}`)

// withDateFact returns system with the date fact for now in front, as
// Config.AutoDate describes.
func withDateFact(system string, now time.Time) string {
	stamp := now.Format("2006-01-02 Mon 15:04")
	trimmed := strings.TrimLeftFunc(system, unicode.IsSpace)
	if strings.HasPrefix(trimmed, "{") {
		var facts map[string]json.RawMessage
		if err := json.Unmarshal([]byte(system), &facts); err != nil {
			return system
		}
		for key := range facts {
			if strings.EqualFold(key, "date") {
				return system
			}
		}
		if datePresent.MatchString(system) {
			return system
		}
		quoted, _ := json.Marshal(stamp)
		inner := strings.TrimSpace(trimmed)[1:]
		if strings.HasPrefix(strings.TrimLeftFunc(inner, unicode.IsSpace), "}") {
			return `{"date":` + string(quoted) + inner
		}
		return `{"date":` + string(quoted) + "," + inner
	}
	if datePresent.MatchString(system) {
		return system
	}
	if strings.TrimSpace(system) == "" {
		return "date: " + stamp
	}
	return "date: " + stamp + "; " + system
}
