package cactus

import (
	"encoding/json"
	"errors"
	"reflect"
	"strings"
	"testing"
)

func TestValidateResponse(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name       string
		calls      string
		validation *Validation
		want       string
	}{
		{name: "absent"},
		{name: "empty", validation: &Validation{}},
		{name: "negation false", validation: &Validation{Negation: false}},
		{name: "negation first", validation: &Validation{Negation: true, Ungrounded: []string{"invoice.total"}}, want: "negation"},
		{name: "ungrounded supplied order", validation: &Validation{Ungrounded: []string{"invoice.total", "unknown.path"}}, want: "invoice.total, unknown.path"},
		// Every engine flag rejects, even a number the query writes, such as 25.5
		// for "$25.50".
		{name: "written amount flagged", calls: `[{"name":"pay","arguments":{"amount":25.5}}]`, validation: &Validation{Ungrounded: []string{"pay.amount"}}, want: "pay.amount"},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			response := Response{Validation: test.validation, FunctionCalls: []FunctionCall{{Name: "invoice", Arguments: []byte(`{"total":1200}`)}}}
			if test.calls != "" {
				if err := json.Unmarshal([]byte(test.calls), &response.FunctionCalls); err != nil {
					t.Fatal(err)
				}
			}
			beforeArguments := append(json.RawMessage(nil), response.FunctionCalls[0].Arguments...)
			var beforeUngrounded []string
			if test.validation != nil {
				beforeUngrounded = append([]string(nil), test.validation.Ungrounded...)
			}
			err := ValidateResponse(response)
			if (test.want == "") != (err == nil) || err != nil && !strings.Contains(err.Error(), test.want) {
				t.Fatalf("ValidateResponse() error = %v, want %q", err, test.want)
			}
			if err != nil && !errors.Is(err, ErrValidation) {
				t.Fatalf("ValidateResponse() error = %v, want ErrValidation", err)
			}
			if !reflect.DeepEqual(response.FunctionCalls[0].Arguments, beforeArguments) || test.validation != nil && !reflect.DeepEqual(test.validation.Ungrounded, beforeUngrounded) {
				t.Fatalf("ValidateResponse() mutated response: %#v", response)
			}
		})
	}
}

func TestValidationRules(t *testing.T) {
	var response Response
	data := `{"type":"call","validation":{"ungrounded":[],"negation":false,"rules":["drop_negated_call"]}}`
	if err := json.Unmarshal([]byte(data), &response); err != nil {
		t.Fatal(err)
	}
	if response.Validation == nil || !reflect.DeepEqual(response.Validation.Rules, []string{"drop_negated_call"}) {
		t.Fatalf("validation = %+v", response.Validation)
	}
}
