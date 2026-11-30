package main

import (
	"context"
	"encoding/json"
	"fmt"
	"log"

	"github.com/zbiljic/cactus-go"
)

type contactArguments struct {
	Name string `json:"name" jsonschema:"description=Full or partial contact name."`
}

func main() {
	ctx := context.Background()
	agent, err := cactus.New(ctx, cactus.Config{
		Tools: []cactus.Tool{{Schema: cactus.SchemaFor[contactArguments](
			"search_contacts",
			"Find a person in the user's contacts.",
		)}},
	})
	if err != nil {
		log.Fatal(err)
	}
	query := "Find Ada Lovelace in my contacts."
	response, err := agent.Complete(ctx, query, cactus.DefaultMaxNewTokens)
	if err != nil {
		log.Fatal(err)
	}
	if err := cactus.ValidateResponse(response, query); err != nil {
		log.Fatal(err)
	}
	if response.Type != cactus.ResponseCall || len(response.FunctionCalls) == 0 {
		log.Fatalf("expected a tool call, got %s", response.Type)
	}

	// The engine waits for one result per call, in call order.
	results := make([]any, 0, len(response.FunctionCalls))
	for _, call := range response.FunctionCalls {
		var arguments contactArguments
		if err := json.Unmarshal(call.Arguments, &arguments); err != nil {
			log.Fatal(err)
		}
		fmt.Printf("call: %s(%q)\n", call.Name, arguments.Name)
		results = append(results, map[string]any{
			"contact_id": "contact-123",
			"name":       arguments.Name,
		})
	}
	toolResults, err := json.Marshal(results)
	if err != nil {
		log.Fatal(err)
	}
	response, err = agent.Complete(ctx, string(toolResults), cactus.DefaultMaxNewTokens)
	if err != nil {
		log.Fatal(err)
	}
	if err := cactus.ValidateResponse(response, query); err != nil {
		log.Fatal(err)
	}
	fmt.Printf("final response: %s\n", response.Type)
}
