package agentrunner

import (
	"context"
	"encoding/json/v2"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/unreallabsai/unreal-agent/cmd/internal/providers"
	"github.com/unreallabsai/unreal-agent/cmd/internal/usagereport"
	"github.com/unreallabsai/unreal-agent/harness/inbox"
	"github.com/unreallabsai/unreal-agent/harness/llm"
)

type adapterFunc func(llm.Request) (llm.Response, error)

func (respond adapterFunc) Respond(_ context.Context, request llm.Request, _ llm.RequestOptions) (llm.Response, error) {
	return respond(request)
}

func textItem(role llm.Role, text string) llm.Item {
	return llm.Item{Type: llm.ItemMessage, Data: llm.Message{Role: role, Text: text}}
}

func TestTranscriptWritesEachItemOnce(t *testing.T) {
	var transcript strings.Builder
	call := llm.Item{ProviderID: "fc_1", Type: llm.ItemToolCall, Data: llm.ToolCall{CallID: "call_1", Name: "Bash", Arguments: `{"command":"ls"}`}}
	responses := [][]llm.Item{{call}, {textItem(llm.RoleAssistant, "done")}}
	adapter := &runAdapter{transcript: &transcript, next: adapterFunc(func(llm.Request) (llm.Response, error) {
		output := responses[0]
		responses = responses[1:]
		return llm.Response{Output: output}, nil
	})}
	system := textItem(llm.RoleSystem, "system")
	user := textItem(llm.RoleUser, "list files")
	if _, err := adapter.Respond(t.Context(), llm.Request{Input: []llm.Item{system, user}}, llm.RequestOptions{}); err != nil {
		t.Fatal(err)
	}
	running := llm.Item{Type: llm.ItemToolResult, Data: llm.ToolResult{CallID: "call_1", Running: true}}
	final := llm.Item{Type: llm.ItemToolResult, Data: llm.ToolResult{CallID: "call_1", Output: []llm.ToolResultOutput{{Kind: llm.ToolResultText, Value: "a.go\nb.go"}}}}
	if _, err := adapter.Respond(t.Context(), llm.Request{Input: []llm.Item{system, user, call, running, final}}, llm.RequestOptions{}); err != nil {
		t.Fatal(err)
	}
	want := "\n## user\nlist files\n" +
		"\n## tool call Bash (call_1)\n{\"command\":\"ls\"}\n" +
		"\n## tool result (call_1)\na.go\nb.go\n" +
		"\n## assistant\ndone\n"
	if transcript.String() != want {
		t.Fatalf("transcript =\n%s\nwant\n%s", transcript.String(), want)
	}
}

func TestTranscriptSkipsHistoryOnResume(t *testing.T) {
	input := []llm.Item{
		textItem(llm.RoleSystem, "system"), textItem(llm.RoleUser, "old"), textItem(llm.RoleAssistant, "old answer"),
		textItem(llm.RoleUser, "new"),
	}
	if got := newInputItems(input); len(got) != 1 || got[0].Data.(llm.Message).Text != "new" {
		t.Fatalf("new items = %#v", got)
	}
}

func TestBudgetWarnsThenStops(t *testing.T) {
	var submitted []inbox.Input
	current := &budget{limitUSD: 1, prices: usagereport.Prices{Output: 1_000_000}, submit: func(input inbox.Input) {
		submitted = append(submitted, input)
	}}
	current.observe(llm.TokenUsage{OutputTokens: 0}) // $0
	current.observe(llm.TokenUsage{OutputTokens: 1}) // $1: warn
	current.observe(llm.TokenUsage{OutputTokens: 0}) // no repeat
	if len(submitted) != 1 || submitted[0].Kind != inbox.InputExternal {
		t.Fatalf("after cap: %#v", submitted)
	}
	var text string
	if err := json.Unmarshal(submitted[0].Payload, &text); err != nil || !strings.Contains(text, "Budget notice") {
		t.Fatalf("warning = %q, %v", text, err)
	}
	current.observe(llm.TokenUsage{OutputTokens: 1}) // $2 >= $1.25: stop
	current.observe(llm.TokenUsage{OutputTokens: 1})
	if len(submitted) != 2 {
		t.Fatalf("after hard cap: %#v", submitted)
	}
	control, err := submitted[1].DecodeControlMessage()
	if err != nil || control.Mode != inbox.StopHard {
		t.Fatalf("stop = %#v, %v", control, err)
	}
}

func TestRunWritesTranscriptAndPointsModelAtIt(t *testing.T) {
	transcriptPath := filepath.Join(t.TempDir(), "transcript.md")
	var systemPrompt string
	client := &fakeClient{respond: func(_ context.Context, request llm.Request) (llm.Response, error) {
		systemPrompt = request.Input[0].Data.(llm.Message).Text
		return llm.Response{Stop: llm.StopComplete, Output: []llm.Item{textItem(llm.RoleAssistant, "hi there")}}, nil
	}}
	err := Run(t.Context(), []string{"-workspace", t.TempDir(), "-session-directory", t.TempDir(), "-transcript", transcriptPath, "-p", "hello"},
		func(name string) string {
			if name == providers.APIKeyEnvironment {
				return "secret"
			}
			return ""
		}, func() []string { return nil }, strings.NewReader(""), io.Discard, io.Discard, testConfig(client))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(systemPrompt, "appended to "+transcriptPath) {
		t.Fatalf("system prompt does not name the transcript:\n%s", systemPrompt)
	}
	written, err := os.ReadFile(transcriptPath)
	if err != nil {
		t.Fatal(err)
	}
	if want := "\n## user\nhello\n\n## assistant\nhi there\n"; string(written) != want {
		t.Fatalf("transcript = %q, want %q", written, want)
	}
}

func TestRunRejectsBudgetWithoutPrices(t *testing.T) {
	err := Run(t.Context(), []string{"-max-cost-usd", "5", "-p", "hello"}, func(string) string { return "" },
		func() []string { return nil }, strings.NewReader(""), io.Discard, io.Discard, testConfig(&fakeClient{}))
	if err == nil || !strings.Contains(err.Error(), "requires a known -prices preset") {
		t.Fatalf("error = %v", err)
	}
}

func TestRunBudgetStopsRunawayLoop(t *testing.T) {
	requests := 0
	sawNotice := false
	client := &fakeClient{respond: func(_ context.Context, request llm.Request) (llm.Response, error) {
		requests++
		for _, item := range request.Input {
			if message, ok := item.Data.(llm.Message); ok && strings.Contains(message.Text, "Budget notice") {
				sawNotice = true
			}
		}
		// Never finishes on its own: always asks for another tool call.
		call := llm.ToolCall{CallID: "call-" + strings.Repeat("x", requests), Name: "Bash", Arguments: `{"command":"true"}`}
		return llm.Response{Stop: llm.StopComplete, Output: []llm.Item{{Type: llm.ItemToolCall, Data: call}},
			Usage: llm.Usage{TokenUsage: llm.TokenUsage{OutputTokens: 25_000}}}, nil // $0.25 per response
	}}
	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancel()
	err := Run(ctx, []string{"-workspace", t.TempDir(), "-session-directory", t.TempDir(), "-max-cost-usd", "3", "-prices", "gpt-6.2-sol", "-p", "loop"},
		func(name string) string {
			if name == providers.APIKeyEnvironment {
				return "secret"
			}
			return ""
		}, func() []string { return nil }, strings.NewReader(""), io.Discard, io.Discard, testConfig(client))
	if ctx.Err() != nil {
		t.Fatal("budget did not stop the run")
	}
	if !sawNotice {
		t.Fatal("model never saw the budget notice")
	}
	if err != nil || requests > 16 { // warn at $3 (12), hard stop at $3.75 (15)
		t.Fatalf("run made %d requests for a $3 budget, error = %v", requests, err)
	}
}
