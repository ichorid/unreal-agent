package contextbuilder

import (
	"encoding/json/jsontext"
	"reflect"
	"strings"
	"testing"

	"github.com/unreallabsai/unreal-agent/harness/inbox"
	"github.com/unreallabsai/unreal-agent/harness/llm"
)

func compactionItem(id string) llm.Item {
	return llm.Item{ProviderID: id, Type: llm.ItemProvider, Data: llm.ProviderItem{
		Type: ProviderCompactionType,
		Raw:  jsontext.Value(`{"id":"` + id + `","type":"compaction","encrypted_content":"opaque"}`),
	}}
}

func userMessage(text string) llm.Item {
	return llm.Item{Type: llm.ItemMessage, Data: llm.Message{Role: llm.RoleUser, Text: text}}
}

func assistantMessage(text string) llm.Item {
	return llm.Item{Type: llm.ItemMessage, Data: llm.Message{Role: llm.RoleAssistant, Text: text}}
}

func serverSettings(mode llm.CompactionMode) inbox.ControlMessage {
	return inbox.ControlMessage{Mode: inbox.UpdateSettings, Parameters: inbox.Settings{Compaction: mode}}
}

func TestServerCompactionNeverSchedulesSummaryTurns(t *testing.T) {
	current := NewBuilder()
	current.SetModel(llm.Model{ID: "gpt-6.2-sol", CompactionThreshold: 1_000})
	current.AddControlMessage(serverSettings(llm.CompactionServer))
	current.AddModelResponse(llm.Response{Usage: llm.Usage{TokenUsage: llm.TokenUsage{InputTokens: 500_000}}})
	if current.NeedsCompaction() {
		t.Fatal("server compaction scheduled a summary turn")
	}
	current.AddControlMessage(serverSettings(llm.CompactionSummary))
	if !current.NeedsCompaction() {
		t.Fatal("switching back to summary compaction did not restore scheduling")
	}
}

func TestServerCompactionResendsFromLatestCompactionItem(t *testing.T) {
	current := NewBuilder()
	current.SetModel(llm.Model{ID: "gpt-6.2-sol", Compaction: llm.CompactionServer, CompactionThreshold: 200_000})
	current.SetSystemPrompt("system")

	current.AddExternalInput(inbox.Input{ID: "1", Kind: inbox.InputExternal, Payload: jsontext.Value(`"first"`)})
	current.Commit()
	current.AddModelResponse(llm.Response{Output: []llm.Item{compactionItem("cmp_1"), assistantMessage("one")}})
	current.AddExternalInput(inbox.Input{ID: "2", Kind: inbox.InputExternal, Payload: jsontext.Value(`"second"`)})
	current.Commit()
	current.AddModelResponse(llm.Response{Output: []llm.Item{compactionItem("cmp_2"), assistantMessage("two")}})
	current.AddExternalInput(inbox.Input{ID: "3", Kind: inbox.InputExternal, Payload: jsontext.Value(`"staged"`)})

	built, err := current.Build()
	if err != nil {
		t.Fatal(err)
	}
	input := built.Request.Input
	if len(input) != 4 {
		t.Fatalf("input = %#v", input)
	}
	if message := input[0].Data.(llm.Message); message.Role != llm.RoleSystem {
		t.Fatalf("first item = %#v, want system message", input[0])
	}
	if !reflect.DeepEqual(input[1:], []llm.Item{compactionItem("cmp_2"), assistantMessage("two"), userMessage("staged")}) {
		t.Fatalf("input after system = %#v", input[1:])
	}

	// Compacted history is gone from state, so switching modes never resends it.
	current.AddControlMessage(serverSettings(llm.CompactionSummary))
	switched, err := current.Build()
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(switched.Request.Input, input) {
		t.Fatalf("summary mode input = %#v", switched.Request.Input)
	}
}

func TestSummaryCompactionAfterServerCompactionUsesOnlyRetainedHistory(t *testing.T) {
	current := NewBuilder()
	current.SetModel(llm.Model{ID: "gpt-6.2-sol", Compaction: llm.CompactionServer, CompactionThreshold: 50_000})
	for turn := range 4 {
		current.AddExternalInput(inbox.Input{ID: inbox.ID(rune('a' + turn)), Kind: inbox.InputExternal, Payload: jsontext.Value(`"` + strings.Repeat("x", 10) + `"`)})
		current.Commit()
		current.AddModelResponse(llm.Response{Output: []llm.Item{assistantMessage("pre")}, Usage: llm.Usage{TokenUsage: llm.TokenUsage{InputTokens: 400_000}}})
	}
	current.AddModelResponse(llm.Response{Output: []llm.Item{compactionItem("cmp"), assistantMessage("post")}, Usage: llm.Usage{TokenUsage: llm.TokenUsage{InputTokens: 30_000}}})
	current.AddControlMessage(serverSettings(llm.CompactionSummary))
	if current.NeedsCompaction() {
		t.Fatal("pre-compaction checkpoints still drive summary scheduling")
	}
	current.AddExternalInput(inbox.Input{ID: "next", Kind: inbox.InputExternal, Payload: jsontext.Value(`"next"`)})
	current.Commit()
	current.AddModelResponse(llm.Response{Output: []llm.Item{assistantMessage("big")}, Usage: llm.Usage{TokenUsage: llm.TokenUsage{InputTokens: 60_000}}})
	if !current.NeedsCompaction() {
		t.Fatal("summary compaction not scheduled above threshold")
	}
	summary, err := current.BuildCompaction()
	if err != nil {
		t.Fatal(err)
	}
	for _, item := range summary.Request.Input {
		if message, ok := item.Data.(llm.Message); ok && message.Text == "pre" {
			t.Fatalf("summary request resends compacted history: %#v", summary.Request.Input)
		}
	}
}

func TestServerCompactionWithoutCompactionItemSendsFullHistory(t *testing.T) {
	current := NewBuilder()
	current.SetModel(llm.Model{ID: "gpt-6.2-sol", Compaction: llm.CompactionServer, CompactionThreshold: 200_000})
	current.AddExternalInput(inbox.Input{ID: "1", Kind: inbox.InputExternal, Payload: jsontext.Value(`"first"`)})
	current.Commit()
	current.AddModelResponse(llm.Response{Output: []llm.Item{assistantMessage("one")}})
	built, err := current.Build()
	if err != nil {
		t.Fatal(err)
	}
	if len(built.Request.Input) != 3 || len(built.Report.Changes) != 0 {
		t.Fatalf("input = %#v, report = %#v", built.Request.Input, built.Report)
	}
}

func TestServerCompactionDetachesResultsOfCompactedToolCalls(t *testing.T) {
	current := NewBuilder()
	current.SetModel(llm.Model{ID: "gpt-6.2-sol", Compaction: llm.CompactionServer, CompactionThreshold: 200_000})
	call := func(id string) llm.Item {
		return llm.Item{ProviderID: "fc_" + id, Type: llm.ItemToolCall, Data: llm.ToolCall{CallID: id, Name: "Bash", Arguments: `{}`}}
	}
	current.AddModelResponse(llm.Response{Output: []llm.Item{call("early")}})
	current.AddToolResult("early", nil, true)
	current.Commit()
	current.AddModelResponse(llm.Response{Output: []llm.Item{compactionItem("cmp_1"), call("late")}})
	current.AddToolResult("early", []llm.ToolResultOutput{{Kind: llm.ToolResultText, Value: "built"}, {Kind: llm.ToolResultImage, Value: "data:"}}, false)
	current.AddToolResult("late", []llm.ToolResultOutput{{Kind: llm.ToolResultText, Value: "ok"}}, false)

	first, err := current.Build()
	if err != nil {
		t.Fatal(err)
	}
	input := first.Request.Input
	if len(input) != 5 {
		t.Fatalf("input = %#v", input)
	}
	orphan, ok := input[3].Data.(llm.Message)
	want := "Result of tool call early (Bash), which started before context compaction:\nbuilt\n[image output omitted]"
	if input[3].Type != llm.ItemMessage || !ok || orphan.Role != llm.RoleUser || orphan.Text != want {
		t.Fatalf("orphan result = %#v", input[3])
	}
	if result, ok := input[4].Data.(llm.ToolResult); !ok || result.CallID != "late" {
		t.Fatalf("matched result = %#v", input[4])
	}

	// The rewrite is deterministic, so the committed prefix stays byte-stable.
	current.Commit()
	second, err := current.Build()
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(second.Request.Input, input) {
		t.Fatalf("prefix changed between requests:\n%#v\n%#v", second.Request.Input, input)
	}
}
