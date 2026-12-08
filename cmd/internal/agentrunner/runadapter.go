package agentrunner

import (
	"context"
	"encoding/json/v2"
	"fmt"
	"io"
	"strings"
	"sync"
	"uuid"

	"github.com/unreallabsai/unreal-agent/cmd/internal/usagereport"
	"github.com/unreallabsai/unreal-agent/harness/inbox"
	"github.com/unreallabsai/unreal-agent/harness/llm"
)

// transcriptPromptFormat tells the model where its searchable history lives.
// The path is fixed per run configuration, so the system prompt stays stable.
const transcriptPromptFormat = `

## Session transcript
A plain-text transcript of this session, with every message, tool call, and full tool output, is appended to %s.
Earlier turns may be compacted out of your context. When you need an exact detail from earlier (a command, an error, a file listing), search that file with grep or sed instead of repeating the work or guessing.`

// hardStopBudgetFactor is how far past the budget a run may go while the model
// wraps up before it is stopped outright.
const hardStopBudgetFactor = 1.25

// budget enforces a per-run spend cap, inspired by JAZ's BudgetPool hook: at
// the cap the model is told to wrap up; past hardStopBudgetFactor the run stops.
type budget struct {
	limitUSD float64
	prices   usagereport.Prices
	submit   func(inbox.Input)
	spentUSD float64
	warned   bool
	stopped  bool
}

func (current *budget) observe(usage llm.TokenUsage) {
	current.spentUSD += current.prices.Cost(usage)
	if !current.warned && current.spentUSD >= current.limitUSD {
		current.warned = true
		text, _ := json.Marshal(fmt.Sprintf(
			"Budget notice: this run has spent $%.2f of its $%.2f budget. Stop starting new work. "+
				"Finish or safely pause what is in progress, then end your turn with a short summary of what is done and what remains.",
			current.spentUSD, current.limitUSD))
		current.submit(inbox.Input{ID: inbox.ID(uuid.New().String()), Kind: inbox.InputExternal, Payload: text})
	}
	if !current.stopped && current.spentUSD >= current.limitUSD*hardStopBudgetFactor {
		current.stopped = true
		payload, _ := json.Marshal(inbox.ControlMessage{
			Mode:   inbox.StopHard,
			Reason: fmt.Sprintf("budget exceeded: spent $%.2f of $%.2f", current.spentUSD, current.limitUSD),
		})
		current.submit(inbox.Input{ID: inbox.ID(uuid.New().String()), Kind: inbox.InputControl, Payload: payload})
	}
}

// runAdapter wraps the provider adapter with an optional transcript writer and
// spend cap. Both only observe requests and responses; neither alters them.
type runAdapter struct {
	next       llm.Adapter
	mu         sync.Mutex
	transcript io.Writer
	budget     *budget
}

func (adapter *runAdapter) Respond(ctx context.Context, request llm.Request, options llm.RequestOptions) (llm.Response, error) {
	response, err := adapter.next.Respond(ctx, request, options)
	if err != nil {
		return response, err
	}
	adapter.mu.Lock()
	defer adapter.mu.Unlock()
	if adapter.transcript != nil {
		var text strings.Builder
		for _, item := range newInputItems(request.Input) {
			writeTranscriptItem(&text, item)
		}
		for _, item := range response.Output {
			writeTranscriptItem(&text, item)
		}
		if _, err := io.WriteString(adapter.transcript, text.String()); err != nil {
			return llm.Response{}, fmt.Errorf("write transcript: %w", err)
		}
	}
	if adapter.budget != nil {
		adapter.budget.observe(response.Usage.TokenUsage)
	}
	return response, nil
}

// newInputItems returns the items after the last model-produced item. Earlier
// items were either written as a previous response's output or, on the first
// request of a resumed session, by a previous run.
func newInputItems(input []llm.Item) []llm.Item {
	start := 0
	for index, item := range input {
		if isModelOutput(item) {
			start = index + 1
		}
	}
	return input[start:]
}

func isModelOutput(item llm.Item) bool {
	switch item.Type {
	case llm.ItemToolCall, llm.ItemProvider:
		return true
	case llm.ItemMessage:
		return item.Data.(llm.Message).Role == llm.RoleAssistant
	default:
		return false
	}
}

func writeTranscriptItem(text *strings.Builder, item llm.Item) {
	switch item.Type {
	case llm.ItemMessage:
		message := item.Data.(llm.Message)
		if message.Role == llm.RoleSystem {
			return
		}
		fmt.Fprintf(text, "\n## %s\n%s\n", message.Role, message.Text)
	case llm.ItemToolCall:
		call := item.Data.(llm.ToolCall)
		fmt.Fprintf(text, "\n## tool call %s (%s)\n%s\n", call.Name, call.CallID, call.Arguments)
	case llm.ItemToolResult:
		result := item.Data.(llm.ToolResult)
		if result.Running {
			return
		}
		fmt.Fprintf(text, "\n## tool result (%s)\n", result.CallID)
		for _, output := range result.Output {
			if output.Kind == llm.ToolResultText {
				text.WriteString(output.Value)
				text.WriteString("\n")
			} else {
				fmt.Fprintf(text, "[%s output]\n", output.Kind)
			}
		}
	case llm.ItemProvider:
		if item.Data.(llm.ProviderItem).Type == "compaction" {
			text.WriteString("\n## context compacted by the provider\n")
		}
	}
}
