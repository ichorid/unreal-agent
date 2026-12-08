package contextbuilder

import (
	_ "embed"
	"encoding/json/v2"
	"fmt"
	"slices"
	"strings"

	"github.com/unreallabsai/unreal-agent/harness/inbox"
	"github.com/unreallabsai/unreal-agent/harness/llm"
	"github.com/unreallabsai/unreal-agent/harness/tool"
)

// ToolCallRunningPayload is the result a running call shows until it completes.
const ToolCallRunningPayload = "Tool call is still running. Its result arrives in a later turn: continue with independent work, or end your turn to wait for it."

//go:embed prompts/preamble.md
var preambleFile string

var preamble = strings.TrimSpace(preambleFile)

type builder struct {
	request         llm.Request
	preamble        string
	systemPrompt    string
	committedPrefix []llm.Item
	stagedSuffix    []llm.Item
	prefixTokens    []prefixToken
	// compactedCalls names tool calls dropped by a provider compaction, so a
	// late result can still say which call it belongs to.
	compactedCalls map[string]string
}

type prefixToken struct {
	committedPrefixIndex int // Exclusive end of the response in committedPrefix.
	Tokens               int64
}

var _ Builder = (*builder)(nil)

func NewBuilder(skills ...tool.Skill) Builder {
	currentPreamble := preamble
	if skillPrompt := formatSkillsForPrompt(skills); skillPrompt != "" {
		currentPreamble += "\n\n" + skillPrompt
	}
	return newBuilder(currentPreamble)
}

func newBuilder(currentPreamble string) *builder {
	current := &builder{preamble: currentPreamble, committedPrefix: make([]llm.Item, 1)}
	current.SetSystemPrompt("")
	return current
}

func (current *builder) AddExternalInput(input inbox.Input) error {
	if input.Kind != inbox.InputExternal {
		return fmt.Errorf(
			"external input %q has input kind %q",
			input.ID,
			input.Kind,
		)
	}

	var text string
	if err := json.Unmarshal(input.Payload, &text); err != nil {
		return fmt.Errorf("decode external input %q: %w", input.ID, err)
	}
	current.stageItems(llm.Item{
		Type: llm.ItemMessage,
		Data: llm.Message{Role: llm.RoleUser, Text: text},
	})
	return nil
}

func (current *builder) SetModel(model llm.Model) {
	current.request.Model = model
}

func (current *builder) AddControlMessage(request inbox.ControlMessage) {
	switch request.Mode {
	case inbox.UpdateSettings:
		settings := request.Parameters.(inbox.Settings)
		if settings.Model != "" && current.request.Model.ID != settings.Model {
			current.request.Model.ID = settings.Model
			current.prefixTokens = nil
		}
		if settings.CompactionThreshold != nil {
			current.request.Model.CompactionThreshold = *settings.CompactionThreshold
		}
		if settings.Compaction != "" {
			current.request.Model.Compaction = settings.Compaction
		}
		if settings.MaxOutputTokens != nil {
			current.request.Model.MaxOutputTokens = settings.MaxOutputTokens
		}
		if settings.ReasoningEffort != "" {
			current.request.Model.ReasoningEffort = settings.ReasoningEffort
		}
	case inbox.Heartbeat:
		current.stagedSuffix = append(current.stagedSuffix, llm.Item{
			Type: llm.ItemMessage,
			Data: llm.Message{Role: llm.RoleUser, Text: request.Reason},
		})
	}
}

func (current *builder) SetSystemPrompt(prompt string) {
	current.systemPrompt = prompt
	current.committedPrefix[0] = llm.Item{Type: llm.ItemMessage, Data: llm.Message{
		Role: llm.RoleSystem,
		Text: strings.TrimSpace(current.preamble + "\n\n" + current.systemPrompt),
	}}
}

func (current *builder) AddModelResponse(response llm.Response) {
	start := len(current.committedPrefix)
	current.committedPrefix = append(current.committedPrefix, response.Output...)
	if index := latestServerCompaction(current.committedPrefix); index >= start && index > 1 {
		// The provider compaction item carries everything before it. Drop that
		// history from state, not just from requests, so later mode or model
		// switches and summary compaction never resend it. Earlier token
		// checkpoints index into the dropped history.
		for _, item := range current.committedPrefix[1:index] {
			if item.Type == llm.ItemToolCall {
				call := item.Data.(llm.ToolCall)
				if current.compactedCalls == nil {
					current.compactedCalls = make(map[string]string)
				}
				current.compactedCalls[call.CallID] = call.Name
			}
		}
		current.committedPrefix = append(current.committedPrefix[:1:1], current.committedPrefix[index:]...)
		current.prefixTokens = nil
	}
	current.prefixTokens = append(current.prefixTokens, prefixToken{
		committedPrefixIndex: len(current.committedPrefix),
		Tokens:               response.Usage.InputTokens + response.Usage.OutputTokens,
	})
}

func (current *builder) AddTool(tool llm.Tool) {
	current.request.Tools = append(current.request.Tools, tool)
}

func (current *builder) AddToolResult(
	callID string,
	payload []llm.ToolResultOutput,
	running bool,
) {
	runningIndex := slices.IndexFunc(current.stagedSuffix, func(item llm.Item) bool {
		if item.Type != llm.ItemToolResult {
			return false
		}
		result := item.Data.(llm.ToolResult)
		return result.CallID == callID && result.Running
	})
	if running {
		payload = []llm.ToolResultOutput{{Kind: llm.ToolResultText, Value: ToolCallRunningPayload}}
	}
	resultItem := llm.Item{
		Type: llm.ItemToolResult,
		Data: llm.ToolResult{CallID: callID, Output: payload, Running: running},
	}
	if runningIndex != -1 {
		current.stagedSuffix[runningIndex] = resultItem
		return
	}
	current.stagedSuffix = append(current.stagedSuffix, resultItem)
}

func (current *builder) stageItems(items ...llm.Item) {
	current.stagedSuffix = append(current.stagedSuffix, items...)
}

func (current *builder) Commit() {
	current.committedPrefix = append(current.committedPrefix, current.stagedSuffix...)
	current.stagedSuffix = nil
}

func (current *builder) Build() (Result, error) {
	request := current.request
	input := make([]llm.Item, 0, len(current.committedPrefix)+len(current.stagedSuffix))
	input = append(input, current.committedPrefix...)
	input = append(input, current.stagedSuffix...)
	if len(current.compactedCalls) != 0 {
		input = current.detachOrphanToolResults(input)
	}
	request.Input = input
	request.Tools = append([]llm.Tool(nil), request.Tools...)
	return Result{Request: request}, nil
}

// detachOrphanToolResults rewrites results whose tool call was omitted before
// the latest provider compaction, such as a long-running call that finished
// after it. The API rejects a function output without its call, so the result
// is delivered as a user message instead. Items are only appended after the
// compaction, so this never changes an earlier request's prefix.
func (current *builder) detachOrphanToolResults(input []llm.Item) []llm.Item {
	calls := make(map[string]bool)
	for _, item := range input {
		if item.Type == llm.ItemToolCall {
			calls[item.Data.(llm.ToolCall).CallID] = true
		}
	}
	var rewritten []llm.Item
	for index, item := range input {
		if item.Type != llm.ItemToolResult {
			continue
		}
		result := item.Data.(llm.ToolResult)
		if calls[result.CallID] {
			continue
		}
		if rewritten == nil {
			rewritten = slices.Clone(input)
		}
		rewritten[index] = llm.Item{Type: llm.ItemMessage, Data: llm.Message{
			Role: llm.RoleUser,
			Text: current.orphanToolResultText(result),
		}}
	}
	if rewritten == nil {
		return input
	}
	return rewritten
}

func (current *builder) orphanToolResultText(result llm.ToolResult) string {
	name, ok := current.compactedCalls[result.CallID]
	if !ok {
		name = "unknown tool"
	}
	var text strings.Builder
	fmt.Fprintf(&text, "Result of tool call %s (%s), which started before context compaction:", result.CallID, name)
	for _, output := range result.Output {
		switch output.Kind {
		case llm.ToolResultText:
			text.WriteString("\n")
			text.WriteString(output.Value)
		default:
			fmt.Fprintf(&text, "\n[%s output omitted]", output.Kind)
		}
	}
	return text.String()
}

// ProviderCompactionType is the provider item type of an in-band compaction.
const ProviderCompactionType = "compaction"

func latestServerCompaction(items []llm.Item) int {
	for index, item := range slices.Backward(items) {
		if item.Type != llm.ItemProvider {
			continue
		}
		if provider, ok := item.Data.(llm.ProviderItem); ok && provider.Type == ProviderCompactionType {
			return index
		}
	}
	return -1
}
