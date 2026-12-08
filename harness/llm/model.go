package llm

import "encoding/json/jsontext"

type Role string

const (
	RoleUser      Role = "user"
	RoleAssistant Role = "assistant"
	RoleSystem    Role = "system"
)

type ItemType string

const (
	ItemMessage    ItemType = "message"
	ItemToolCall   ItemType = "tool_call"
	ItemToolResult ItemType = "tool_result"
	ItemProvider   ItemType = "provider"
)

type Item struct {
	ProviderID string
	Type       ItemType
	Data       any
}

type Message struct {
	Role  Role
	Text  string
	Phase string
}

type ToolCall struct {
	CallID    string
	Name      string
	Arguments string
}

type ToolResultKind string

const (
	ToolResultText  ToolResultKind = "text"
	ToolResultImage ToolResultKind = "image"
)

type ToolResultOutput struct {
	Kind  ToolResultKind
	Value string
}

type ToolResult struct {
	CallID  string
	Output  []ToolResultOutput
	Running bool
}

// Raw is required and authoritative for replay. Display is a presentation projection.
type ProviderItem struct {
	Type    string
	Raw     jsontext.Value
	Display *ProviderDisplay `json:",omitzero"`
}

type ProviderDisplayKind string

const ProviderDisplayReasoning ProviderDisplayKind = "reasoning"

type ProviderDisplay struct {
	Kind ProviderDisplayKind
	Text string
}

type ToolType string

const (
	ToolFunction ToolType = "function"
	ToolHosted   ToolType = "hosted"
)

type Tool struct {
	Type        ToolType
	Name        string
	Description string
	Parameters  map[string]any
}

type Model struct {
	ID                  string
	CompactionThreshold int64
	Compaction          CompactionMode `json:",omitzero"`
	MaxOutputTokens     *int64
	ReasoningEffort     ReasoningEffort
}

// CompactionMode selects who compacts context once CompactionThreshold is reached.
type CompactionMode string

const (
	// CompactionSummary (the default) has the harness summarize older history
	// in a separate model turn and restart the context from that summary.
	CompactionSummary CompactionMode = "summary"
	// CompactionServer asks the provider to compact in-band (OpenAI Responses
	// context_management). The provider returns an opaque compaction item, and
	// reasoning after it survives, unlike a client-side summary.
	CompactionServer CompactionMode = "server"
)

func (mode CompactionMode) Valid() bool {
	switch mode {
	case "", CompactionSummary, CompactionServer:
		return true
	default:
		return false
	}
}

type ReasoningEffort string

const (
	ReasoningEffortLow    ReasoningEffort = "low"
	ReasoningEffortMedium ReasoningEffort = "medium"
	ReasoningEffortHigh   ReasoningEffort = "high"
	ReasoningEffortXHigh  ReasoningEffort = "xhigh"
	ReasoningEffortMax    ReasoningEffort = "max"
)

func (effort ReasoningEffort) Valid() bool {
	switch effort {
	case ReasoningEffortLow, ReasoningEffortMedium, ReasoningEffortHigh, ReasoningEffortXHigh, ReasoningEffortMax:
		return true
	default:
		return false
	}
}

type Request struct {
	Model Model
	Input []Item
	Tools []Tool
}

type StopReason string

const (
	StopComplete        StopReason = "complete"
	StopMaxOutputTokens StopReason = "max_output_tokens"
	StopRefused         StopReason = "refused"
)

type Response struct {
	ID      string
	Stop    StopReason
	Output  []Item `json:",omitzero"`
	Usage   Usage
	Failure *Failure
	// InputTransformations is the provider's raw report of input items it changed
	// or removed, such as OpenAI dropping reasoning after a prefix_mismatch.
	InputTransformations jsontext.Value `json:",omitzero"`
}

type Usage struct {
	TokenUsage
	ByModel map[string]TokenUsage `json:",omitzero"` // Empty key means the model was not reported.
	Raw     jsontext.Value        `json:",omitzero"`
}

// InputTokens includes CachedInputTokens and CacheWriteInputTokens.
// OutputTokens includes ReasoningTokens.
type TokenUsage struct {
	InputTokens           int64
	CachedInputTokens     int64
	CacheWriteInputTokens int64
	OutputTokens          int64
	ReasoningTokens       int64
}

func (usage TokenUsage) Add(other TokenUsage) TokenUsage {
	return TokenUsage{
		InputTokens:           usage.InputTokens + other.InputTokens,
		CachedInputTokens:     usage.CachedInputTokens + other.CachedInputTokens,
		CacheWriteInputTokens: usage.CacheWriteInputTokens + other.CacheWriteInputTokens,
		OutputTokens:          usage.OutputTokens + other.OutputTokens,
		ReasoningTokens:       usage.ReasoningTokens + other.ReasoningTokens,
	}
}

type Failure struct {
	Code    string
	Message string
}
