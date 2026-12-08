// Package usagereport summarizes token usage, cost, compaction, and dropped
// reasoning from runner JSONL output or persisted session logs.
package usagereport

import (
	"bufio"
	"bytes"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"fmt"
	"io"

	"github.com/unreallabsai/unreal-agent/harness/llm"
	"github.com/unreallabsai/unreal-agent/harness/session"
	"github.com/unreallabsai/unreal-agent/harness/sessionstore"
)

// Prices are USD per million tokens. Requests whose input exceeds
// LongContextThreshold bill input-side rates times LongInputMultiplier and
// output times LongOutputMultiplier; a zero threshold disables the surcharge.
type Prices struct {
	Input                float64
	CachedInput          float64
	CacheWriteInput      float64
	Output               float64
	LongContextThreshold int64
	LongInputMultiplier  float64
	LongOutputMultiplier float64
}

// Presets holds published list prices.
var Presets = map[string]Prices{
	"gpt-6.2-sol": {
		Input: 2, CachedInput: 0.1, CacheWriteInput: 2.5, Output: 10,
		LongContextThreshold: 272_000, LongInputMultiplier: 2, LongOutputMultiplier: 1.5,
	},
}

type Totals struct {
	Responses int
	llm.TokenUsage
	UncachedInputTokens int64
	CostUSD             float64
}

func uncachedInput(usage llm.TokenUsage) int64 {
	return max(usage.InputTokens-usage.CachedInputTokens-usage.CacheWriteInputTokens, 0)
}

// Cost returns the USD cost of one response's usage.
func (prices Prices) Cost(usage llm.TokenUsage) float64 {
	inputMultiplier, outputMultiplier := 1.0, 1.0
	if prices.LongContextThreshold > 0 && usage.InputTokens > prices.LongContextThreshold {
		inputMultiplier, outputMultiplier = prices.LongInputMultiplier, prices.LongOutputMultiplier
	}
	return (float64(uncachedInput(usage))*prices.Input+
		float64(usage.CachedInputTokens)*prices.CachedInput+
		float64(usage.CacheWriteInputTokens)*prices.CacheWriteInput)*inputMultiplier/1e6 +
		float64(usage.OutputTokens)*prices.Output*outputMultiplier/1e6
}

func (totals *Totals) add(usage llm.TokenUsage, prices Prices) {
	totals.Responses++
	totals.TokenUsage = totals.TokenUsage.Add(usage)
	totals.UncachedInputTokens += uncachedInput(usage)
	totals.CostUSD += prices.Cost(usage)
}

type Summary struct {
	// All counts every model response; Compaction counts only summarization turns.
	All        Totals
	Compaction Totals
	// ServerCompactions counts provider compaction items (server compaction mode).
	ServerCompactions int
	// LongContextResponses exceeded Prices.LongContextThreshold.
	LongContextResponses int
	MaxInputTokens       int64
	// ResponsesWithTransformations reported any input transformation.
	ResponsesWithTransformations int
	// PrefixMismatches counts transformations whose reason is prefix_mismatch,
	// i.e. reasoning the provider dropped because earlier history changed.
	PrefixMismatches            int
	ResponsesWithPrefixMismatch int
	SkippedLines                int
}

// Read accepts runner JSONL (one session item per line) and persisted session
// logs ({"type":"item","data":{"Item":...}} records). Lines that are neither
// are counted in SkippedLines.
func Read(input io.Reader, prices Prices) (Summary, error) {
	var summary Summary
	turnTypes := make(map[session.TurnID]session.TurnType)
	var responses []sessionstore.ModelResponse
	scanner := bufio.NewScanner(input)
	scanner.Buffer(make([]byte, 0, 1<<20), 1<<30)
	for scanner.Scan() {
		line := bytes.TrimSpace(scanner.Bytes())
		if len(line) == 0 {
			continue
		}
		item, isItem, ok := decodeItem(line)
		if !ok {
			summary.SkippedLines++
			continue
		}
		if !isItem {
			continue
		}
		switch data := item.Data.(type) {
		case session.Turn:
			turnTypes[data.ID] = data.Type
		case sessionstore.ModelResponse:
			responses = append(responses, data)
		case sessionstore.Fork:
			// A fork log starts with its parent's history; count only its own.
			responses = responses[:0]
		}
	}
	if err := scanner.Err(); err != nil {
		return Summary{}, fmt.Errorf("read usage log: %w", err)
	}
	for _, response := range responses {
		usage := response.Response.Usage.TokenUsage
		summary.All.add(usage, prices)
		if turnTypes[response.TurnID] == session.TurnCompaction {
			summary.Compaction.add(usage, prices)
		}
		for _, item := range response.Response.Output {
			if provider, ok := item.Data.(llm.ProviderItem); ok && item.Type == llm.ItemProvider && provider.Type == "compaction" {
				summary.ServerCompactions++
			}
		}
		summary.MaxInputTokens = max(summary.MaxInputTokens, usage.InputTokens)
		if prices.LongContextThreshold > 0 && usage.InputTokens > prices.LongContextThreshold {
			summary.LongContextResponses++
		}
		transformations, mismatches := countTransformations(response.Response.InputTransformations)
		if transformations > 0 {
			summary.ResponsesWithTransformations++
		}
		if mismatches > 0 {
			summary.PrefixMismatches += mismatches
			summary.ResponsesWithPrefixMismatch++
		}
	}
	return summary, nil
}

// decodeItem reports isItem false for valid non-item session log records.
func decodeItem(line []byte) (item sessionstore.Item, isItem, ok bool) {
	var record struct {
		Type string         `json:"type"`
		Data jsontext.Value `json:"data"`
	}
	if json.Unmarshal(line, &record) == nil && record.Type != "" {
		if record.Type != "item" {
			return sessionstore.Item{}, false, true
		}
		var wrapped struct{ Item sessionstore.Item }
		if json.Unmarshal(record.Data, &wrapped) != nil {
			return sessionstore.Item{}, false, false
		}
		return wrapped.Item, true, true
	}
	if json.Unmarshal(line, &item) != nil {
		return sessionstore.Item{}, false, false
	}
	return item, true, true
}

// countTransformations tolerates any element shape: an element counts as a
// prefix mismatch when any string inside it equals "prefix_mismatch".
func countTransformations(raw jsontext.Value) (transformations, mismatches int) {
	if len(raw) == 0 {
		return 0, 0
	}
	var elements []jsontext.Value
	if json.Unmarshal(raw, &elements) != nil {
		return 1, 0
	}
	for _, element := range elements {
		transformations++
		if containsString(element, "prefix_mismatch") {
			mismatches++
		}
	}
	return transformations, mismatches
}

func containsString(raw jsontext.Value, want string) bool {
	decoder := jsontext.NewDecoder(bytes.NewReader(raw))
	for {
		token, err := decoder.ReadToken()
		if err != nil {
			return false
		}
		if token.Kind() == '"' && token.String() == want {
			return true
		}
	}
}

// Write prints a human-readable report.
func Write(output io.Writer, name string, summary Summary, prices Prices) error {
	all := summary.All
	percent := func(part, whole int64) float64 {
		if whole == 0 {
			return 0
		}
		return 100 * float64(part) / float64(whole)
	}
	_, err := fmt.Fprintf(output, `%s
  responses:              %d (summary compaction turns: %d, server compactions: %d)
  input tokens:           %d (cached %.1f%%, cache writes %d, uncached %d)
  output tokens:          %d (reasoning %d)
  max request input:      %d
  summary turn tokens:    input %d, output %d
  long-context responses: %d (> %d input tokens)
  input transformations:  %d responses
  prefix mismatches:      %d dropped items in %d of %d responses (%.1f%%)
`,
		name,
		all.Responses, summary.Compaction.Responses, summary.ServerCompactions,
		all.InputTokens, percent(all.CachedInputTokens, all.InputTokens), all.CacheWriteInputTokens, all.UncachedInputTokens,
		all.OutputTokens, all.ReasoningTokens,
		summary.MaxInputTokens,
		summary.Compaction.InputTokens, summary.Compaction.OutputTokens,
		summary.LongContextResponses, prices.LongContextThreshold,
		summary.ResponsesWithTransformations,
		summary.PrefixMismatches, summary.ResponsesWithPrefixMismatch, all.Responses,
		percent(int64(summary.ResponsesWithPrefixMismatch), int64(all.Responses)),
	)
	if err != nil {
		return err
	}
	if prices != (Prices{}) {
		_, err = fmt.Fprintf(output, "  estimated cost:         $%.4f (compaction $%.4f)\n", all.CostUSD, summary.Compaction.CostUSD)
	}
	if err == nil && summary.SkippedLines > 0 {
		_, err = fmt.Fprintf(output, "  skipped lines:          %d\n", summary.SkippedLines)
	}
	return err
}
