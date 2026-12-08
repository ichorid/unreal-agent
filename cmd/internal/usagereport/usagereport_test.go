package usagereport

import (
	"math"
	"strings"
	"testing"
)

const runnerLog = `{"Sequence":1,"RecordedAt":"2026-12-08T10:00:00Z","Kind":"turn","Data":{"ID":"t1","PreviousTurnID":"","Type":"regular"}}
{"Sequence":2,"RecordedAt":"2026-12-08T10:00:01Z","Kind":"model_response","Data":{"TurnID":"t1","Response":{"ID":"r1","Stop":"complete","Usage":{"InputTokens":100000,"CachedInputTokens":80000,"CacheWriteInputTokens":0,"OutputTokens":2000,"ReasoningTokens":1500},"InputTransformations":[{"id":"rs_1","reason":"prefix_mismatch"},{"id":"rs_2","reason":"other"}]}}}
{"Sequence":3,"RecordedAt":"2026-12-08T10:00:02Z","Kind":"turn","Data":{"ID":"t2","PreviousTurnID":"t1","Type":"compaction"}}
{"Sequence":4,"RecordedAt":"2026-12-08T10:00:03Z","Kind":"model_response","Data":{"TurnID":"t2","Response":{"ID":"r2","Stop":"complete","Usage":{"InputTokens":300000,"CachedInputTokens":0,"CacheWriteInputTokens":0,"OutputTokens":1000,"ReasoningTokens":0},"Output":[{"ProviderID":"cmp_1","Type":"provider","Data":{"Type":"compaction","Raw":{"id":"cmp_1","type":"compaction","encrypted_content":"x"}}}]}}}
not json
`

func TestReadRunnerLog(t *testing.T) {
	summary, err := Read(strings.NewReader(runnerLog), Presets["gpt-6.2-sol"])
	if err != nil {
		t.Fatal(err)
	}
	if summary.All.Responses != 2 || summary.Compaction.Responses != 1 {
		t.Fatalf("responses = %d, compaction = %d", summary.All.Responses, summary.Compaction.Responses)
	}
	if summary.All.InputTokens != 400_000 || summary.All.CachedInputTokens != 80_000 || summary.All.UncachedInputTokens != 320_000 {
		t.Fatalf("input totals = %+v", summary.All)
	}
	if summary.PrefixMismatches != 1 || summary.ResponsesWithPrefixMismatch != 1 || summary.ResponsesWithTransformations != 1 {
		t.Fatalf("transformations = %+v", summary)
	}
	if summary.ServerCompactions != 1 {
		t.Fatalf("server compactions = %d", summary.ServerCompactions)
	}
	if summary.LongContextResponses != 1 || summary.MaxInputTokens != 300_000 || summary.SkippedLines != 1 {
		t.Fatalf("long context = %+v", summary)
	}
	// r1: 20K uncached*$2 + 80K cached*$0.1 + 2K out*$10 = 0.04+0.008+0.02.
	// r2 (long context): 300K*$2*2 + 1K*$10*1.5 = 1.2+0.015.
	if want := 0.068 + 1.215; math.Abs(summary.All.CostUSD-want) > 1e-9 {
		t.Fatalf("cost = %f, want %f", summary.All.CostUSD, want)
	}
	if math.Abs(summary.Compaction.CostUSD-1.215) > 1e-9 {
		t.Fatalf("compaction cost = %f", summary.Compaction.CostUSD)
	}
}

func TestReadSessionLog(t *testing.T) {
	var log strings.Builder
	log.WriteString(`{"type":"session","data":{"Version":2,"Session":{"ID":"s","CreatedAt":"2026-12-08T10:00:00Z"}}}` + "\n")
	for _, line := range strings.Split(strings.TrimSpace(runnerLog), "\n")[:4] {
		log.WriteString(`{"type":"item","data":{"Item":` + line + `}}` + "\n")
	}
	log.WriteString(`{"type":"operation","data":{}}` + "\n")
	summary, err := Read(strings.NewReader(log.String()), Prices{})
	if err != nil {
		t.Fatal(err)
	}
	if summary.All.Responses != 2 || summary.Compaction.Responses != 1 || summary.All.CostUSD != 0 || summary.SkippedLines != 0 {
		t.Fatalf("summary = %+v", summary)
	}
}

func TestCountTransformationsToleratesShapes(t *testing.T) {
	for _, test := range []struct {
		raw                         string
		transformations, mismatches int
	}{
		{raw: ""},
		{raw: `[]`},
		{raw: `[{"reason":{"type":"prefix_mismatch"}}]`, transformations: 1, mismatches: 1},
		{raw: `[{"note":"prefix_mismatch_like"}]`, transformations: 1},
		{raw: `{"unexpected":"object"}`, transformations: 1},
	} {
		transformations, mismatches := countTransformations([]byte(test.raw))
		if transformations != test.transformations || mismatches != test.mismatches {
			t.Errorf("%s: got %d/%d, want %d/%d", test.raw, transformations, mismatches, test.transformations, test.mismatches)
		}
	}
}

func TestReadCountsOnlyForkOwnHistory(t *testing.T) {
	lines := strings.Split(strings.TrimSpace(runnerLog), "\n")
	log := lines[0] + "\n" + lines[1] + "\n" +
		`{"Sequence":3,"RecordedAt":"2026-12-08T10:00:02Z","Kind":"fork","Data":{"ParentID":"parent","PreviousTurnID":"t1"}}` + "\n" +
		lines[2] + "\n" + lines[3] + "\n"
	summary, err := Read(strings.NewReader(log), Prices{})
	if err != nil {
		t.Fatal(err)
	}
	if summary.All.Responses != 1 || summary.All.InputTokens != 300_000 || summary.PrefixMismatches != 0 {
		t.Fatalf("fork summary = %+v", summary)
	}
}
