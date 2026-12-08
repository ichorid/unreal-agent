# Unreal Agent

An async-first agent harness from Unreal Labs.

- [harness/](harness/) — the library.
- [cmd/](cmd/) — executables that use the library.
  - [cmd/unreal-agent-runner](cmd/unreal-agent-runner) - cloud agent runner.
  - [cmd/unreal-agent-tui](cmd/unreal-agent-tui) - cozy TUI.
- [benchmarks/](benchmarks/) — benchmark runners.

## Glossary

- **Input**: an event with a caller-supplied globally unique ID that remains
  stable across redeliveries.
- **Inbox**: session-scoped, in-memory deduplication of external, control, and
  crash inputs.
- **Session**: append-only persisted history that can be forked.
- **LLM turn**: the coordinator-managed sequence around one logical LLM request.
- **Tool**: a capability described by a schema and bound to a translator.
- **Tool call**: a model-produced request to use a tool.
- **Tool translator**: validates a tool call and translates it into one or more
  operations. It runs synchronously on the coordinator's event loop and must not
  perform I/O or suspend the loop.
- **Tool call status**: the translation outcome: a validation error or references
  to submitted operations. Operation execution state is tracked separately;
  the translator formats these into a model-facing result.
- **Operation**: a serializable description of work produced by a tool translator
  for asynchronous execution. Implementations are encouraged to use the available
  [primitives](harness/primitives/).

## Components

| Component | Responsibility |
| --- | --- |
| Session inbox | Volatile, session-scoped input idempotency. |
| Coordinator | Persist accepted inputs, run LLM turns, resolve tool translators through the registry, and dispatch committed operations. |
| Session store | Persist canonical session history and operation state; support recovery and forks; atomically record tool-call status with operations. |
| Context builder | Statefully assemble model input in memory. Return the model input together with a record of anything omitted, truncated, or compacted. Perform no I/O and accept no persistence dependencies. |
| LLM Adapter | Send prepared model input to a provider and return a normalized completed response. Own authentication, cancellation, and provider errors. |
| Tool registry | Own the fixed Bash, ViewImage, and skill-use definitions and their translators; expose the host-selected set. |
| Tool translator | Validate a tool call and produce its status and operations. Format a recorded call status and prepared operation output into model results. Perform no I/O. |
| Operation manager | Actor runtime for durable operations. The local implementation is swappable. |

## Extending the harness

Harness components are composable, and alternative implementations of their interfaces are encouraged.

We intend to preserve these invariants:

- Session-store items are serializable, and the storage format is versioned.
- We'll do our best to maintain backwards compatibility for sessions.
  An unsupported session version will always cause an explicit error on resume.
- Operations are versioned and always serializable.

For example, a proxy operations manager can send serialized operations to a
local operations manager running in a process inside a remote sandbox, allowing
tools to execute there.

## Context compaction and usage reports

Each model in `~/.config/unreal-agent/settings.json` (merged over
[the built-in catalog](harness/settings/default_settings.json)) can choose how
context is compacted once `compaction_threshold` is reached:

- `"compaction": "summary"` (default): the harness asks the model for a handoff
  summary and restarts the context from it. Works with every provider. OpenAI
  reasoning items in the turns kept after the summary are dropped at that point:
  they were produced against the history the summary replaced, and the API
  would reject them (`prefix_mismatch`) on every later request.
- `"compaction": "server"` (experimental): OpenAI Responses providers only. The
  request carries `context_management` and the server compacts in-band,
  returning an opaque `compaction` item; history before the latest compaction
  item is dropped (the system message is kept). Results of tool calls that
  started before a compaction arrive as user messages; image outputs in them
  are replaced by a placeholder. **Known problem (GPT-6.2 Sol, December 2026):
  every reasoning item produced after a server compaction is dropped by the API
  on the next request, so the model works without its reasoning from then on.**
  No client-side history layout avoided it (first message kept or not, full
  history resent, rejected items removed, items resent verbatim); Codex CLI
  keeps this feature behind an experimental flag. In a 150-request task it took
  twice the requests and 2.6x the input tokens of `summary`. Use `summary`
  unless you are testing a server-side fix.

```json
{"providers":{"openai":{"info":{"id":"openai","name":"OpenAI"},"models":[
  {"id":"gpt-6.2-sol","name":"GPT-6.2 Sol","context_window":1050000,
   "compaction_threshold":244800,"compaction":"summary"}]}}}
```

Models missing from settings use a 100K-token fallback threshold.

`unreal-agent-usage` summarizes runner JSONL or session logs: cached vs
uncached input, reasoning tokens, compactions, requests above the long-context
price boundary, reasoning the API dropped (`prefix_mismatch` in
`input_transformations`), and estimated cost:

```sh
unreal-agent-runner -p '...' > run.jsonl
unreal-agent-usage -prices gpt-6.2-sol run.jsonl ~/.local/state/unreal-agent/sessions/*.session.jsonl
```

### Searchable transcript and spend cap

Two runner options borrow from JAZ ("Harness as a Language", MIT CSAIL), where
exposing the agent's own history as data mattered more than subagents:

- `-transcript PATH` appends every message, tool call, and full tool output to
  a plain-text file and tells the model (once, in the system prompt) that it can
  grep it. After compaction the model can recover exact details instead of
  relying on a summary. The system prompt stays fixed, so caching and retained
  reasoning are unaffected.
- `-max-cost-usd N -prices gpt-6.2-sol` caps spend per run: at the cap the
  model gets a message to wrap up; at 1.25× the cap the run stops.
