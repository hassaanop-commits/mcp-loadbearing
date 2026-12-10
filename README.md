# mcp-loadbearing

**Find which MCP tool descriptions are load-bearing before you compress them.**

MCP servers send every tool's name, description and JSON schema to the model on every request. Large servers cost 10k–17k+ tokens before the user says anything, so stripping descriptions is now a common fix (mcp-compressor, schema strippers, lazy-schema proxies).

The risk nobody measures: **some descriptions are the only thing telling the model which of two look-alike tools to call**, or that a tool is destructive, or that a date must be ISO 8601. Strip those and routing fails *silently*.

`mcp-loadbearing` reads your tool list and, for every tool:

1. **Finds look-alikes.** It compares tools with all descriptions removed (name words + parameter names and types). If `search_issues` and `search_pull_requests` look the same without text, the text is load-bearing.
2. **Finds cue sentences.** These are sentences that carry routing hints ("use X instead", "only, not issues"), side-effect warnings ("cannot be undone", "sends an email"), formats and limits ("ISO 8601", "at most 100"), preconditions, deprecations, and references to other tools.
3. **Gives a verdict** for each tool: `KEEP` (critical), `TRIM` (keep only the cue sentences) or `STRIP`.
4. **Compresses** using the verdicts. It also drops `$schema`, `title`, `examples` and filler parameter descriptions, and keeps `enum`s.
5. **Runs an offline routing check.** A BM25 router picks a tool for each probe query before and after compression, so you can see which tools would start being confused.

It needs no API keys and no dependencies. It is a single Python file using only the standard library (3.9+).

## Example

On the bundled 16-tool sample (GitHub + filesystem + calendar style):

| Mode | Est. tokens | Routing, auto probes (BM25 proxy) |
|---|---:|---:|
| original | 1985 | 100% |
| `safe` | 1751 (−11.8%) | **100%**, no regressions |
| `aggressive` | 1303 (−34.4%) | 81% |
| strip every description | — | 50% |

With the hand-written probes in [`examples/probes.json`](examples/probes.json), `aggressive` mode makes *"rename notes.txt to notes-old.txt"* route to **`delete_file`** instead of `move_file`. That is the kind of silent, dangerous regression this tool is built to catch before it reaches production. `safe` mode has no regressions on either probe set.

```text
| Tool | Tokens | Verdict | Nearest look-alike | Why |
|---|---:|---|---|---|
| `delete_file` | 83 | KEEP | read_file (0.63) | looks like `read_file` without descriptions; warns about side effects; says when to use it vs. other tools |
| `search_issues` | 160 | KEEP | search_pull_requests (0.59) | looks like `search_pull_requests` without descriptions; says when to use it vs. other tools |
| `list_events` | 137 | TRIM | list_repositories (0.18) | format |
| `get_weather` | 116 | STRIP | get_issue (0.18) | - |
```

See the full reports in [`examples/report_safe.md`](examples/report_safe.md) and [`examples/report_aggressive.md`](examples/report_aggressive.md).

## Install

```bash
pip install git+https://github.com/hassaanop-commits/mcp-loadbearing.git
# or just copy mcp_loadbearing.py, since it has no dependencies
```

## Usage

Get a tool list from your server (any MCP inspector's `tools/list` output works), or use an OpenAI/Anthropic `tools` array.

```bash
# Report: verdict per tool, savings, routing check
mcp-loadbearing analyze tools.json
mcp-loadbearing analyze tools.json --mode aggressive --json

# Write a compressed tool file plus a Markdown report
mcp-loadbearing compress tools.json -o tools.slim.json --report report.md

# CI gate: fail if over budget or if routing gets worse
mcp-loadbearing check tools.json --budget 8000 --min-routing 1.0

# Use your own routing probes (recommended)
mcp-loadbearing analyze tools.json --probes probes.json
```

`probes.json` is a list of real user requests and the tool that should handle them:

```json
[
  {"query": "find open PRs waiting for my review", "expected": "search_pull_requests"},
  {"query": "remove the old log file for good", "expected": "delete_file"}
]
```

Without `--probes`, it makes one probe per tool from that tool's original description, with the tool's own name words removed.

### Accepted input shapes

- MCP `tools/list` result: `{"tools": [{"name", "description", "inputSchema"}]}`
- Full JSON-RPC response: `{"jsonrpc": "2.0", "result": {"tools": [...]}}`
- OpenAI: `[{"type": "function", "function": {"name", "description", "parameters"}}]`
- Anthropic: `[{"name", "description", "input_schema"}]`

The output keeps the same shape as the input.

### Modes

| Verdict | `safe` | `aggressive` |
|---|---|---|
| KEEP (critical) | description unchanged | first sentence + cue sentences |
| TRIM (keep-cues) | first sentence + cue sentences | cue sentences only |
| STRIP | shortened first sentence | removed |

## Python API

```python
import json, mcp_loadbearing as lb

doc = json.load(open("tools.json"))
summary = lb.summarize(doc, mode="safe", threshold=0.45)
print(lb.render_markdown(summary))
slim, reports = lb.compress_document(doc, mode="aggressive")
```

## Limits (read these)

- **Token counts are estimates** (compact JSON characters ÷ 4). Use them to compare before and after, not for billing.
- **The routing check is a lexical proxy, not a model.** It catches the obvious cases (a tool losing the only words that separate it from a sibling). Confirm with your real model and your own eval set before you ship a compressed schema.
- Cue detection uses English regexes. Descriptions in other languages will mostly come out as `STRIP`, so review them by hand.

## Why this exists

A 2026 survey of MCP developer pain points listed **schema overhead eating the context window** as a top issue. Since then, compression tools have appeared, and coverage of one of them pointed out the remaining gap: there was no tooling to tell which descriptions are load-bearing before you strip them. This project fills that gap and is meant to run *before* (or alongside) any compressor.

## Development

```bash
python -m pytest -q
```

MIT License.
