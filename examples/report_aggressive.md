# mcp-loadbearing report (aggressive mode)

- Tools: **16**
- Estimated tokens: **1985 -> 1303** (34.4% saved)
- Load-bearing: 5 critical, 3 keep-cues, 8 strippable
- Routing check (8 probes, BM25 proxy): 75% -> **62%** (stripping every description would give 50%)

| Tool | Tokens | Verdict | Nearest look-alike | Why |
|---|---:|---|---|---|
| `create_event` | 165 | KEEP | create_issue (0.18) | description warns about side effects |
| `search_issues` | 160 | KEEP | search_pull_requests (0.59) | looks like `search_pull_requests` without descriptions (structural similarity 0.59); description says when to use it vs. other tools |
| `search_pull_requests` | 145 | KEEP | search_issues (0.59) | looks like `search_issues` without descriptions (structural similarity 0.59); description says when to use it vs. other tools |
| `write_file` | 112 | KEEP | read_file (0.41) | description warns about side effects; description says when to use it vs. other tools |
| `delete_file` | 83 | KEEP | read_file (0.63) | looks like `read_file` without descriptions (structural similarity 0.63); description warns about side effects; description says when to use it vs. other tools |
| `list_events` | 137 | TRIM | list_repositories (0.18) | format |
| `read_multiple_files` | 97 | TRIM | read_file (0.14) | description says when to use it vs. other tools |
| `read_file` | 87 | TRIM | delete_file (0.63) | looks like `delete_file` without descriptions (structural similarity 0.63) |
| `edit_file` | 169 | STRIP | read_file (0.33) | - |
| `create_issue` | 166 | STRIP | get_issue (0.33) | - |
| `get_issue` | 130 | STRIP | create_issue (0.33) | - |
| `search_code` | 116 | STRIP | search_issues (0.30) | - |
| `get_weather` | 116 | STRIP | get_issue (0.18) | - |
| `translate_text` | 115 | STRIP | - | - |
| `list_repositories` | 99 | STRIP | list_events (0.18) | - |
| `move_file` | 90 | STRIP | read_file (0.18) | - |

## Routing regressions after compression

- expected `move_file`, now routes to `delete_file`

_Token counts are estimates (JSON chars / 4). The routing check is a lexical proxy, not a model; confirm with your own evals._
