"""mcp-loadbearing: find which MCP tool descriptions are load-bearing before you compress them.

Stripping natural-language descriptions from MCP / function-calling tool schemas saves
a lot of context, but some descriptions carry the only signal that tells a model which
of two look-alike tools to call, or that a tool is destructive, or that a date must be
ISO 8601. Remove those and routing fails silently.

This module scores every description, keeps the sentences that matter, trims the rest,
and runs an offline routing check so you can see what compression would break.

Standard library only. Python 3.9+.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

__version__ = "0.1.0"

# --------------------------------------------------------------------------------------
# Text helpers
# --------------------------------------------------------------------------------------

STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "by", "is",
    "are", "be", "this", "that", "it", "its", "as", "at", "from", "can", "will", "you",
    "your", "if", "when", "which", "these", "those", "into", "use", "used", "using",
    "returns", "return", "given", "specified", "tool", "how", "what", "me", "my", "show",
    "please", "do", "does", "want", "need", "all",
}

GENERIC_PARAM_NAMES = {
    "id", "q", "query", "data", "value", "input", "type", "mode", "text", "body",
    "path", "name", "key", "options", "params", "payload", "target", "source", "content",
}

CUE_PATTERNS: Dict[str, str] = {
    # Tells the model when (not) to pick this tool over another one.
    "routing": r"\b(instead|rather than|not for|don'?t use|do not use|use this (only|when|for)|"
               r"only (when|if|for|use)|unlike|as opposed to|prefer|in contrast|"
               r"for .{1,40}, use|(only|exclusively)\b[^.]{0,40}\bnot\b|\bnot\b[^.]{0,20}\bonly\b)\b",
    # Side effects the model must know about before calling.
    "safety": r"\b(destructive|irreversible|permanent(ly)?|cannot be undone|can ?not be undone|"
              r"deletes?|overwrites?|dangerous|caution|warning|requires? (approval|confirmation)|"
              r"sends? (an? )?(email|message|payment)|charges?)\b",
    # Value formats, units and limits that the JSON schema does not express.
    "format": r"(\b(iso ?8601|utc|rfc ?\d+|e\.164|uuid|base64|url-?encoded|regex|glob|"
              r"absolute path|relative path|zero-based|one-based|0-indexed|1-indexed|"
              r"cents|milliseconds|seconds|minutes|bytes|kb|mb|"
              r"at most|at least|maximum|minimum|max|min|defaults? to|"
              r"yyyy-mm-dd|hh:mm|timezone|time zone|case-sensitive|case-insensitive|"
              r"for example|for instance|e\.g|syntax)\b)",
    # Ordering and preconditions.
    "precondition": r"\b(must (first|be|call|have)|first call|before calling|after calling|"
                    r"call .{1,40} first|requires? (a|an|the)? ?(prior|existing|valid))\b",
    "deprecation": r"\b(deprecated|legacy|will be removed|obsolete)\b",
}
_CUE_RE = {k: re.compile(v, re.IGNORECASE) for k, v in CUE_PATTERNS.items()}

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9`\"'(])|\n+")
_CAMEL = re.compile(r"([a-z0-9])([A-Z])")


_ABBREV = re.compile(r"\b(e\.g|i\.e|etc|vs|approx|incl)\.", re.IGNORECASE)


def split_sentences(text: str) -> List[str]:
    text = (text or "").strip()
    if not text:
        return []
    protected = _ABBREV.sub(lambda m: m.group(0)[:-1] + "\x00", text)
    parts = [p.strip().replace("\x00", ".") for p in _SENT_SPLIT.split(protected)]
    return [p for p in parts if p]


def tokenize(text: str) -> List[str]:
    text = _CAMEL.sub(r"\1 \2", text or "")
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in STOPWORDS and len(w) > 1]


def estimate_tokens(obj: Any) -> int:
    """Rough token estimate: compact JSON characters / 4 (the usual BPE rule of thumb).

    Good for comparing before/after; not an exact count for any specific model.
    """
    if not isinstance(obj, str):
        obj = json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
    return max(1, math.ceil(len(obj) / 4))


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


# --------------------------------------------------------------------------------------
# Loading tools in MCP / OpenAI / Anthropic shapes
# --------------------------------------------------------------------------------------


@dataclass
class Tool:
    name: str
    description: str
    schema: Dict[str, Any]
    raw: Dict[str, Any]              # the dict in the (copied) document
    desc_owner: Dict[str, Any]       # dict that holds the "description" key
    schema_key: Optional[str]        # key in desc_owner holding the schema

    @property
    def params(self) -> Dict[str, Any]:
        props = self.schema.get("properties") if isinstance(self.schema, dict) else None
        return props if isinstance(props, dict) else {}

    @property
    def required(self) -> List[str]:
        req = self.schema.get("required") if isinstance(self.schema, dict) else None
        return list(req) if isinstance(req, list) else []


SCHEMA_KEYS = ("inputSchema", "input_schema", "parameters")


def _tool_list(doc: Any) -> List[Dict[str, Any]]:
    if isinstance(doc, list):
        return doc
    if isinstance(doc, dict):
        if isinstance(doc.get("tools"), list):
            return doc["tools"]
        result = doc.get("result")
        if isinstance(result, dict) and isinstance(result.get("tools"), list):
            return result["tools"]
        if "name" in doc:
            return [doc]
    raise ValueError("Could not find a tool list. Expected a list, {'tools': [...]}, "
                     "or a JSON-RPC tools/list response.")


def parse_tools(doc: Any) -> List[Tool]:
    """Parse tools from a document. The returned Tool objects point into `doc`."""
    tools: List[Tool] = []
    for entry in _tool_list(doc):
        if not isinstance(entry, dict):
            continue
        owner = entry
        if entry.get("type") == "function" and isinstance(entry.get("function"), dict):
            owner = entry["function"]          # OpenAI chat-completions shape
        name = owner.get("name")
        if not name:
            continue
        schema_key = next((k for k in SCHEMA_KEYS if isinstance(owner.get(k), dict)), None)
        schema = owner[schema_key] if schema_key else {}
        tools.append(Tool(name=str(name), description=str(owner.get("description") or ""),
                          schema=schema, raw=entry, desc_owner=owner, schema_key=schema_key))
    if not tools:
        raise ValueError("No tools with a 'name' were found.")
    return tools


def load_document(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


# --------------------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------------------


@dataclass
class Cue:
    kind: str
    sentence: str


@dataclass
class ToolReport:
    name: str
    tokens: int
    description_tokens: int
    level: str = "strippable"         # critical | keep-cues | strippable
    nearest: Optional[str] = None
    structural_similarity: float = 0.0
    cues: List[Cue] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "tokens": self.tokens,
            "description_tokens": self.description_tokens,
            "level": self.level,
            "nearest_lookalike": self.nearest,
            "structural_similarity": round(self.structural_similarity, 3),
            "cues": [{"kind": c.kind, "sentence": c.sentence} for c in self.cues],
            "reasons": self.reasons,
        }


def find_cues(text: str, other_tool_names: List[str]) -> List[Cue]:
    cues: List[Cue] = []
    lowered_names = [n.lower() for n in other_tool_names if n]
    for sentence in split_sentences(text):
        low = sentence.lower()
        for kind, rx in _CUE_RE.items():
            if rx.search(sentence):
                cues.append(Cue(kind, sentence))
                break
        else:
            if any(re.search(r"(?<![a-z0-9_])" + re.escape(n) + r"(?![a-z0-9_])", low)
                   for n in lowered_names):
                cues.append(Cue("cross-reference", sentence))
    return cues


def structural_features(tool: Tool) -> Tuple[set, set]:
    name_tokens = set(tokenize(tool.name.replace("_", " ").replace("-", " ")))
    param_sig = set()
    for pname, pschema in tool.params.items():
        ptype = pschema.get("type", "any") if isinstance(pschema, dict) else "any"
        param_sig.add(f"{pname}:{ptype}")
    return name_tokens, param_sig


def structural_similarity(a: Tool, b: Tool) -> float:
    """How alike two tools look with every description removed."""
    an, ap = structural_features(a)
    bn, bp = structural_features(b)
    name_sim = jaccard(an, bn)
    if not ap and not bp:
        param_sim = 0.5
    else:
        param_sim = jaccard(ap, bp)
    return 0.55 * name_sim + 0.45 * param_sim


def analyze(tools: List[Tool], threshold: float = 0.45) -> List[ToolReport]:
    names = [t.name for t in tools]
    reports: List[ToolReport] = []
    for i, tool in enumerate(tools):
        others = [n for n in names if n != tool.name]
        rep = ToolReport(
            name=tool.name,
            tokens=estimate_tokens(tool.raw),
            description_tokens=estimate_tokens(tool.description) if tool.description else 0,
        )
        best, best_sim = None, 0.0
        for j, other in enumerate(tools):
            if i == j:
                continue
            s = structural_similarity(tool, other)
            if s > best_sim:
                best, best_sim = other.name, s
        rep.nearest, rep.structural_similarity = best, best_sim
        rep.cues = find_cues(tool.description, others)

        kinds = {c.kind for c in rep.cues}
        confusable = best_sim >= threshold
        if confusable:
            rep.reasons.append(f"looks like `{best}` without descriptions "
                               f"(structural similarity {best_sim:.2f})")
        if "safety" in kinds:
            rep.reasons.append("description warns about side effects")
        if kinds & {"routing", "cross-reference"}:
            rep.reasons.append("description says when to use it vs. other tools")

        if "safety" in kinds or (confusable and kinds & {"routing", "cross-reference"}):
            rep.level = "critical"
        elif kinds or confusable:
            rep.level = "keep-cues"
        else:
            rep.level = "strippable"
        reports.append(rep)
    return reports


# --------------------------------------------------------------------------------------
# Compression
# --------------------------------------------------------------------------------------

NOISE_KEYS = ("$schema", "title", "examples", "$comment")


def _shorten_first_sentence(text: str, limit: int = 90) -> str:
    sents = split_sentences(text)
    if not sents:
        return ""
    first = sents[0]
    if len(first) > limit:
        cut = first[:limit].rsplit(" ", 1)[0].rstrip(",;:")
        first = cut + "..."
    return first


def _keep_sentences(text: str, keep: List[str], include_first: bool = True) -> str:
    sents = split_sentences(text)
    if not sents:
        return ""
    keep_set = set(keep)
    out = [s for idx, s in enumerate(sents) if (include_first and idx == 0) or s in keep_set]
    return " ".join(out)


def _param_is_load_bearing(pname: str, pdesc: str) -> bool:
    if not pdesc:
        return False
    if pname.lower() in GENERIC_PARAM_NAMES or len(pname) <= 2:
        return True
    return any(rx.search(pdesc) for rx in _CUE_RE.values())


def _compress_schema(schema: Any, mode: str, keep_param_desc: bool = False) -> Any:
    if isinstance(schema, list):
        return [_compress_schema(s, mode, keep_param_desc) for s in schema]
    if not isinstance(schema, dict):
        return schema
    out: Dict[str, Any] = {}
    for key, value in schema.items():
        if key in NOISE_KEYS:
            continue
        if key == "properties" and isinstance(value, dict):
            props = {}
            for pname, pschema in value.items():
                p = _compress_schema(pschema, mode, keep_param_desc)
                if keep_param_desc:
                    pass
                elif isinstance(p, dict) and isinstance(p.get("description"), str):
                    desc = p["description"]
                    if _param_is_load_bearing(pname, desc):
                        cue_sents = [s for s in split_sentences(desc)
                                     if any(rx.search(s) for rx in _CUE_RE.values())]
                        p["description"] = " ".join(cue_sents) or _shorten_first_sentence(desc, 60)
                    elif mode == "aggressive":
                        p.pop("description")
                    else:
                        p["description"] = _shorten_first_sentence(desc, 60)
                props[pname] = p
            out[key] = props
        elif isinstance(value, (dict, list)) and key != "enum":
            out[key] = _compress_schema(value, mode, keep_param_desc)
        else:
            out[key] = value
    return out


def compress_document(doc: Any, mode: str = "safe", threshold: float = 0.45
                      ) -> Tuple[Any, List[ToolReport]]:
    """Return (compressed copy of doc, reports). The input is not modified.

    safe:        critical -> unchanged description; keep-cues -> first sentence + cue
                 sentences; strippable -> shortened first sentence.
    aggressive:  critical -> first sentence + cue sentences; keep-cues -> cue sentences
                 only; strippable -> description removed.
    """
    if mode not in ("safe", "aggressive", "strip-all"):
        raise ValueError("mode must be 'safe', 'aggressive' or 'strip-all'")
    new_doc = copy.deepcopy(doc)
    tools = parse_tools(new_doc)
    reports = analyze(tools, threshold)
    for tool, rep in zip(tools, reports):
        cue_sents = [c.sentence for c in rep.cues]
        desc = tool.description
        if mode == "strip-all":
            new_desc = ""
        elif mode == "safe":
            if rep.level == "critical":
                new_desc = desc
            elif rep.level == "keep-cues":
                new_desc = _keep_sentences(desc, cue_sents, include_first=True)
            else:
                new_desc = _shorten_first_sentence(desc)
        else:
            if rep.level == "critical":
                new_desc = _keep_sentences(desc, cue_sents, include_first=True)
            elif rep.level == "keep-cues":
                new_desc = _keep_sentences(desc, cue_sents, include_first=False) \
                    or _shorten_first_sentence(desc, 60)
            else:
                new_desc = ""
        if new_desc:
            tool.desc_owner["description"] = new_desc
        else:
            tool.desc_owner.pop("description", None)
        if tool.schema_key:
            if mode == "strip-all":
                tool.desc_owner[tool.schema_key] = _strip_all(tool.schema)
            else:
                keep = mode == "safe" and rep.level == "critical"
                tool.desc_owner[tool.schema_key] = _compress_schema(tool.schema, mode, keep)
    return new_doc, reports


def _strip_all(schema: Any) -> Any:
    if isinstance(schema, list):
        return [_strip_all(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    return {k: _strip_all(v) for k, v in schema.items()
            if k not in NOISE_KEYS and k != "description"}


# --------------------------------------------------------------------------------------
# Offline routing check (BM25 over what the model would see)
# --------------------------------------------------------------------------------------


def _tool_document(tool: Tool) -> List[str]:
    parts = [tool.name.replace("_", " "), tool.description]
    for pname, pschema in tool.params.items():
        parts.append(pname.replace("_", " "))
        if isinstance(pschema, dict):
            parts.append(str(pschema.get("description", "")))
            if isinstance(pschema.get("enum"), list):
                parts.extend(str(e) for e in pschema["enum"])
    return tokenize(" ".join(parts))


class BM25Router:
    """A tiny lexical router. A stand-in for a model, not a replacement for one."""

    def __init__(self, tools: List[Tool], k1: float = 1.5, b: float = 0.75):
        self.names = [t.name for t in tools]
        self.docs = [Counter(_tool_document(t)) for t in tools]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avg = (sum(self.lens) / len(self.lens)) if self.lens else 1.0
        self.k1, self.b = k1, b
        n = len(self.docs)
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def rank(self, query: str) -> List[Tuple[str, float]]:
        q = tokenize(query)
        scores = []
        for name, d, ln in zip(self.names, self.docs, self.lens):
            s = 0.0
            for term in q:
                tf = d.get(term, 0)
                if not tf:
                    continue
                denom = tf + self.k1 * (1 - self.b + self.b * ln / (self.avg or 1))
                s += self.idf.get(term, 0.0) * tf * (self.k1 + 1) / denom
            scores.append((name, s))
        scores.sort(key=lambda x: (-x[1], x[0]))
        return scores

    def route(self, query: str) -> str:
        return self.rank(query)[0][0]


def auto_probes(tools: List[Tool]) -> List[Dict[str, str]]:
    """One probe per tool: its original description with the tool's own name words removed,
    so the probe reads like a user request rather than the tool's name."""
    probes = []
    for t in tools:
        name_words = set(tokenize(t.name.replace("_", " ")))
        words = [w for w in tokenize(t.description) if w not in name_words]
        if words:
            probes.append({"query": " ".join(words), "expected": t.name})
    return probes


def routing_check(original_doc: Any, compressed_doc: Any,
                  probes: Optional[List[Dict[str, str]]] = None) -> Dict[str, Any]:
    orig_tools = parse_tools(original_doc)
    comp_tools = parse_tools(compressed_doc)
    probes = probes if probes is not None else auto_probes(orig_tools)
    r_orig, r_comp = BM25Router(orig_tools), BM25Router(comp_tools)
    changed = []
    hits_o = hits_c = 0
    for p in probes:
        o, c = r_orig.route(p["query"]), r_comp.route(p["query"])
        hits_o += o == p["expected"]
        hits_c += c == p["expected"]
        if o == p["expected"] and c != p["expected"]:
            changed.append({"query": p["query"], "expected": p["expected"], "now_routes_to": c})
    n = len(probes) or 1
    return {
        "probes": len(probes),
        "accuracy_before": round(hits_o / n, 3),
        "accuracy_after": round(hits_c / n, 3),
        "regressions": changed,
    }


# --------------------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------------------

LEVEL_ICON = {"critical": "KEEP", "keep-cues": "TRIM", "strippable": "STRIP"}


def summarize(doc: Any, mode: str, threshold: float,
              probes: Optional[List[Dict[str, str]]] = None) -> Dict[str, Any]:
    compressed, reports = compress_document(doc, mode, threshold)
    before, after = estimate_tokens(_tool_list(doc)), estimate_tokens(_tool_list(compressed))
    stripped_doc, _ = compress_document(doc, "strip-all", threshold)
    return {
        "mode": mode,
        "tools": len(reports),
        "tokens_before": before,
        "tokens_after": after,
        "saved_pct": round(100 * (before - after) / before, 1) if before else 0.0,
        "levels": dict(Counter(r.level for r in reports)),
        "routing": routing_check(doc, compressed, probes),
        "routing_if_all_descriptions_stripped": routing_check(doc, stripped_doc, probes),
        "reports": [r.to_dict() for r in reports],
        "_compressed": compressed,
    }


def render_markdown(summary: Dict[str, Any]) -> str:
    lines = []
    lines.append(f"# mcp-loadbearing report ({summary['mode']} mode)\n")
    lines.append(f"- Tools: **{summary['tools']}**")
    lines.append(f"- Estimated tokens: **{summary['tokens_before']} -> {summary['tokens_after']}** "
                 f"({summary['saved_pct']}% saved)")
    lv = summary["levels"]
    lines.append(f"- Load-bearing: {lv.get('critical', 0)} critical, "
                 f"{lv.get('keep-cues', 0)} keep-cues, {lv.get('strippable', 0)} strippable")
    r, rs = summary["routing"], summary["routing_if_all_descriptions_stripped"]
    lines.append(f"- Routing check ({r['probes']} probes, BM25 proxy): "
                 f"{r['accuracy_before']:.0%} -> **{r['accuracy_after']:.0%}** "
                 f"(stripping every description would give {rs['accuracy_after']:.0%})\n")
    lines.append("| Tool | Tokens | Verdict | Nearest look-alike | Why |")
    lines.append("|---|---:|---|---|---|")
    order = {"critical": 0, "keep-cues": 1, "strippable": 2}
    for rep in sorted(summary["reports"], key=lambda x: (order[x["level"]], -x["tokens"])):
        why = "; ".join(rep["reasons"]) or ", ".join(sorted({c["kind"] for c in rep["cues"]})) or "-"
        near = f"{rep['nearest_lookalike']} ({rep['structural_similarity']:.2f})" \
            if rep["nearest_lookalike"] else "-"
        lines.append(f"| `{rep['name']}` | {rep['tokens']} | {LEVEL_ICON[rep['level']]} | "
                     f"{near} | {why} |")
    if r["regressions"]:
        lines.append("\n## Routing regressions after compression\n")
        for reg in r["regressions"]:
            lines.append(f"- expected `{reg['expected']}`, now routes to `{reg['now_routes_to']}`")
    lines.append("\n_Token counts are estimates (JSON chars / 4). The routing check is a "
                 "lexical proxy, not a model; confirm with your own evals._")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def _load_probes(path: Optional[str]) -> Optional[List[Dict[str, str]]]:
    if not path:
        return None
    data = load_document(path)
    if not isinstance(data, list) or not all("query" in p and "expected" in p for p in data):
        raise ValueError("Probes file must be a JSON list of {\"query\": ..., \"expected\": ...}")
    return data


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="mcp-loadbearing",
        description="Find which MCP tool descriptions are load-bearing before compressing them.")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("tools", help="JSON file: tools/list result, {'tools': [...]}, or a list")
        p.add_argument("--mode", choices=["safe", "aggressive"], default="safe")
        p.add_argument("--threshold", type=float, default=0.45,
                       help="structural similarity that counts as a look-alike (default 0.45)")
        p.add_argument("--probes", help="JSON list of {query, expected} routing probes")

    p_an = sub.add_parser("analyze", help="print a report")
    common(p_an)
    p_an.add_argument("--json", action="store_true", help="print JSON instead of Markdown")

    p_co = sub.add_parser("compress", help="write a compressed tool file")
    common(p_co)
    p_co.add_argument("-o", "--output", required=True)
    p_co.add_argument("--report", help="also write the Markdown report here")

    p_ck = sub.add_parser("check", help="CI gate: fail on budget or routing regressions")
    common(p_ck)
    p_ck.add_argument("--budget", type=int, help="max estimated tokens after compression")
    p_ck.add_argument("--min-routing", type=float, default=1.0,
                      help="min ratio of routing accuracy after/before (default 1.0)")

    args = ap.parse_args(argv)
    try:
        doc = load_document(args.tools)
        summary = summarize(doc, args.mode, args.threshold, _load_probes(args.probes))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    compressed = summary.pop("_compressed")
    if args.cmd == "analyze":
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print(render_markdown(summary), end="")
        return 0
    if args.cmd == "compress":
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(compressed, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        if args.report:
            with open(args.report, "w", encoding="utf-8") as fh:
                fh.write(render_markdown(summary))
        print(f"wrote {args.output}: {summary['tokens_before']} -> {summary['tokens_after']} "
              f"est. tokens ({summary['saved_pct']}% saved), routing "
              f"{summary['routing']['accuracy_before']:.0%} -> "
              f"{summary['routing']['accuracy_after']:.0%}")
        return 0

    # check
    failures = []
    if args.budget is not None and summary["tokens_after"] > args.budget:
        failures.append(f"over budget: {summary['tokens_after']} > {args.budget} est. tokens")
    r = summary["routing"]
    if r["accuracy_before"] and r["accuracy_after"] / r["accuracy_before"] < args.min_routing:
        failures.append(f"routing dropped {r['accuracy_before']:.0%} -> {r['accuracy_after']:.0%}")
    for f in failures:
        print(f"FAIL: {f}")
    if not failures:
        print(f"OK: {summary['tokens_after']} est. tokens, routing {r['accuracy_after']:.0%}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
