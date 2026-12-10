import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import mcp_loadbearing as lb  # noqa: E402

HERE = os.path.dirname(__file__)
SAMPLE = os.path.join(HERE, "..", "examples", "sample_tools.json")


def load_sample():
    with open(SAMPLE, encoding="utf-8") as fh:
        return json.load(fh)


def levels(doc):
    return {r.name: r.level for r in lb.analyze(lb.parse_tools(doc))}


def test_parses_mcp_openai_and_jsonrpc_shapes():
    mcp = {"tools": [{"name": "a", "description": "x", "inputSchema": {"type": "object"}}]}
    openai = [{"type": "function", "function": {"name": "a", "description": "x",
                                                  "parameters": {"type": "object"}}}]
    rpc = {"jsonrpc": "2.0", "id": 1, "result": mcp}
    anthropic = [{"name": "a", "description": "x", "input_schema": {"type": "object"}}]
    for doc in (mcp, openai, rpc, anthropic):
        tools = lb.parse_tools(doc)
        assert tools[0].name == "a" and tools[0].schema == {"type": "object"}


def test_safety_and_routing_descriptions_are_critical():
    lv = levels(load_sample())
    assert lv["delete_file"] == "critical"      # destructive + points to move_file
    assert lv["write_file"] == "critical"       # overwrite warning
    assert lv["create_event"] == "critical"     # sends emails
    assert lv["search_issues"] == "critical"    # look-alike + routing hint


def test_marketing_fluff_is_strippable():
    lv = levels(load_sample())
    assert lv["get_weather"] == "strippable"
    assert lv["list_repositories"] == "strippable"


def test_format_cues_are_kept():
    rep = {r.name: r for r in lb.analyze(lb.parse_tools(load_sample()))}
    kinds = {c.kind for c in rep["list_events"].cues}
    assert "format" in kinds


def test_safe_mode_keeps_routing_and_saves_tokens():
    doc = load_sample()
    s = lb.summarize(doc, "safe", 0.45)
    assert s["tokens_after"] < s["tokens_before"]
    assert s["routing"]["accuracy_after"] == s["routing"]["accuracy_before"] == 1.0
    assert s["routing_if_all_descriptions_stripped"]["accuracy_after"] < 1.0


def test_aggressive_saves_more_than_safe():
    doc = load_sample()
    safe = lb.summarize(doc, "safe", 0.45)
    aggr = lb.summarize(doc, "aggressive", 0.45)
    assert aggr["tokens_after"] < safe["tokens_after"]


def test_input_document_is_not_modified():
    doc = load_sample()
    before = json.dumps(doc, sort_keys=True)
    lb.compress_document(doc, "aggressive")
    assert json.dumps(doc, sort_keys=True) == before


def test_critical_description_survives_safe_mode_verbatim():
    doc = load_sample()
    out, _ = lb.compress_document(doc, "safe")
    orig = {t.name: t.description for t in lb.parse_tools(doc)}
    new = {t.name: t.description for t in lb.parse_tools(out)}
    assert new["delete_file"] == orig["delete_file"]


def test_noise_keys_removed_but_enums_kept():
    doc = load_sample()
    out, _ = lb.compress_document(doc, "aggressive")
    tools = {t.name: t for t in lb.parse_tools(out)}
    assert "$schema" not in tools["search_issues"].schema
    assert tools["list_repositories"].params["visibility"]["enum"] == ["all", "public", "private"]


def test_generic_param_description_kept_in_aggressive():
    doc = load_sample()
    out, _ = lb.compress_document(doc, "aggressive")
    tools = {t.name: t for t in lb.parse_tools(out)}
    assert "description" in tools["search_code"].params["q"]          # generic name
    assert "description" not in tools["move_file"].params["destination"] or \
        "Absolute" in tools["move_file"].params["destination"]["description"]


def test_cross_reference_detected():
    tools = lb.parse_tools({"tools": [
        {"name": "fetch_page", "description": "Fetch a page. For PDFs call fetch_pdf."},
        {"name": "fetch_pdf", "description": "Fetch a PDF."},
    ]})
    cues = lb.find_cues(tools[0].description, ["fetch_pdf"])
    assert any(c.kind == "cross-reference" for c in cues)


def test_cli_check_gate(tmp_path, capsys):
    assert lb.main(["check", SAMPLE, "--budget", "100000"]) == 0
    assert lb.main(["check", SAMPLE, "--budget", "10"]) == 1
    out = tmp_path / "slim.json"
    assert lb.main(["compress", SAMPLE, "-o", str(out)]) == 0
    assert lb.parse_tools(json.loads(out.read_text()))


def test_custom_probes(tmp_path):
    probes = tmp_path / "p.json"
    probes.write_text(json.dumps([
        {"query": "find open pull requests waiting for my review", "expected": "search_pull_requests"},
        {"query": "remove the old log file forever", "expected": "delete_file"},
    ]))
    assert lb.main(["analyze", SAMPLE, "--probes", str(probes), "--json"]) == 0


def test_bad_input_returns_error_code(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text('{"nothing": true}')
    assert lb.main(["analyze", str(bad)]) == 2
