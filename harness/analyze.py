"""Turn the raw results into the numbers and tables the paper reports.

Usage: python harness/analyze.py <corpus_dir> <results_dir> <tables_dir>

Reads the corpus manifest, results/core/<sdk>.json (from core_compare.py), results/usage_conventions.json, the
raw result files and the replay server's request log. Writes results/summary.json and one LaTeX table body per
table into <tables_dir>. Every number in the paper comes from summary.json.
"""
from __future__ import annotations

import collections
import json
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from project import CORE, FIELDS  # noqa: E402

CORPUS, RESULTS, TABLES = (pathlib.Path(p).resolve() for p in sys.argv[1:4])
APIS = ["oai-chat", "oai-resp", "anth", "gem"]
API_NAME = {"oai-chat": "OpenAI Chat Completions", "oai-resp": "OpenAI Responses", "anth": "Anthropic Messages", "gem": "Gemini"}
API_SHORT = {"oai-chat": "Chat", "oai-resp": "Responses", "anth": "Anthropic", "gem": "Gemini"}
SDKS = [s for s in CORE if (RESULTS / "raw" / s).is_dir()]
SDK_NAME = {"aisdk": "Vercel AI SDK", "litellm": "LiteLLM", "langchain": "LangChain", "pydanticai": "Pydantic AI"}
VARIANTS = ["whole", "bytes", "utf8", "crlf", "comment", "nospace"]
VARIANT_MACRO = {"whole": "Whole", "bytes": "Bytes", "utf8": "Utf", "crlf": "Crlf", "comment": "Comment", "nospace": "Nospace"}


def corpus_summary(manifest):
    excluded = json.loads((CORPUS / "excluded.json").read_text())
    features = json.loads((CORPUS / "features.json").read_text())
    by_api = {}
    for api in APIS:
        ms = [m for m in manifest if m["api"] == api]
        feats = collections.Counter(f for m in ms for f in features[m["id"]])
        by_api[api] = {
            "streams": len(ms),
            "by_repo": dict(collections.Counter(m["repo"] for m in ms).most_common()),
            "models": len({m["model"] for m in ms}),
            "request_recorded": sum(1 for m in ms if m.get("request_recorded")),
            "ambiguous_body": sum(1 for m in ms if m.get("ambiguous_body")),
            "events": sum(m["events"] for m in ms),
            "bytes": sum(m["bytes"] for m in ms),
            "features": {k: feats.get(k, 0) for k in ("text", "reasoning", "tool_call", "parallel_tool_calls", "server_tool",
                                                     "citations", "refusal", "non_ascii", "cache_tokens", "reasoning_tokens")},
        }
    reasons = collections.Counter()
    for e in excluded:
        reasons[e["reason"].split(" of ")[0] if e["reason"].startswith("duplicate") else e["reason"]] += 1
    return {"total": len(manifest), "by_api": by_api, "repos": dict(collections.Counter(m["repo"] for m in manifest).most_common()),
            "candidates": len(manifest) + len(excluded), "excluded": dict(reasons.most_common()),
            "ambiguous": {m["id"]: m["ambiguous_body"] for m in manifest if m.get("ambiguous_body")}}


def run_summary(manifest):
    api_of = {m["id"]: m["api"] for m in manifest}
    out = {}
    for sdk in SDKS:
        n = collections.Counter()
        errors = collections.Counter()
        undeclared = collections.Counter()
        for f in (RESULTS / "raw" / sdk).glob("*.json"):
            if f.name.startswith("_"):
                continue
            d = json.loads(f.read_text(encoding="utf-8"))
            key = "json" if d["mode"] == "json" else ("stream" if d["variant"] in ("event", "again") else "stream_variant")
            n[key] += 1
            if "error" in d and d["variant"] == "event":
                errors[f"{api_of[d['id']]} {d['mode']} {d['error'].get('name')}"] += 1
            if d["variant"] == "event" and d["mode"] == "json":
                for u in d.get("undeclared") or []:
                    undeclared[f"{api_of[d['id']]} {u}"] += 1
        out[sdk] = {"runs": dict(n), "total": sum(n.values()), "errors_baseline": dict(errors.most_common()),
                    "undeclared": dict(undeclared.most_common())}
    return out


def request_audit():
    """From the server log: did the non-streamed call really ask for JSON, and the streamed call for a stream?"""
    out = {sdk: {api: collections.Counter() for api in APIS} for sdk in SDKS}
    log = RESULTS / "logs" / "requests.jsonl"
    if not log.exists():
        return {}
    for line in log.read_text().splitlines():
        e = json.loads(line)
        sdk, _, mode = (e.get("tag") or "").partition(":")
        if sdk not in out or e.get("api") not in APIS or e.get("status") != 200 or e.get("variant") != "event":
            continue
        want = mode == "stream"
        out[sdk][e["api"]]["as_asked" if e["stream"] == want else ("json_call_streamed" if e["stream"] else "stream_call_not_streamed")] += 1
    return {sdk: {api: dict(c) for api, c in apis.items()} for sdk, apis in out.items()}


def relation_tables():
    out = {}
    for sdk in SDKS:
        core = json.loads((RESULTS / os.environ.get("CORE_OUT", "core") / f"{sdk}.json").read_text())
        out[sdk] = {}
        for name, rel in core.items():
            cells = {}
            for api in APIS:
                t = rel["table"][api]
                cells[api] = {"compared": t["any"].get("compared", 0), "differ": t["any"].get("differ", 0),
                              "fields": {f: t[f].get("differ", 0) for f in FIELDS if t[f].get("differ", 0)},
                              "random_both": {f: t[f].get("random_both", 0) for f in FIELDS if t[f].get("random_both", 0)}}
            out[sdk][name] = cells
    return out


def both_failed():
    """Recordings left out of a relation because the SDK raised on both sides."""
    out = {}
    for sdk in SDKS:
        core = json.loads((RESULTS / os.environ.get("CORE_OUT", "core") / f"{sdk}.json").read_text())
        out[sdk] = {name: {api: rel["table"][api]["any"].get("both_failed", 0) for api in APIS} for name, rel in core.items()}
    return out


def cross_sdk(manifest):
    """Do the SDKs give the same text and the same tool calls for the same non-streamed body?"""
    out = {api: {f: collections.Counter() for f in ("text", "tool_calls", "reasoning")} for api in APIS}
    odd = {api: collections.Counter() for api in APIS}
    causes = collections.Counter()

    def text_cause(m):
        """What the body contains that explains a text disagreement."""
        body = json.loads((CORPUS / "bodies" / f"{m['id']}.json").read_text(encoding="utf-8"))
        if m["api"] == "anth" and any(b.get("type") == "compaction" for b in body.get("content") or []):
            return "compaction"
        if m["api"] == "oai-chat" and body["choices"][0]["message"].get("refusal"):
            return "refusal"
        if m["api"] == "oai-resp" and any(c.get("type") == "refusal" for it in body.get("output") or [] if it.get("type") == "message" for c in it.get("content") or []):
            return "refusal"
        if m["api"] == "gem" and any(isinstance(p.get("text"), str) and p["text"].endswith("\n") for p in body["candidates"][0]["content"]["parts"]):
            return "trailing_newline"
        return "other"
    for m in manifest:
        views = {}
        for sdk in SDKS:
            f = RESULTS / "raw" / sdk / f"{m['id']}.json.event.json"
            if f.exists():
                v = CORE[sdk](json.loads(f.read_text(encoding="utf-8")))
                if v["error"] is None and v["text"] is not None:
                    views[sdk] = v
        if len(views) < len(SDKS):
            out[m["api"]]["text"]["not_all_returned"] += 1
            continue
        for field in ("text", "tool_calls", "reasoning"):
            values = [json.dumps(views[s][field], sort_keys=True, ensure_ascii=False) for s in SDKS]
            if len(set(values)) == 1:
                out[m["api"]][field]["all_agree"] += 1
            else:
                out[m["api"]][field]["disagree"] += 1
                if field == "text":
                    causes[text_cause(m)] += 1
                counts = collections.Counter(values)
                if field != "reasoning" and len(counts) == 2 and min(counts.values()) == 1:
                    loner = SDKS[values.index(min(counts, key=counts.get))]
                    odd[m["api"]][f"{field}:{loner}"] += 1
    result = {api: {**{f: dict(c) for f, c in fields.items()}, "odd_one_out": dict(odd[api])} for api, fields in out.items()}
    result["text_disagreement_causes"] = dict(causes)
    return result


def fmt(n):
    return f"{n:,}".replace(",", "{,}") if isinstance(n, int) else str(n)


def numbers(summary, manifest):
    """Every count the paper states in prose, by macro name (\\n<Name>)."""
    c, d, rel = summary["corpus"], summary["derive_report"], summary["relations"]
    by = c["by_api"]
    n = {
        "Repos": len(c["repos"]), "Candidates": c["candidates"], "Streams": c["total"],
        "ReqRecorded": sum(by[a]["request_recorded"] for a in APIS),
        "ReqInferred": c["total"] - sum(by[a]["request_recorded"] for a in APIS),
        "Models": len({m["model"] for m in manifest}),
        "Anth": by["anth"]["streams"], "Chat": by["oai-chat"]["streams"], "Resp": by["oai-resp"]["streams"], "Gem": by["gem"]["streams"],
        "ChatReset": d.get("official_chat_usage_reset", 0),
        "ChatAgree": d["agree"].get("oai-chat", 0) - d.get("official_chat_usage_reset", 0),
        "AnthAgree": d["agree"].get("anth", 0),
        "RespInconsistent": d.get("responses_self_inconsistent", 0), "RespOpaque": d.get("responses_opaque_only", 0),
        "GemAmbiguous": d.get("gemini_notes", 0), "AnthStale": d.get("anthropic_stale_cache_breakdown", 0),
        "ModeEligible": c["total"] - len(c["ambiguous"]),
        "Events": sum(by[a]["events"] for a in APIS),
        "Sdks": len(SDKS), "Variants": len(VARIANTS),
        "RunsTotal": sum(r["total"] for r in summary["runs"].values()),
    }
    short = {"aisdk": "Ai", "litellm": "Lite", "langchain": "Lang", "pydanticai": "Pyd"}
    api_short = {"oai-chat": "Chat", "oai-resp": "Resp", "anth": "Anth", "gem": "Gem"}
    for sdk in SDKS:
        mode = rel[sdk]["mode"]
        n[f"Mode{short[sdk]}Differ"] = sum(mode[a]["differ"] for a in APIS)
        n[f"Mode{short[sdk]}Compared"] = sum(mode[a]["compared"] for a in APIS)
        for a in APIS:
            n[f"Mode{short[sdk]}{api_short[a]}"] = mode[a]["differ"]
        n[f"Runs{short[sdk]}"] = summary["runs"][sdk]["total"]
        for v in VARIANTS:
            if v in rel[sdk]:
                n[f"T{short[sdk]}{VARIANT_MACRO[v]}"] = sum(rel[sdk][v][a]["differ"] for a in APIS)
                n[f"T{short[sdk]}{VARIANT_MACRO[v]}Gem"] = rel[sdk][v]["gem"]["differ"]
        n[f"TransportRuns{short[sdk]}"] = summary["runs"][sdk]["runs"].get("stream_variant", 0)
    for sdk in SDKS:
        n[f"Mode{short[sdk]}Pct"] = f"{100 * n[f'Mode{short[sdk]}Differ'] / n[f'Mode{short[sdk]}Compared']:.1f}"
    n["ModeDifferAll"] = sum(n[f"Mode{short[s]}Differ"] for s in SDKS)
    n["ModeComparedAll"] = sum(n[f"Mode{short[s]}Compared"] for s in SDKS)
    n["TransportRunsAll"] = sum(n[f"TransportRuns{short[s]}"] for s in SDKS)
    n["ModePctAll"] = f"{100 * n['ModeDifferAll'] / n['ModeComparedAll']:.1f}"
    n["TransportViolAll"] = sum(sum(rel[s][v][a]["differ"] for a in APIS) for s in SDKS for v in VARIANTS if v in rel[s])
    f = summary["findings"]
    per = f["per_finding"]
    n["ViolSdk"] = f["mode_recordings_by_class"].get("sdk", 0) + f["mode_recordings_by_class"].get("upstream", 0)
    n["ViolHarness"] = f["mode_recordings_by_class"].get("harness", 0)
    n["ViolOracle"] = f["mode_recordings_by_class"].get("oracle", 0)
    n["FindMode"] = len(f["mode_causes"])
    transport_causes = {"google-genai" if x["class"] == "upstream" else fid for fid, x in per.items()
                        if "mode" not in x["relation"] and "note" not in x["relation"] and x["class"] in ("sdk", "upstream")}
    n["FindTransport"] = len(transport_causes)
    n["FindAll"] = n["FindMode"] + n["FindTransport"]
    n["LcTwo"], n["LcThree"], n["LcFour"], n["LcEight"] = per["LC-2"]["n"], per["LC-3"]["n"], per["LC-4"]["n"], per["LC-8"]["n"]
    n["LlTwo"], n["LlEleven"], n["PaTwo"] = per["LL-2"]["n"], per["LL-11"]["n"], per["PA-2"]["n"]
    n["ViolRig"] = n["ViolHarness"] + n["ViolOracle"]
    n["LangUsageTwo"] = per["LC-2"]["n"] + per["LC-3"]["n"]
    excluded = c["excluded"]
    n["ExclCodex"] = excluded.get("ChatGPT Codex backend, not the public API", 0)
    n["ExclDuplicate"] = excluded.get("duplicate", 0)
    n["ExclNotApi"] = excluded.get("not one of the four wire APIs", 0)
    n["ExclOther"] = sum(excluded.values()) - n["ExclCodex"] - n["ExclDuplicate"] - n["ExclNotApi"]
    assert sum(excluded.values()) == c["candidates"] - c["total"]
    for sdk in SDKS:
        n[f"BothFailed{short[sdk]}"] = sum(summary["both_failed"][sdk]["mode"].values())
        n[f"Undeclared{short[sdk]}"] = sum(summary["runs"][sdk]["undeclared"].values())
        n[f"TransportCompared{short[sdk]}"] = sum(rel[sdk]["whole"][a]["compared"] for a in APIS)
    n["TransportComparedAll"] = sum(sum(rel[s][v][a]["compared"] for a in APIS) for s in SDKS for v in VARIANTS)
    att = f["mode_attributed"]
    for sdk in SDKS:
        a = sum(att[sdk][api]["sdk"] for api in APIS)
        n[f"Mode{short[sdk]}Sdk"] = a
        n[f"Mode{short[sdk]}SdkPct"] = f"{100 * a / int(str(n[f'Mode{short[sdk]}Compared']).replace(',', '')):.1f}"
        assert sum(sum(att[sdk][api].values()) for api in APIS) == n[f"Mode{short[sdk]}Differ"], sdk
    n["ModeSdkAll"] = sum(n[f"Mode{short[s]}Sdk"] for s in SDKS)
    n["ModeSdkPctAll"] = f"{100 * n['ModeSdkAll'] / n['ModeComparedAll']:.1f}"
    assert n["ModeSdkAll"] == n["ViolSdk"] and n["ViolSdk"] + n["ViolHarness"] + n["ViolOracle"] == n["ModeDifferAll"]
    ref = summary["refusals"]
    n["RefusalChat"] = sum(ref["oai-chat"]["aisdk"]["json"].values())
    n["RefusalResp"] = sum(ref["oai-resp"]["aisdk"]["json"].values())
    conv = summary["usage_conventions"]
    anth = {conv[f"{s} anth"]["input"].get("input + cache_read + cache_write", 0) for s in SDKS}
    gem = {conv[f"{s} gem"]["output"].get("candidates + thoughts", 0) for s in SDKS}
    assert len(anth) == 1 and len(gem) == 1, (anth, gem)
    assert all(set(conv[f"{s} anth"]["input"]) <= {"input + cache_read + cache_write", "input + cache_read | input + cache_read + cache_write"} for s in SDKS)
    assert all(set(conv[f"{s} gem"]["output"]) == {"candidates + thoughts"} for s in SDKS)
    n["ConvAnth"], n["ConvGem"] = anth.pop(), gem.pop()
    cross = summary["cross_sdk"]
    n["CrossTextAgree"] = sum(cross[a]["text"].get("all_agree", 0) for a in APIS)
    n["CrossTextDisagree"] = sum(cross[a]["text"].get("disagree", 0) for a in APIS)
    n["CrossTextCompared"] = n["CrossTextAgree"] + n["CrossTextDisagree"]
    causes = cross["text_disagreement_causes"]
    assert set(causes) <= {"refusal", "compaction", "trailing_newline"}, causes
    n["CrossRefusal"], n["CrossCompaction"], n["CrossNewline"] = causes.get("refusal", 0), causes.get("compaction", 0), causes.get("trailing_newline", 0)
    n["CrossToolsDisagree"] = sum(cross[a]["tool_calls"].get("disagree", 0) for a in APIS)
    assert sum(cross[a]["tool_calls"].get("disagree", 0) for a in APIS if a != "oai-resp") == 0
    return {k: fmt(v) for k, v in n.items()}


def refusal_table(manifest):
    """Where does an OpenAI refusal end up in each SDK, per delivery mode?"""
    features = json.loads((CORPUS / "features.json").read_text())

    def wire_refusal(api, body):
        if api == "oai-chat":
            return body["choices"][0]["message"].get("refusal") or ""
        return "".join(c.get("refusal", "") for item in body.get("output") or [] if item.get("type") == "message"
                       for c in item.get("content") or [] if c.get("type") == "refusal")

    out = {}
    for m in manifest:
        if m["api"] not in ("oai-chat", "oai-resp") or "refusal" not in features[m["id"]] or m.get("ambiguous_body"):
            continue
        want = wire_refusal(m["api"], json.loads((CORPUS / "bodies" / f"{m['id']}.json").read_text(encoding="utf-8")))
        for sdk in SDKS:
            for mode in ("json", "stream"):
                doc = json.loads((RESULTS / "raw" / sdk / f"{m['id']}.{mode}.event.json").read_text(encoding="utf-8"))
                view = CORE[sdk](doc)
                if view["error"]:
                    where = "raises"
                elif view["refusal"] and want in view["refusal"]:
                    where = "field"
                elif want and want in (view["text"] or ""):
                    where = "text"
                elif want and want in json.dumps(doc.get("result", {}), ensure_ascii=False):
                    where = "elsewhere"
                else:
                    where = "lost"
                cell = out.setdefault(m["api"], {}).setdefault(sdk, {}).setdefault(mode, collections.Counter())
                cell[where] += 1
    return {api: {sdk: {mode: dict(c) for mode, c in modes.items()} for sdk, modes in sdks.items()} for api, sdks in out.items()}


def load_findings():
    """Findings per SDK, with the verifier's class when a verified file exists."""
    out = {}
    for sdk in SDKS:
        f = RESULTS / "findings" / f"{sdk}.json"
        if not f.exists():
            continue
        items = json.loads(f.read_text(encoding="utf-8"))
        v = RESULTS / "findings" / f"{sdk}.verified.json"
        verified = {x["id"]: x for x in json.loads(v.read_text(encoding="utf-8"))} if v.exists() else {}
        for it in items:
            ver = verified.get(it["id"])
            if ver:
                it["verdict"] = ver.get("verdict")
                it["class"] = ver.get("class") or it["class"]
        out[sdk] = items
    return out


def findings_summary(findings):
    by_class = collections.Counter()
    mode_causes = set()
    per = {}
    for sdk, items in findings.items():
        for it in items:
            rel = it["relation"] if isinstance(it["relation"], list) else [it["relation"]]
            if "mode" in rel:
                by_class[it["class"]] += it["n"]
                if it["class"] in ("sdk", "upstream"):
                    mode_causes.add(it["id"])
            per[it["id"]] = {"sdk": sdk, "n": it["n"], "class": it["class"], "relation": rel, "verdict": it.get("verdict")}
    api_of = {m["id"]: m["api"] for m in json.loads((CORPUS / "manifest.json").read_text())}
    attributed = {sdk: {api: {"sdk": 0, "harness": 0, "oracle": 0} for api in APIS} for sdk in findings}
    for sdk, items in findings.items():
        for it in items:
            rel = it["relation"] if isinstance(it["relation"], list) else [it["relation"]]
            if "mode" not in rel:
                continue
            bucket = "sdk" if it["class"] in ("sdk", "upstream") else it["class"]
            for rid in it["recordings"]:
                attributed[sdk][api_of[rid]][bucket] += 1
    return {"mode_recordings_by_class": dict(by_class), "mode_causes": sorted(mode_causes), "per_finding": per,
            "mode_attributed": attributed}


def tex(name, lines):
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / f"{name}.tex").write_text("\n".join(lines) + "\n")


def main():
    manifest = json.loads((CORPUS / "manifest.json").read_text())
    summary = {
        "corpus": corpus_summary(manifest),
        "runs": run_summary(manifest),
        "request_audit": request_audit(),
        "relations": relation_tables(),
        "cross_sdk": cross_sdk(manifest),
        "refusals": refusal_table(manifest),
        "findings": findings_summary(load_findings()),
        "both_failed": both_failed(),
        "usage_conventions": json.loads((RESULTS / "usage_conventions.json").read_text()) if (RESULTS / "usage_conventions.json").exists() else {},
        "derive_report": {k: (v if k == "agree" else len(v) if isinstance(v, (list, dict)) else v)
                          for k, v in json.loads((CORPUS / "derive_report.json").read_text()).items()},
    }
    summary["numbers"] = numbers(summary, manifest)
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES.parent / "numbers.tex").write_text(
        "% generated by harness/analyze.py; do not edit\n"
        + "".join(f"\\newcommand{{\\n{k}}}{{{v}}}\n" for k, v in sorted(summary["numbers"].items())))

    c = summary["corpus"]
    # Table: sources
    form = {"vercel/ai": "fixtures"}
    tex("sources", [f"\\texttt{{{repo.replace('open-telemetry/opentelemetry-python-contrib', 'open-telemetry/...-python-contrib')}}} & {n} & {form.get(repo, 'cassettes')} \\\\" for repo, n in c["repos"].items()])
    # Table: corpus
    rows = []
    for api in APIS:
        a = c["by_api"][api]
        f = a["features"]
        rows.append(f"{API_NAME[api]} & {a['streams']} & {a['models']} & {f['text']} & {f['reasoning']} & {f['tool_call']} & {f['server_tool']} & {f['citations']} \\\\")
    tot = {k: sum(c["by_api"][api]["features"][k] for api in APIS) for k in ("text", "reasoning", "tool_call", "server_tool", "citations")}
    rows.append("\\midrule")
    rows.append(f"Total & {c['total']} &  & {tot['text']} & {tot['reasoning']} & {tot['tool_call']} & {tot['server_tool']} & {tot['citations']} \\\\")
    tex("corpus", rows)

    # Table: mode relation, core view. Cells: differing recordings attributed to the SDK / recordings compared.
    rel = summary["relations"]
    att = summary["findings"]["mode_attributed"]
    rows = []
    for sdk in SDKS:
        cells = []
        a_all = h_all = n_all = 0
        for api in APIS:
            x = rel[sdk]["mode"][api]
            assert sum(att[sdk][api].values()) == x["differ"], (sdk, api)
            cells.append(f"{att[sdk][api]['sdk']}/{x['compared']}")
            a_all += att[sdk][api]["sdk"]
            h_all += att[sdk][api]["harness"] + att[sdk][api]["oracle"]
            n_all += x["compared"]
        rows.append(f"{SDK_NAME[sdk]} & " + " & ".join(cells) + f" & {a_all}/{n_all} & {100 * a_all / n_all:.1f}\\% & {h_all} \\\\")
    tex("mode", rows)

    # Table: findings
    text = json.loads((TABLES.parent / "findings_text.json").read_text(encoding="utf-8"))
    per = summary["findings"]["per_finding"]
    rows, last = [], None
    for fid in text["_order"]:
        group = "GG" if fid == "LC-1" else fid.split("-")[0]
        if group != last:
            if last is not None:
                rows.append("\\addlinespace")
            rows.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{text['_groups'][group]}}}}} \\\\")
            last = group
        api, what = text[fid]
        assert per[fid]["class"] in ("sdk", "upstream"), (fid, per[fid])
        rows.append(f"{'GG-1' if fid == 'LC-1' else fid} & {api} & {per[fid]['n']} & {what} \\\\")
    tex("findings", rows)
    listed = set(text["_order"])
    for fid, x in per.items():
        if x["class"] in ("sdk", "upstream") and fid not in listed and fid != "PA-1":
            raise SystemExit(f"finding {fid} is not in the paper table")

    # Table: where a refusal ends up
    rows = []
    for sdk in SDKS:
        cells = []
        for api in ("oai-chat", "oai-resp"):
            for mode in ("json", "stream"):
                cell = summary["refusals"].get(api, {}).get(sdk, {}).get(mode, {})
                cells.append(", ".join(k for k, _ in sorted(cell.items(), key=lambda kv: -kv[1])) or "--")
        rows.append(f"{SDK_NAME[sdk]} & " + " & ".join(cells) + " \\\\")
    tex("refusals", rows)

    # Table: transport relation
    rows = []
    for sdk in SDKS:
        cells = []
        for v in VARIANTS:
            if v not in rel[sdk]:
                cells.append("--")
                continue
            d = sum(rel[sdk][v][api]["differ"] for api in APIS)
            cells.append(str(d))
        n = sum(rel[sdk][VARIANTS[0]][api]["compared"] for api in APIS) if VARIANTS[0] in rel[sdk] else 0
        rows.append(f"{SDK_NAME[sdk]} & {n} & " + " & ".join(cells) + " \\\\")
    tex("transport", rows)

    print(json.dumps({"corpus_total": c["total"], "sdks": SDKS,
                      "mode": {s: {a: f"{rel[s]['mode'][a]['differ']}/{rel[s]['mode'][a]['compared']}" for a in APIS} for s in SDKS},
                      "transport": {s: {v: sum(rel[s][v][a]["differ"] for a in APIS) for v in VARIANTS if v in rel[s]} for s in SDKS},
                      "audit": summary["request_audit"]}, indent=1))


if __name__ == "__main__":
    main()
