"""Describe what each recording contains, read from the derived body (which holds the same data as the stream).

Usage: python harness/features.py <corpus_dir>

Writes
  features.json        per recording: feature tags used to group results (text, reasoning, tool calls, citations, ...)
  requests/<id>.json   per recording: the request settings the harnesses replay with (tools, thinking, ...).
                       Taken from the recorded request when the source kept one (prompt content removed). For the
                       other recordings it is inferred from the response and marked with "$inferred": true.
"""
from __future__ import annotations

import json
import pathlib
import sys

CORPUS = pathlib.Path(sys.argv[1]).resolve()


def non_ascii(s) -> bool:
    return isinstance(s, str) and any(ord(c) > 127 for c in s)


def describe(api: str, body: dict):
    fn: list[str] = []
    feats: set[str] = set()
    texts: list[str] = []
    if api == "anth":
        for b in body.get("content") or []:
            t = b.get("type")
            if t == "text":
                feats.add("text")
                texts.append(b.get("text", ""))
                if b.get("citations"):
                    feats.add("citations")
            elif t in ("thinking", "redacted_thinking"):
                feats.add("reasoning")
            elif t == "tool_use":
                feats.add("tool_call")
                fn.append(b.get("name"))
                texts.append(json.dumps(b.get("input"), ensure_ascii=False))
            elif t in ("server_tool_use", "mcp_tool_use") or (isinstance(t, str) and t.endswith("_tool_result")):
                feats.add("server_tool")
            elif t:
                feats.add("other_block")
        sr = body.get("stop_reason")
        feats.add(f"stop:{sr}")
        u = body.get("usage") or {}
        if (u.get("cache_read_input_tokens") or 0) > 0 or (u.get("cache_creation_input_tokens") or 0) > 0:
            feats.add("cache_tokens")
    elif api == "oai-chat":
        ch = (body.get("choices") or [{}])[0]
        m = ch.get("message") or {}
        if m.get("content"):
            feats.add("text")
            texts.append(m["content"])
        if m.get("refusal"):
            feats.add("refusal")
        if m.get("annotations"):
            feats.add("citations")
        for tc in m.get("tool_calls") or []:
            feats.add("tool_call")
            fn.append((tc.get("function") or {}).get("name"))
            texts.append((tc.get("function") or {}).get("arguments") or "")
        if ch.get("logprobs"):
            feats.add("logprobs")
        feats.add(f"stop:{ch.get('finish_reason')}")
        u = body.get("usage") or {}
        if not u:
            feats.add("no_usage")
        if ((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0) > 0:
            feats.add("cache_tokens")
        if ((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0) > 0:
            feats.add("reasoning_tokens")
    elif api == "oai-resp":
        for item in body.get("output") or []:
            t = item.get("type")
            if t == "message":
                for c in item.get("content") or []:
                    if c.get("type") == "output_text":
                        feats.add("text")
                        texts.append(c.get("text", ""))
                        if c.get("annotations"):
                            feats.add("citations")
                    elif c.get("type") == "refusal":
                        feats.add("refusal")
            elif t == "reasoning":
                feats.add("reasoning")
            elif t == "function_call":
                feats.add("tool_call")
                fn.append(item.get("name"))
                texts.append(item.get("arguments") or "")
            elif t:
                feats.add("server_tool")
        feats.add(f"stop:{body.get('status')}")
        u = body.get("usage") or {}
        if ((u.get("input_tokens_details") or {}).get("cached_tokens") or 0) > 0:
            feats.add("cache_tokens")
        if ((u.get("output_tokens_details") or {}).get("reasoning_tokens") or 0) > 0:
            feats.add("reasoning_tokens")
    elif api == "gem":
        cand = (body.get("candidates") or [{}])[0]
        for p in (cand.get("content") or {}).get("parts") or []:
            if "functionCall" in p:
                feats.add("tool_call")
                fn.append(p["functionCall"].get("name"))
                texts.append(json.dumps(p["functionCall"].get("args"), ensure_ascii=False))
            elif isinstance(p.get("text"), str):
                feats.add("reasoning" if p.get("thought") else "text")
                texts.append(p["text"])
            else:
                feats.add("other_block")
        if cand.get("groundingMetadata") or cand.get("citationMetadata") or cand.get("urlContextMetadata"):
            feats.add("citations")
        feats.add(f"stop:{cand.get('finishReason')}")
        u = body.get("usageMetadata") or {}
        if (u.get("cachedContentTokenCount") or 0) > 0:
            feats.add("cache_tokens")
        if (u.get("thoughtsTokenCount") or 0) > 0:
            feats.add("reasoning_tokens")
    if len([n for n in fn if n]) > 1:
        feats.add("parallel_tool_calls")
    if any(non_ascii(t) for t in texts):
        feats.add("non_ascii")
    return sorted({n for n in fn if n}), sorted(feats)


PROMPT_KEYS = ("messages", "input", "contents", "system", "instructions", "systemInstruction", "prompt")

ANTH_SERVER_TOOLS = {  # server tool name in a response -> declaration, used only when no request was recorded
    "web_search": {"type": "web_search_20250305", "name": "web_search"},
    "web_fetch": {"type": "web_fetch_20250910", "name": "web_fetch"},
    "code_execution": {"type": "code_execution_20250522", "name": "code_execution"},
    "bash_code_execution": {"type": "code_execution_20250825", "name": "code_execution"},
    "text_editor_code_execution": {"type": "code_execution_20250825", "name": "code_execution"},
    "tool_search_tool_regex": {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"},
    "tool_search_tool_bm25": {"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"},
    "advisor": {"type": "advisor_20260301", "name": "advisor", "model": "claude-opus-4-8"},
}
RESP_ITEM_TOOLS = {  # output item type in a response -> declaration, used only when no request was recorded
    "web_search_call": {"type": "web_search"},
    "file_search_call": {"type": "file_search", "vector_store_ids": ["vs_replay"]},
    "code_interpreter_call": {"type": "code_interpreter", "container": {"type": "auto"}},
    "image_generation_call": {"type": "image_generation"},
    "local_shell_call": {"type": "local_shell"},
    "shell_call": {"type": "shell"},
    "apply_patch_call": {"type": "apply_patch"},
    "tool_search_call": {"type": "tool_search"},
    "computer_call": {"type": "computer_use_preview"},
    "program": {"type": "programmatic_tool_calling"},
    "program_output": {"type": "programmatic_tool_calling"},
}
ANY_OBJECT = {"type": "object", "properties": {}, "additionalProperties": True}


def infer_request(api: str, body: dict) -> dict:
    """Request settings that would produce this response: the tools it uses, and thinking when it thinks."""
    req: dict = {"$inferred": True}
    tools: list = []

    def add(t):
        if t not in tools:
            tools.append(t)

    if api == "anth":
        req["max_tokens"] = 4096  # the API requires a value; a small one keeps SDKs on their plain non-streaming path
        for b in body.get("content") or []:
            t = b.get("type")
            if t == "tool_use":
                add({"name": b.get("name"), "description": b.get("name"), "input_schema": ANY_OBJECT})
            elif t == "server_tool_use" and b.get("name") in ANTH_SERVER_TOOLS:
                add(ANTH_SERVER_TOOLS[b["name"]])
            elif t == "mcp_tool_use":
                server = {"type": "url", "name": b.get("server_name") or "replay", "url": "https://example.com/mcp"}
                if server not in req.setdefault("mcp_servers", []):
                    req["mcp_servers"].append(server)
            elif t in ("thinking", "redacted_thinking"):
                req["thinking"] = {"type": "enabled", "budget_tokens": 1024}
        # a code execution declaration of the newer kind replaces the older one when both were inferred
        if ANTH_SERVER_TOOLS["bash_code_execution"] in tools and ANTH_SERVER_TOOLS["code_execution"] in tools:
            tools.remove(ANTH_SERVER_TOOLS["code_execution"])
    elif api == "oai-resp":
        for item in body.get("output") or []:
            t = item.get("type")
            if t == "function_call":
                add({"type": "function", "name": item.get("name"), "description": item.get("name"), "parameters": ANY_OBJECT})
            elif t == "custom_tool_call":
                add({"type": "custom", "name": item.get("name")})
            elif t in ("mcp_call", "mcp_list_tools", "mcp_approval_request"):
                add({"type": "mcp", "server_label": item.get("server_label") or "replay", "server_url": "https://example.com/mcp"})
            elif t in RESP_ITEM_TOOLS:
                add(RESP_ITEM_TOOLS[t])
    elif api == "oai-chat":
        for tc in ((body.get("choices") or [{}])[0].get("message") or {}).get("tool_calls") or []:
            name = (tc.get("function") or {}).get("name")
            add({"type": "function", "function": {"name": name, "description": name, "parameters": ANY_OBJECT}})
    elif api == "gem":
        cand = (body.get("candidates") or [{}])[0]
        decls = []
        for part in (cand.get("content") or {}).get("parts") or []:
            if "functionCall" in part:
                d = {"name": part["functionCall"].get("name"), "description": part["functionCall"].get("name")}
                if d not in decls:
                    decls.append(d)
            if "executableCode" in part or "codeExecutionResult" in part:
                add({"codeExecution": {}})
        if decls:
            tools.insert(0, {"functionDeclarations": decls})
        if cand.get("groundingMetadata"):
            add({"googleSearch": {}})
        if cand.get("urlContextMetadata"):
            add({"urlContext": {}})
    if tools:
        req["tools"] = tools
    return req


def main():
    manifest = json.loads((CORPUS / "manifest.json").read_text())
    features = {}
    out = CORPUS / "requests"
    out.mkdir(exist_ok=True)
    for old in out.glob("*.json"):
        old.unlink()
    for m in manifest:
        body = json.loads((CORPUS / "bodies" / f"{m['id']}.json").read_text(encoding="utf-8"))
        _fn, feats = describe(m["api"], body)
        features[m["id"]] = feats
        recorded = CORPUS / "recorded_requests" / f"{m['id']}.json"
        if recorded.exists():
            req = {k: v for k, v in json.loads(recorded.read_text(encoding="utf-8")).items() if k not in PROMPT_KEYS}
        else:
            req = infer_request(m["api"], body)
        (out / f"{m['id']}.json").write_text(json.dumps(req, ensure_ascii=False) + "\n", encoding="utf-8")
    (CORPUS / "features.json").write_text(json.dumps(features, indent=0, sort_keys=True) + "\n")
    import collections
    for api in ("anth", "oai-chat", "oai-resp", "gem"):
        c = collections.Counter(f for m in manifest if m["api"] == api for f in features[m["id"]])
        n = sum(1 for m in manifest if m["api"] == api)
        print(api, n, dict(c.most_common()))


if __name__ == "__main__":
    main()
