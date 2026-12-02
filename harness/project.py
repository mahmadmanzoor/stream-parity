"""The core view: the part of a result that every SDK exposes and that an application acts on.

  text         the answer text, all text segments joined in order
  reasoning    the reasoning / thinking text the SDK exposes, joined in order
  tool_calls   client-side function calls as [name, arguments]; arguments parsed when they are a JSON string
  tool_ids     the ids of those calls, in order
  server_tools provider-executed tool calls as [name], in order
  citations    how many citation / source / annotation entries the result carries
  refusal      the refusal text, where the SDK has a place for it apart from the answer text
  media        how many generated files or images the result carries (distinct payload strings over 10,000 characters)
  finish       the SDK's own finish reason value
  usage        input, output, total, cache_read, cache_write, reasoning token counts (None where the SDK has no field)
  error        name of the exception when the call raised or the stream reported an error

Each `core_<sdk>` function reads the documented result object of that SDK and nothing else.
"""
from __future__ import annotations

import json


def _args(x):
    """Tool arguments as data. Some SDKs keep the raw JSON string in one mode and a dict in the other."""
    if isinstance(x, str):
        try:
            return json.loads(x) if x.strip() else {}
        except json.JSONDecodeError:
            return {"$unparsed": x}
    return x


def _num(x):
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def _empty(error=None):
    return {"text": None, "reasoning": None, "tool_calls": None, "tool_ids": None, "server_tools": None,
            "citations": None, "refusal": None, "media": None, "finish": None, "usage": None, "error": error}


def _media(result, *skip):
    """Generated files and images come back as long encoded strings; count the distinct ones."""
    seen = set()

    def walk(v):
        if isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)
        elif isinstance(v, str) and len(v) > 10000 and v not in skip:
            seen.add(v[-200:] + str(len(v) // 64))  # the same image may appear once raw and once as a data URL
    walk(result)
    return len(seen)


def _refusals(*values):
    """Join the refusal strings found, dropping repeats of the same text."""
    out = []
    for v in values:
        if isinstance(v, str) and v and v not in out:
            out.append(v)
    return "".join(out) or None


def _raised(doc):
    if "error" in doc:
        return doc["error"].get("name") or "Error"
    return None


# ---------------------------------------------------------------- Vercel AI SDK (generateText / streamText result)

def core_aisdk(doc):
    if _raised(doc):
        return _empty(_raised(doc))
    r = doc["result"]
    calls = r.get("toolCalls") or []
    client = [c for c in calls if not c.get("providerExecuted")]
    u = r.get("usage") or {}
    ind, outd = u.get("inputTokenDetails") or {}, u.get("outputTokenDetails") or {}
    err = None
    if "streamError" in doc:
        se = doc["streamError"]
        err = se.get("$error") if isinstance(se, dict) else "StreamError"
    return {
        "text": r.get("text") or "",
        "reasoning": r.get("reasoningText") or "",
        "tool_calls": [[c.get("toolName"), _args(c.get("input"))] for c in client],
        "tool_ids": [c.get("toolCallId") for c in client],
        "server_tools": [c.get("toolName") for c in calls if c.get("providerExecuted")],
        "citations": len(r.get("sources") or []),
        "refusal": None,  # the SDK has no separate place for a refusal; it is part of the text
        "media": len(r.get("files") or []),
        "finish": r.get("finishReason"),
        "usage": {"input": _num(u.get("inputTokens")), "output": _num(u.get("outputTokens")), "total": _num(u.get("totalTokens")),
                  "cache_read": _num(ind.get("cacheReadTokens")), "cache_write": _num(ind.get("cacheWriteTokens")),
                  "reasoning": _num(outd.get("reasoningTokens"))},
        "error": err,
    }


# ---------------------------------------------------------------- LiteLLM (ModelResponse)

def core_litellm(doc):
    if _raised(doc):
        return _empty(_raised(doc))
    r = doc["result"]
    choice = (r.get("choices") or [{}])[0]
    m = choice.get("message") or {}
    calls = m.get("tool_calls") or []
    u = r.get("usage") or {}
    pd, cd = u.get("prompt_tokens_details") or {}, u.get("completion_tokens_details") or {}
    psf = m.get("provider_specific_fields") or {}
    cites = len(m.get("annotations") or []) + sum(len(c or []) for c in (psf.get("citations") or []) if isinstance(c, list))
    cache_read = pd.get("cached_tokens") if pd.get("cached_tokens") is not None else u.get("cache_read_input_tokens")
    cache_write = u.get("cache_creation_input_tokens") if u.get("cache_creation_input_tokens") is not None else pd.get("cache_creation_tokens")
    return {
        "text": m.get("content") or "",
        "reasoning": m.get("reasoning_content") or "",
        "tool_calls": [[(c.get("function") or {}).get("name"), _args((c.get("function") or {}).get("arguments"))] for c in calls],
        "tool_ids": [c.get("id") for c in calls],
        "server_tools": [],  # the chat-completions shape has no separate slot for provider-executed calls
        "citations": cites,
        "refusal": _refusals(m.get("refusal"), psf.get("refusal")),
        "media": _media(m, m.get("content"), m.get("reasoning_content")),
        "finish": choice.get("finish_reason"),
        "usage": {"input": _num(u.get("prompt_tokens")), "output": _num(u.get("completion_tokens")), "total": _num(u.get("total_tokens")),
                  "cache_read": _num(cache_read), "cache_write": _num(cache_write), "reasoning": _num(cd.get("reasoning_tokens"))},
        "error": None,
    }


# ---------------------------------------------------------------- LangChain (AIMessage)

def core_langchain(doc):
    if _raised(doc):
        return _empty(_raised(doc))
    r = doc["result"]
    content = r.get("content")
    if isinstance(content, str):
        text = content
    else:
        text = "".join(c if isinstance(c, str) else (c.get("text") or "") if isinstance(c, dict) and c.get("type") == "text" else ""
                       for c in content or [])
    blocks = r.get("content_blocks") if isinstance(r.get("content_blocks"), list) else []
    reasoning = "".join(b.get("reasoning") or "" for b in blocks if isinstance(b, dict) and b.get("type") == "reasoning")
    cites = sum(len(b.get("annotations") or []) for b in blocks if isinstance(b, dict) and b.get("type") == "text")
    calls = r.get("tool_calls") or []
    u = r.get("usage_metadata") or {}
    ind, outd = u.get("input_token_details") or {}, u.get("output_token_details") or {}
    rm = r.get("response_metadata") or {}
    finish = rm.get("finish_reason") or rm.get("stop_reason") or rm.get("status")
    return {
        "text": text,
        "reasoning": reasoning,
        "tool_calls": [[c.get("name"), _args(c.get("args"))] for c in calls],
        "tool_ids": [c.get("id") for c in calls],
        "server_tools": [b.get("name") for b in blocks if isinstance(b, dict) and b.get("type") == "server_tool_call"],
        "citations": cites,
        "refusal": _refusals((r.get("additional_kwargs") or {}).get("refusal"),
                             *[b.get("refusal") for b in (content if isinstance(content, list) else []) if isinstance(b, dict)],
                             *[b.get("refusal") for b in blocks if isinstance(b, dict)]),
        "media": _media(blocks, text, reasoning),
        "finish": finish,
        "usage": {"input": _num(u.get("input_tokens")), "output": _num(u.get("output_tokens")), "total": _num(u.get("total_tokens")),
                  "cache_read": _num(ind.get("cache_read")), "cache_write": _num(ind.get("cache_creation")),
                  "reasoning": _num(outd.get("reasoning"))},
        "error": None,
        "invalid_tool_calls": len(r.get("invalid_tool_calls") or []),
    }


# ---------------------------------------------------------------- Pydantic AI (ModelResponse)

def core_pydanticai(doc):
    if _raised(doc):
        return _empty(_raised(doc))
    r = doc["result"]
    parts = r.get("parts") or []
    kind = lambda p: p.get("part_kind")  # noqa: E731
    cites = 0
    for p in parts:
        if kind(p) == "text":
            cites += len(p.get("citations") or []) + len(((p.get("provider_details") or {}).get("citations")) or [])
    u = r.get("usage") or {}
    reasoning_tokens = u.get("output_reasoning_tokens")
    if reasoning_tokens is None:
        reasoning_tokens = (u.get("details") or {}).get("reasoning_tokens")
    inp, out = _num(u.get("input_tokens")), _num(u.get("output_tokens"))
    return {
        "text": "".join(p.get("content") or "" for p in parts if kind(p) == "text"),
        "reasoning": "".join(p.get("content") or "" for p in parts if kind(p) == "thinking"),
        "tool_calls": [[p.get("tool_name"), _args(p.get("args"))] for p in parts if kind(p) == "tool-call"],
        "tool_ids": [p.get("tool_call_id") for p in parts if kind(p) == "tool-call"],
        "server_tools": [p.get("tool_name") for p in parts if kind(p) == "builtin-tool-call"],
        "citations": cites,
        "refusal": _refusals((r.get("provider_details") or {}).get("refusal")),
        "media": sum(1 for p in parts if kind(p) == "file"),
        "finish": r.get("finish_reason"),
        "usage": {"input": inp, "output": out, "total": (inp + out) if inp is not None and out is not None else None,
                  "cache_read": _num(u.get("cache_read_tokens")), "cache_write": _num(u.get("cache_write_tokens")),
                  "reasoning": _num(reasoning_tokens)},
        "error": None,
    }


CORE = {"aisdk": core_aisdk, "litellm": core_litellm, "langchain": core_langchain, "pydanticai": core_pydanticai}
FIELDS = ["text", "reasoning", "tool_calls", "tool_ids", "server_tools", "citations", "refusal", "media", "finish", "usage", "error"]
