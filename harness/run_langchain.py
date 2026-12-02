"""LangChain harness: run every recording through invoke (not streamed) and stream (streamed).

Usage: python harness/run_langchain.py <corpus_dir> <out_dir> [--variants event,whole,...] [--only <id-prefix>] [--modes json,stream]

LangChain calls used (nothing else touches the response):
  * Chat models: langchain_openai.ChatOpenAI (chat completions and responses), langchain_anthropic.ChatAnthropic,
    langchain_google_genai.ChatGoogleGenerativeAI.
  * mode json:   model.invoke("replay")                       -> AIMessage
  * mode stream: chunks = list(model.stream("replay")); functools.reduce(operator.add, chunks)
                 (the documented `+` on AIMessageChunk), then langchain_core.messages.message_chunk_to_message(...)
  * Both modes then read the same properties of the final AIMessage: content, tool_calls, invalid_tool_calls,
    usage_metadata, response_metadata, additional_kwargs, id and content_blocks.

Request settings of the original request (corpus/requests/<id>.json, provider wire format, prompt removed) that
are replayed. ONE configured model object (constructor kwargs + model.bind_tools) is built per recording by
model_for() and used unchanged for invoke and stream.
  Anthropic (ChatAnthropic):
    max_tokens                   -> ChatAnthropic(max_tokens=...)
    thinking                     -> ChatAnthropic(thinking=...), the dict as recorded
    mcp_servers                  -> ChatAnthropic(mcp_servers=...), the list as recorded (the SDK adds the beta header)
    tools: client tools (name + input_schema) and server tools (web_search_*, web_fetch_*, code_execution_*,
      mcp_toolset, memory_*, tool_search_*, advisor_*, text_editor_*, computer_*, bash_*)
                                 -> model.bind_tools([...]) with the recorded dicts unchanged (bind_tools passes
                                    server tool dicts through and keeps Anthropic client tool dicts as they are)
  OpenAI Chat Completions (ChatOpenAI, use_responses_api=False):
    max_tokens / max_completion_tokens -> ChatOpenAI(max_tokens=...) (the SDK sends max_completion_tokens)
    tools {type: function, function: {...}} -> model.bind_tools([...]) with the recorded dicts unchanged
  OpenAI Responses (ChatOpenAI, use_responses_api=True):
    max_output_tokens            -> ChatOpenAI(max_tokens=...) (the SDK renames it to max_output_tokens)
    reasoning                    -> ChatOpenAI(reasoning=...), the dict as recorded
    tools: function (flat), file_search, computer, computer_use_preview, code_interpreter, mcp, image_generation,
      web_search, web_search_preview*, tool_search, apply_patch, namespace
                                 -> model.bind_tools([...]) with the recorded dicts unchanged (langchain_core
                                    convert_to_openai_tool returns these types as they are). Exception: the
                                    image_generation key `partial_images` is dropped, because ChatOpenAI raises
                                    NotImplementedError for it (while streaming it sets partial_images=1 itself).
    tools: custom                -> a langchain_core.tools.Tool with metadata {"type": "custom_tool", "format": ...},
                                    which langchain converts to {type: custom, name, description, format}
                                    (the same construct langchain_openai.custom_tool builds; description "" if absent)
  Gemini (ChatGoogleGenerativeAI):
    generationConfig.maxOutputTokens -> ChatGoogleGenerativeAI(max_output_tokens=...)
    generationConfig.thinkingConfig  -> include_thoughts=, thinking_budget=, thinking_level= (lower case)
    tools functionDeclarations   -> one function dict per declaration {name, description, parameters}, parameters from
                                    parametersJsonSchema, else parameters, else an empty object schema
    tools googleSearch / codeExecution / urlContext -> {"google_search": {}} / {"code_execution": {}} /
                                    {"url_context": {}}, all handed to model.bind_tools([...]) together
Never passed: tool_choice / toolConfig, structured output (output_config, response_format, text.format,
responseSchema, responseMimeType), sampling parameters, stop sequences, include/store/context_management,
text.verbosity, container, responseModalities, and everything else not listed above.
A tool the integration cannot declare faithfully is left out and its wire type is listed in the top level
"undeclared" list of the output (OpenAI shell, local_shell; any unknown type). A tool the SDK itself drops
(Anthropic client tools with a root anyOf/oneOf) is listed as "client_tool_dropped_by_sdk".
If building the configuration raises, the output has the error name HarnessConfigError (no fallback).

Each run writes <out_dir>/<id>.<mode>.<variant>.json:
  {id, sdk, mode, variant, undeclared: [...], result | error}.
"""
import functools
import json
import operator
import os
import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor

# No tracing, and nothing but the replay server on the network. LC_OUTPUT_VERSION would change the default
# output_version of the OpenAI integration, so make sure it is unset: every model runs on its default.
os.environ.update(LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false")
os.environ.pop("LC_OUTPUT_VERSION", None)

from langchain_anthropic import ChatAnthropic  # noqa: E402
from langchain_anthropic.chat_models import _is_builtin_tool  # noqa: E402  the prefixes bind_tools passes through
from langchain_core.messages import message_chunk_to_message  # noqa: E402
from langchain_google_genai import ChatGoogleGenerativeAI  # noqa: E402
from langchain_core.tools import Tool  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402

args = sys.argv[1:]
corpus_dir, out_dir = pathlib.Path(args[0]), pathlib.Path(args[1])


def opt(name, default):
    return args[args.index(name) + 1] if name in args else default


variants = opt("--variants", "event").split(",")
modes = opt("--modes", "json,stream").split(",")
only = opt("--only", None)
PORT = os.environ.get("REPLAY_PORT", "8787")
TIMEOUT = 120  # seconds, same for both modes
TAG = {"x-replay-tag": "langchain"}


class HarnessConfigError(Exception):
    pass


OAI_PASSTHROUGH = {"function", "file_search", "computer", "computer_use_preview", "code_interpreter", "mcp",
                   "image_generation", "web_search", "tool_search", "apply_patch", "namespace"}
GEM_SPECIAL = {"googleSearch": "google_search", "codeExecution": "code_execution", "urlContext": "url_context"}


def wire_kind(t):
    return str(t.get("type") or "client") if isinstance(t, dict) and ("type" in t or "name" in t) else "unknown"


def load_request(rid):
    try:
        return json.loads((corpus_dir / "requests" / f"{rid}.json").read_text())
    except Exception as e:  # noqa: BLE001
        raise HarnessConfigError(f"cannot read request settings: {type(e).__name__}: {e}") from e


def configure(api, req):
    """(constructor kwargs, tool list for bind_tools, undeclared wire types) from the recorded request settings."""
    kw, tools, undeclared = {}, [], []
    if api == "anth":
        for k in ("max_tokens", "thinking", "mcp_servers"):
            if req.get(k):
                kw[k] = req[k]
        for t in req.get("tools") or []:
            client = isinstance(t, dict) and t.get("type") in (None, "custom") and "name" in t and "input_schema" in t
            if client or _is_builtin_tool(t):
                tools.append(t)
            else:
                undeclared.append(wire_kind(t))
    elif api in ("oai-chat", "oai-resp"):
        n = req.get("max_output_tokens") if api == "oai-resp" else req.get("max_completion_tokens", req.get("max_tokens"))
        if n:
            kw["max_tokens"] = n
        if api == "oai-resp" and req.get("reasoning"):
            kw["reasoning"] = req["reasoning"]
        for t in req.get("tools") or []:
            kind = wire_kind(t)
            if kind == "function" and ("function" in t or "name" in t):
                tools.append(t)
            elif api == "oai-resp" and kind == "custom" and "name" in t:
                meta = {"type": "custom_tool", **({"format": t["format"]} if "format" in t else {})}
                tools.append(Tool(name=t["name"], func=lambda x: x, description=t.get("description", ""), metadata=meta))
            elif api == "oai-resp" and (kind in OAI_PASSTHROUGH or kind.startswith("web_search_preview")):
                tools.append({k: v for k, v in t.items() if k != "partial_images"} if kind == "image_generation" else t)
            else:
                undeclared.append(kind)
    elif api == "gem":
        gc = req.get("generationConfig") or {}
        if gc.get("maxOutputTokens"):
            kw["max_output_tokens"] = gc["maxOutputTokens"]
        th = gc.get("thinkingConfig") or {}
        for src, dst in (("includeThoughts", "include_thoughts"), ("thinkingBudget", "thinking_budget"),
                         ("thinkingLevel", "thinking_level")):
            v = th.get(dst, th.get(src))
            if v is not None:
                kw[dst] = v.lower() if dst == "thinking_level" else v
        for entry in req.get("tools") or []:
            for key, value in entry.items():
                if key == "functionDeclarations":
                    for d in value:
                        fn = {"name": d["name"]}
                        if "description" in d:
                            fn["description"] = d["description"]
                        fn["parameters"] = d.get("parametersJsonSchema") or d.get("parameters") or {"type": "object", "properties": {}}
                        tools.append(fn)
                elif key in GEM_SPECIAL:
                    tools.append({GEM_SPECIAL[key]: value})
                else:
                    undeclared.append(key)
    else:
        raise ValueError(f"unknown api {api}")
    return kw, tools, undeclared


def model_for(api, rid, variant, id_, mode, req):
    """The same configured model for both modes: retries off, streamed usage requested wherever there is an option,
    plus the tools / thinking / token limit of the original request (see the module docstring).

    `id_` is the model name the provider reported; the URL names the recording. Returns (model, undeclared).
    """
    base = f"http://127.0.0.1:{PORT}/r/{rid}/t/{variant}"
    TAG = {"x-replay-tag": f"langchain:{mode}"}  # lets the server log show which call made the request
    try:
        kw, tools, undeclared = configure(api, req)
        if api in ("oai-chat", "oai-resp"):
            # stream_usage defaults to None here and is only switched on for the default OpenAI base URL, so set it.
            model = ChatOpenAI(model=id_, base_url=f"{base}/v1", api_key="replay", max_retries=0, timeout=TIMEOUT,
                               default_headers=TAG, stream_usage=True, use_responses_api=(api == "oai-resp"), **kw)
        elif api == "anth":
            # The Anthropic SDK appends /v1/messages itself. stream_usage already defaults to True; set it anyway.
            model = ChatAnthropic(model=id_, base_url=base, api_key="replay", max_retries=0, timeout=TIMEOUT,
                                  default_headers=TAG, stream_usage=True, **kw)
        else:
            # api_version defaults to v1beta, so the path becomes <base>/v1beta/models/<id>:[stream]GenerateContent.
            # max_retries=0 would mean "use the Google default (5 retries)"; 1 means one attempt and no retry.
            model = ChatGoogleGenerativeAI(model=id_, base_url=base, api_key="replay", max_retries=1, timeout=TIMEOUT,
                                           additional_headers=TAG, **kw)
        if tools:
            bound = model.bind_tools(tools)
            sent = bound.kwargs.get("tools") or []
            if api == "anth" and len(sent) < len(tools):  # bind_tools drops client tools with a root anyOf/oneOf
                undeclared += ["client_tool_dropped_by_sdk"] * (len(tools) - len(sent))
            model = bound
    except Exception as e:  # noqa: BLE001
        raise HarnessConfigError(f"{type(e).__name__}: {e}"[:500]) from e
    return model, undeclared


def plain(v, depth=0):
    """Make a value JSON safe: bytes become a marker, unknown objects become str."""
    if v is None or isinstance(v, (str, int, float, bool)):
        return v
    if isinstance(v, (bytes, bytearray)):
        return {"$bytes": len(v)}
    if depth > 40:
        return "$deep"
    if isinstance(v, dict):
        return {str(k): plain(x, depth + 1) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [plain(x, depth + 1) for x in v]
    return str(v)


def describe(msg):
    """The same dict for both modes, built from the final AIMessage."""
    out = {f: plain(getattr(msg, f)) for f in (
        "content", "tool_calls", "invalid_tool_calls", "usage_metadata", "response_metadata", "additional_kwargs", "id")}
    try:
        out["content_blocks"] = plain(msg.content_blocks)
    except Exception as e:  # noqa: BLE001
        out["content_blocks"] = {"$error": f"{type(e).__name__}: {e}"[:500]}
    return out


def run_one(m, mode, variant):
    out = {"id": m["id"], "sdk": "langchain", "mode": mode, "variant": variant}
    try:
        model, out["undeclared"] = model_for(m["api"], m["id"], variant, m["model"], mode, load_request(m["id"]))
        if mode == "stream":
            chunks = list(model.stream("replay"))
            msg = message_chunk_to_message(functools.reduce(operator.add, chunks))
        else:
            msg = model.invoke("replay")
        out["result"] = describe(msg)
    except BaseException as e:  # noqa: BLE001  one bad recording must never stop the run
        out["error"] = {"name": type(e).__name__, "message": str(e)[:500]}
    try:
        text = json.dumps(out)
    except Exception as e:  # noqa: BLE001
        text = json.dumps({**{k: out[k] for k in ("id", "sdk", "mode", "variant")},
                           "error": {"name": type(e).__name__, "message": str(e)[:500]}})
    (out_dir / f"{m['id']}.{mode}.{variant}.json").write_text(text)


manifest = json.loads((corpus_dir / "manifest.json").read_text())
out_dir.mkdir(parents=True, exist_ok=True)
jobs = [(m, mode, variant) for m in manifest if not only or m["id"].startswith(only)
        for variant in variants for mode in modes
        if not (mode == "json" and variant not in ("event", "again"))]  # the JSON body has no transport variants

with ThreadPoolExecutor(8) as pool:
    for n, _ in enumerate(pool.map(lambda j: run_one(*j), jobs), 1):
        if n % 500 == 0:
            print(f"langchain {n}/{len(jobs)}", file=sys.stderr, flush=True)
print(f"langchain done {len(jobs)}")
