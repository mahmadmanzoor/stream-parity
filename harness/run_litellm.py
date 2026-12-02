"""LiteLLM harness: replay every recording through litellm.completion, with the tool declarations and thinking settings of the original request.

Usage: python harness/run_litellm.py <corpus_dir> <out_dir> [--variants event,whole,...] [--only <id-prefix>] [--modes json,stream]

LiteLLM calls used (nothing else):
  litellm.completion(model=..., messages=..., api_base=..., api_key="replay", num_retries=0, max_retries=0,
                     timeout=120, extra_headers={"x-replay-tag": "litellm:<mode>"}, **declared)      mode "json"
  litellm.completion(..., stream=True, stream_options={"include_usage": True})                        mode "stream"
  litellm.stream_chunk_builder(chunks, messages=messages)                                             aggregates the stream chunks
The result is response.model_dump() (a pydantic ModelResponse), made JSON-safe the same way in both modes.
The model name is the real one (manifest "model"); the recording is picked by the URL (/r/<id>/t/<variant>).
Route per wire API (model string, then api_base against the replay server):
  oai-chat  openai/<model>              <base>/v1
  oai-resp  openai/responses/<model>    <base>/v1   (chat-completions-over-Responses bridge, hits /v1/responses)
  anth      anthropic/<model>           <base>      (LiteLLM appends /v1/messages)
  gem       gemini/<model>              <base>/v1beta  (LiteLLM appends /models/<model>:[stream]generateContent)
where <base> = http://127.0.0.1:<port>/r/<id>/t/<variant>.

Request settings replayed, read from corpus/requests/<id>.json and passed as the same `declared` kwargs in both modes.
Nothing else of the original request is passed: no tool_choice, no structured output (output_config, response_format,
text.format, response schemas), no sampling parameters, no strict / cache_control on tools. litellm.drop_params stays at
its default. Source files are in litellm/ of the installed package.
  Client (function) tools, every one with its real name, description and JSON schema, as completion(tools=[OpenAI function]):
    anth      {name, description, input_schema}                -> function.parameters = input_schema; defer_loading and
                                                                  allowed_callers kept (llms/anthropic/chat/transformation.py _map_tool_helper)
    oai-resp  {type: function, name, description, parameters}  -> function.parameters; defer_loading kept
                                                                  (completion_extras/litellm_responses_transformation/transformation.py)
    oai-chat  {type: function, function: {...}}                -> name, description, parameters only
    gem       functionDeclarations[]                           -> parametersJsonSchema, else parameters, else an empty object schema
                                                                  (llms/vertex_ai/gemini/vertex_and_google_ai_studio_gemini.py _map_function)
  Provider-executed tools, passed as tool dicts when LiteLLM supports the type, otherwise left out and listed in "undeclared":
    anth      web_search*, web_fetch*, code_execution*, bash*, text_editor*, memory*, tool_search_tool_*: the recorded dict
              without null values (ANTHROPIC_HOSTED_TOOLS in types/llms/anthropic.py)
              computer_*: only when display_width_px and display_height_px were recorded (LiteLLM wants them in function.parameters)
              advisor_20260301: only when a `model` was recorded (LiteLLM raises without it)
              mcp_servers[] ({type: url, ...}): appended to tools; _map_tools turns "url" tools into the request's mcp_servers
              mcp_toolset and any other type: no LiteLLM route, undeclared
    oai-resp  web_search, web_search_preview, file_search, code_interpreter, image_generation, mcp, custom, tool_search, shell,
              local_shell, apply_patch, ...: the recorded dict unchanged (the bridge forwards non-function tools verbatim:
              _convert_tools_to_responses_format), unless the smoke run shows LiteLLM does not send them (then undeclared)
    gem       googleSearch, codeExecution, urlContext, googleSearchRetrieval, enterpriseWebSearch, googleMaps, computerUse:
              the recorded dict (_map_function); any other key is undeclared
  Thinking / reasoning:
    anth      thinking                                         -> thinking=   (AnthropicConfig.map_openai_params, verbatim)
    oai-resp  reasoning {effort, summary}                      -> reasoning_effort="effort", or {"effort", "summary"} when a
                                                                  summary was recorded (bridge map_reasoning_effort forwards the dict);
                                                                  a reasoning object without effort ("context" only) has no parameter: skipped
    gem       thinkingConfig thinking_level / thinkingLevel    -> reasoning_effort=<level lowercase>  (VertexGeminiConfig._map_reasoning_effort)
              thinking_budget / thinkingBudget                 -> thinking={"type": "enabled", "budget_tokens": N}  (_map_thinking_param)
              include_thoughts true                            -> reasoning_effort {"summary": "auto"} / thinking "display": "summarized"
              include_thoughts false                           -> LiteLLM sends includeThoughts=true by default
                                                                  (litellm.gemini_include_thoughts_default) and the default stays untouched:
                                                                  the setting is skipped and listed in "skipped"
    oai-chat  none recorded
  Maximum output tokens: anth max_tokens, oai-resp max_output_tokens, oai-chat max_tokens / max_completion_tokens,
    gem generationConfig.maxOutputTokens -> completion(max_tokens=) or completion(max_completion_tokens=)
Output file: {"id", "sdk", "mode", "variant", "result" | "error", "undeclared": [wire type, ...], "skipped": [...] (only when non-empty)}.
A recording whose parameters cannot be built gets the error name HarnessConfigError (no silent fallback).

Start-up: for each distinct oai-resp model name the harness asks LiteLLM whether it fakes the stream on the Responses bridge
(OpenAIResponsesAPIConfig.should_fake_stream, the call main.py makes) and writes the names that do to
<out_dir>/_fake_stream_models.json. LiteLLM's behaviour is left untouched: for those models stream mode sends stream=false.
"""
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Keep litellm offline: local price map only, set before the import.
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
os.environ["LITELLM_LOG"] = "ERROR"
import logging  # noqa: E402

import litellm  # noqa: E402

litellm.telemetry = False
litellm.suppress_debug_info = True
litellm.callbacks = []
litellm.success_callback = []
litellm.failure_callback = []
for name in ("LiteLLM", "LiteLLM Router", "LiteLLM Proxy", "httpx"):
    logging.getLogger(name).setLevel(logging.CRITICAL)

PORT = os.environ.get("REPLAY_PORT", "8787")
CONCURRENCY = int(os.environ.get("CONCURRENCY", 8))
MESSAGES = [{"role": "user", "content": "replay"}]

# Anthropic provider-executed tool families LiteLLM passes through (ANTHROPIC_HOSTED_TOOLS) and the explicit tool-search types.
ANTH_HOSTED = ("web_search", "web_fetch", "code_execution", "bash", "text_editor", "memory", "tool_search_tool")
GEM_BUILTIN = ("googleSearch", "codeExecution", "urlContext", "googleSearchRetrieval", "enterpriseWebSearch",
               "googleMaps", "computerUse")


def fake_stream_models(manifest):
    """Model names of oai-resp recordings for which LiteLLM itself fakes the stream on the Responses bridge."""
    from litellm.utils import ProviderConfigManager

    names = sorted({m["model"] for m in manifest if m["api"] == "oai-resp"})
    fake = []
    for name in names:
        cfg = ProviderConfigManager.get_provider_responses_api_config(provider=litellm.LlmProviders.OPENAI, model=name)
        if cfg is not None and cfg.should_fake_stream(model=name, stream=True, custom_llm_provider="openai"):
            fake.append(name)
    return fake


def route(api, rid, variant, name):
    """(model string, api_base) for one wire API. `name` is the model the provider reported; the URL names the recording."""
    base = f"http://127.0.0.1:{PORT}/r/{rid}/t/{variant}"
    rid = name
    if api == "oai-chat":
        return f"openai/{rid}", f"{base}/v1"
    if api == "oai-resp":
        return f"openai/responses/{rid}", f"{base}/v1"
    if api == "anth":
        return f"anthropic/{rid}", base
    if api == "gem":
        return f"gemini/{rid}", f"{base}/v1beta"
    raise ValueError(f"unknown api {api}")


def function_tool(name, description, parameters, **extra):
    """OpenAI function tool for completion(tools=[...])."""
    fn = {"name": name, "parameters": parameters if parameters is not None else {"type": "object", "properties": {}}}
    if description is not None:
        fn["description"] = description
    return {"type": "function", "function": fn, **{k: v for k, v in extra.items() if v is not None}}


def without_nulls(d):
    return {k: v for k, v in d.items() if v is not None}


def anth_tools(req, undeclared):
    tools = []
    for t in req.get("tools") or []:
        ty = t.get("type")
        if "input_schema" in t and ty in (None, "custom"):
            tools.append(function_tool(t["name"], t.get("description"), t["input_schema"],
                                       defer_loading=t.get("defer_loading"), allowed_callers=t.get("allowed_callers")))
        elif isinstance(ty, str) and ty.startswith("computer_"):
            if t.get("display_width_px") is not None and t.get("display_height_px") is not None:
                params = {k: t[k] for k in ("display_width_px", "display_height_px", "display_number") if t.get(k) is not None}
                tools.append({"type": ty, "function": {"name": t.get("name", "computer"), "parameters": params}})
            else:
                undeclared.append(ty)
        elif ty == "advisor_20260301":
            if isinstance(t.get("model"), str):
                tools.append(without_nulls(t))
            else:
                undeclared.append(ty)
        elif isinstance(ty, str) and ty.startswith(ANTH_HOSTED) and isinstance(t.get("name"), str):
            tools.append(without_nulls(t))
        else:
            undeclared.append(str(ty))
    for server in req.get("mcp_servers") or []:
        if isinstance(server, dict) and server.get("url") and server.get("name"):
            tools.append({**without_nulls(server), "type": "url"})
        else:
            undeclared.append("mcp_servers")
    return tools


def resp_tools(req):
    tools = []
    for t in req.get("tools") or []:
        if t.get("type") == "function":
            tools.append(function_tool(t["name"], t.get("description"), t.get("parameters"), defer_loading=t.get("defer_loading")))
        else:
            tools.append(t)
    return tools


def chat_tools(req):
    tools = []
    for t in req.get("tools") or []:
        f = t["function"]
        tools.append(function_tool(f["name"], f.get("description"), f.get("parameters")))
    return tools


def gem_tools(req, undeclared):
    tools = []
    for t in req.get("tools") or []:
        for key, value in t.items():
            if key in ("functionDeclarations", "function_declarations"):
                for fd in value:
                    schema = fd.get("parametersJsonSchema") or fd.get("parameters_json_schema") or fd.get("parameters")
                    tools.append(function_tool(fd["name"], fd.get("description"), schema or {"type": "object", "properties": {}}))
            elif key in GEM_BUILTIN:
                tools.append({key: value})
            else:
                undeclared.append(key)
    return tools


def gem_thinking(cfg, skipped):
    """thinkingConfig (snake or camel case) -> (parameter name, value) or None."""
    pick = lambda *keys: next((cfg[k] for k in keys if k in cfg), None)  # noqa: E731
    budget, level, include = pick("thinking_budget", "thinkingBudget"), pick("thinking_level", "thinkingLevel"), pick("include_thoughts", "includeThoughts")
    if include is False:
        skipped.append("thinkingConfig.include_thoughts=false (LiteLLM default sends includeThoughts=true)")
    if level is not None:
        effort = str(level).lower()
        if budget is not None:
            skipped.append("thinkingConfig.thinking_budget (LiteLLM rejects budget together with level)")
        return "reasoning_effort", {"effort": effort, "summary": "auto"} if include is True else effort
    if budget is not None:
        thinking = {"type": "enabled", "budget_tokens": budget}
        if include is True:
            thinking["display"] = "summarized"
        return "thinking", thinking
    if include is True:
        return "thinking", {"type": "enabled", "display": "summarized"}
    return None


def declared_params(m, req, undeclared, skipped):
    """The completion() keyword arguments that carry the recorded tool declarations, thinking and output limit."""
    api, p = m["api"], {}
    if api == "anth":
        tools = anth_tools(req, undeclared)
        if req.get("thinking"):
            p["thinking"] = req["thinking"]
        if req.get("max_tokens") is not None:
            p["max_tokens"] = req["max_tokens"]
    elif api == "oai-resp":
        tools = resp_tools(req)
        reasoning = req.get("reasoning") or {}
        if reasoning.get("effort"):
            p["reasoning_effort"] = ({"effort": reasoning["effort"], "summary": reasoning["summary"]}
                                     if reasoning.get("summary") else reasoning["effort"])
        elif reasoning:
            skipped.append("reasoning without effort: " + ",".join(sorted(reasoning)))
        if req.get("max_output_tokens") is not None:
            p["max_tokens"] = req["max_output_tokens"]
    elif api == "oai-chat":
        tools = chat_tools(req)
        for key in ("max_completion_tokens", "max_tokens"):
            if req.get(key) is not None:
                p[key] = req[key]
    elif api == "gem":
        tools = gem_tools(req, undeclared)
        gc = req.get("generationConfig") or {}
        if gc.get("thinkingConfig"):
            think = gem_thinking(gc["thinkingConfig"], skipped)
            if think:
                p[think[0]] = think[1]
        limit = gc.get("maxOutputTokens", gc.get("max_output_tokens"))
        if limit is not None:
            p["max_tokens"] = limit
    else:
        raise ValueError(f"unknown api {api}")
    if tools:
        p["tools"] = tools
    return p


def plain(v, depth=0):
    """JSON-safe copy: bytes to a marker, unknown objects to str."""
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


def run_one(m, mode, variant, out_dir, corpus):
    out = {"id": m["id"], "sdk": "litellm", "mode": mode, "variant": variant}
    undeclared, skipped = [], []
    try:
        try:
            req = json.loads((corpus / "requests" / f"{m['id']}.json").read_text())
            declared = declared_params(m, req, undeclared, skipped)
        except Exception as e:  # no silent fallback to an empty configuration
            raise HarnessConfigError(f"{type(e).__name__}: {e}") from e
        model, api_base = route(m["api"], m["id"], variant, m["model"])
        kwargs = dict(model=model, messages=MESSAGES, api_base=api_base, api_key="replay", num_retries=0,
                      max_retries=0, timeout=120, extra_headers={"x-replay-tag": f"litellm:{mode}"}, **declared)
        if mode == "stream":
            stream = litellm.completion(**kwargs, stream=True, stream_options={"include_usage": True})
            chunks = list(stream)
            response = litellm.stream_chunk_builder(chunks, messages=MESSAGES)
            if response is None:
                raise RuntimeError("stream_chunk_builder returned None")
        else:
            response = litellm.completion(**kwargs)
        out["result"] = plain(response.model_dump())
    except Exception as e:  # one bad recording must never stop the run
        out["error"] = {"name": type(e).__name__, "message": str(e)[:500]}
    out["undeclared"] = undeclared
    if skipped:
        out["skipped"] = skipped
    (out_dir / f"{m['id']}.{mode}.{variant}.json").write_text(json.dumps(out))


class HarnessConfigError(Exception):
    """The recorded request settings could not be turned into completion() parameters."""


def main():
    rest = sys.argv[1:]
    def arg(name, default=None):
        return rest[rest.index(name) + 1] if name in rest else default
    corpus, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    variants = arg("--variants", "event").split(",")
    modes = arg("--modes", "json,stream").split(",")
    only = arg("--only")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((corpus / "manifest.json").read_text())
    fake = fake_stream_models(manifest)
    (out_dir / "_fake_stream_models.json").write_text(json.dumps(fake, indent=1))
    print(f"litellm fakes the stream for {len(fake)} oai-resp models: {fake}", file=sys.stderr)
    jobs = [(m, mode, v) for m in manifest if not only or m["id"].startswith(only)
            for v in variants for mode in modes if not (mode == "json" and v not in ("event", "again"))]  # JSON has no transport variants
    done, lock = 0, threading.Lock()

    def work(job):
        nonlocal done
        run_one(*job, out_dir, corpus)
        with lock:
            done += 1
            if done % 500 == 0:
                print(f"litellm {done}/{len(jobs)}", file=sys.stderr)

    with ThreadPoolExecutor(CONCURRENCY) as pool:
        list(pool.map(work, jobs))
    print(f"litellm done {done}")


if __name__ == "__main__":
    main()
