"""Pydantic AI harness: run every recording through the low-level "direct" API, once non-streamed, once streamed.

Usage: python harness/run_pydanticai.py <corpus_dir> <out_dir> [--variants event,whole,...] [--only <id-prefix>] [--modes json,stream]

Pydantic AI calls used (all from `pydantic_ai.direct`, one model request, no agent loop):
  mode json   : `await model_request(model, [ModelRequest.user_text_prompt("replay")], model_settings=..., model_request_parameters=..., instrument=False)`
                -> `ModelResponse`
  mode stream : `async with model_request_stream(model, messages, model_settings=..., model_request_parameters=..., instrument=False) as stream:`
                `async for _ in stream: pass` (every event is consumed), then `stream.get()` -> `ModelResponse`
Models: `OpenAIChatModel` / `OpenAIResponsesModel` with `OpenAIProvider`, `AnthropicModel` with `AnthropicProvider`,
`GoogleModel` with `GoogleProvider` (Gemini Developer API). Both modes use the same model, messages, settings and
request parameters. The final `ModelResponse` is turned into JSON-safe data by `ModelMessagesTypeAdapter`.

Request settings replayed from <corpus_dir>/requests/<id>.json (the recording's own request, prompt removed). Nothing
else from the request is sent (no tool_choice, no structured output / response_format / text.format / response schema /
output_config, no sampling parameters, no stream options).
  client (function) tools -> `ModelRequestParameters(function_tools=[ToolDefinition(name, description,
        parameters_json_schema)])`: Anthropic `input_schema`; OpenAI Chat `function.parameters`; OpenAI Responses
        `parameters`; Gemini `functionDeclarations[].parametersJsonSchema` (or `parameters_json_schema`), else
        `parameters`, else an empty object schema. `defer_loading: true` -> `ToolDefinition(defer_loading=True)`, joined to
        the tool-search corpus (`with_native='tool_search'`) when a tool-search tool is declared. `strict` is not passed.
  server / built-in tools -> `ModelRequestParameters(native_tools=[...])` (named `builtin_tools` in older versions):
        Anthropic web_search_* / OpenAI web_search / Gemini googleSearch      -> `WebSearchTool` (max_uses, allowed and
                                                                                 blocked domains, user_location, search_context_size,
                                                                                 external_web_access when present)
        Anthropic web_fetch_* / Gemini urlContext                              -> `WebFetchTool` (max_uses, domains, citations,
                                                                                 max_content_tokens)
        Anthropic code_execution_* / OpenAI code_interpreter / Gemini codeExecution -> `CodeExecutionTool` (Anthropic: also
                                                                                 `anthropic_code_execution_tool_version` when the wire
                                                                                 version is one the model profile supports)
        Anthropic memory_20250818                                              -> `MemoryTool` (plus the 'memory' function
                                                                                 tool this class requires; it is replaced on the wire)
        Anthropic tool_search_tool_bm25_* / _regex_*                           -> `ToolSearchTool(strategy='bm25' | 'regex')`
        OpenAI tool_search (server executed)                                   -> `ToolSearchTool(strategy=None)`
        Anthropic advisor_20260301                                             -> `AdvisorTool(model, max_uses, max_tokens, caching)`
        Anthropic top-level mcp_servers[] / OpenAI mcp                         -> `MCPServerTool(id, url, allowed_tools, ...)`
        OpenAI image_generation                                                -> `ImageGenerationTool`
        OpenAI file_search / Gemini fileSearch                                 -> `FileSearchTool(file_store_ids)`
      A tool type with no Pydantic AI class (Anthropic mcp_toolset and other versioned client-side tool types; OpenAI
      web_search_preview, shell, local_shell, apply_patch, custom, tool_search with execution=client; unknown Gemini
      tools) is left out and its wire type is listed in "undeclared" at the top level of the output file. A tool the
      model class or profile refuses (unsupported type, or a restricting setting such as allowed_domains it cannot
      apply, then dropped once and retried without the restriction) and the Gemini case of built-in plus function tools on
      a model without tool combination are listed in "undeclared" as well, with the reason in "undeclared_reasons".
      "config_notes" lists any other adjustment (restriction dropped, deferred tool made plain). Wire versions that the
      SDK picks itself (web_search_*, web_fetch_*, tool-search dates, code_execution when not selectable) cannot be forced.
  thinking / reasoning -> `ModelSettings`: Anthropic `thinking` -> `anthropic_thinking` (the wire object as is);
        OpenAI Responses `reasoning.effort` -> `openai_reasoning_effort`, `reasoning.summary` ->
        `openai_reasoning_summary`, `reasoning.context` -> `openai_reasoning_context` (OpenAI Chat `reasoning_effort` ->
        `openai_reasoning_effort`); Gemini `generationConfig.thinkingConfig` -> `google_thinking_config` (keys converted to
        snake_case). The unified `thinking` setting is not used. Exception: a model whose profile rejects a thinking
        budget (`anthropic_disallows_budget_thinking`) gets `{'type': 'adaptive'}` instead of `{'type': 'enabled',
        'budget_tokens': n}`, with a "config_notes" entry; Pydantic AI would otherwise refuse the request.
  max output tokens -> `ModelSettings.max_tokens`: Anthropic `max_tokens`; OpenAI Responses `max_output_tokens`; OpenAI Chat
        `max_completion_tokens` (else `max_tokens`); Gemini `generationConfig.maxOutputTokens`.
Building this configuration never falls back silently: if it raises, the output file holds an error named
`HarnessConfigError` (the message starts with the original error class).

Each run writes <out_dir>/<id>.<mode>.<variant>.json with {id, sdk, mode, variant, undeclared, undeclared_reasons,
config_notes, result | error}.
"""
import asyncio
import dataclasses
import json
import os
import re
import sys
from pathlib import Path

from pydantic_ai import ModelRequest
from pydantic_ai.direct import model_request, model_request_stream
from pydantic_ai.messages import ModelMessagesTypeAdapter
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.openai import MCP_SERVER_TOOL_CONNECTOR_URI_SCHEME, OpenAIChatModel, OpenAIResponsesModel
from pydantic_ai.native_tools import (
    SUPPORTED_NATIVE_TOOLS,
    AdvisorTool,
    CodeExecutionTool,
    FileSearchTool,
    ImageGenerationTool,
    MCPServerTool,
    MemoryTool,
    WebFetchTool,
    WebSearchTool,
)
from pydantic_ai.native_tools._tool_search import ToolSearchTool  # the only class that produces a tool-search wire tool
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.google import GoogleProvider
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.tools import ToolDefinition

corpus_dir, out_dir, *rest = sys.argv[1:]
def arg(name, default):
    return rest[rest.index(name) + 1] if name in rest else default
variants = arg('--variants', 'event').split(',')
modes = arg('--modes', 'json,stream').split(',')
only = arg('--only', None)
PORT = os.environ.get('REPLAY_PORT', '8787')
CONCURRENCY = int(os.environ.get('CONCURRENCY', 8))

manifest = json.loads((Path(corpus_dir) / 'manifest.json').read_text())
Path(out_dir).mkdir(parents=True, exist_ok=True)

# Identical in both modes. `max_retries` and `timeout` are honoured by all four providers per request
# (OpenAI/Anthropic through the SDK client copy, Google through its per-request HttpOptions);
# `extra_headers` is the documented way to add a header, and the replay server logs it as the tag.
def settings(mode):
    return {'max_retries': 0, 'timeout': 120, 'extra_headers': {'x-replay-tag': f'pydanticai:{mode}'}}
MESSAGES = [ModelRequest.user_text_prompt('replay')]
EMPTY_SCHEMA = {'type': 'object', 'properties': {}}

def provider(kind, rid, variant):
    """A provider whose base URL names the recording and the transport variant."""
    base = f'http://127.0.0.1:{PORT}/r/{rid}/t/{variant}'
    if kind == 'openai':
        return OpenAIProvider(base_url=f'{base}/v1', api_key='replay')
    if kind == 'anthropic':
        return AnthropicProvider(base_url=base, api_key='replay')  # SDK appends /v1/messages
    return GoogleProvider(base_url=base, api_key='replay')  # the Google SDK appends /v1beta/models/<model>:generateContent

def model_for(m, variant):
    """`m['model']` is the model name the provider reported; the URL names the recording."""
    api, rid, name = m['api'], m['id'], m['model']
    if api == 'oai-chat':
        return OpenAIChatModel(name, provider=provider('openai', rid, variant))
    if api == 'oai-resp':
        return OpenAIResponsesModel(name, provider=provider('openai', rid, variant))
    if api == 'anth':
        return AnthropicModel(name, provider=provider('anthropic', rid, variant))
    if api == 'gem':
        return GoogleModel(name, provider=provider('google', rid, variant))
    raise ValueError(f'unknown api {api}')


# ---------------------------------------------------------------------------------------------------------------
# Request configuration: the tool declarations, thinking and max-token settings of the recorded request.
# ---------------------------------------------------------------------------------------------------------------
def tool_def(name, description, schema, deferred):
    return ToolDefinition(name=name, description=description or None, parameters_json_schema=schema or EMPTY_SCHEMA,
                          defer_loading=bool(deferred))

def snake(key):
    return re.sub(r'(?<!^)(?=[A-Z])', '_', key).lower()

def user_location(loc):
    return {k: v for k, v in (loc or {}).items() if k != 'type'} or None

def web_search(**kw):
    return WebSearchTool(**{k: v for k, v in kw.items() if v is not None})

def mcp_server(wire_id, url, **kw):
    return MCPServerTool(id=wire_id, url=url, **{k: v for k, v in kw.items() if v is not None})

def anthropic_config(req, undeclared):
    functions, natives, settings = [], [], {}
    for t in req.get('tools') or []:
        ty = t.get('type')
        if ty in (None, 'custom'):
            functions.append(tool_def(t['name'], t.get('description'), t.get('input_schema'), t.get('defer_loading')))
        elif ty.startswith('web_search_'):
            natives.append((web_search(max_uses=t.get('max_uses'), allowed_domains=t.get('allowed_domains'),
                                       blocked_domains=t.get('blocked_domains'),
                                       user_location=user_location(t.get('user_location'))), ty))
        elif ty.startswith('web_fetch_'):
            natives.append((WebFetchTool(**{k: v for k, v in dict(
                max_uses=t.get('max_uses'), allowed_domains=t.get('allowed_domains'),
                blocked_domains=t.get('blocked_domains'), max_content_tokens=t.get('max_content_tokens'),
                enable_citations=bool((t.get('citations') or {}).get('enabled'))).items() if v is not None}), ty))
        elif ty.startswith('code_execution_'):
            natives.append((CodeExecutionTool(), ty))
            settings['anthropic_code_execution_tool_version'] = ty.rsplit('_', 1)[1]  # checked against the profile later
        elif ty.startswith('memory_'):
            natives.append((MemoryTool(), ty))
        elif ty.startswith('tool_search_tool_bm25_'):
            natives.append((ToolSearchTool(strategy='bm25'), ty))
        elif ty.startswith('tool_search_tool_regex_'):
            natives.append((ToolSearchTool(strategy='regex'), ty))
        elif ty.startswith('advisor_'):
            natives.append((AdvisorTool(**{k: v for k, v in dict(
                model=t['model'], max_uses=t.get('max_uses'), max_tokens=t.get('max_tokens'),
                caching=(t.get('caching') or {}).get('ttl')).items() if v is not None}), ty))
        else:  # mcp_toolset and any other versioned tool type
            undeclared.append((ty, 'no Pydantic AI class produces this wire type'))
    for server in req.get('mcp_servers') or []:  # the request-level list that the MCP connector tool refers to
        cfg = server.get('tool_configuration') or {}
        natives.append((mcp_server(server['name'], server['url'], authorization_token=server.get('authorization_token'),
                                   allowed_tools=cfg.get('allowed_tools')), 'mcp_servers'))
    if req.get('thinking'):
        settings['anthropic_thinking'] = req['thinking']
    if req.get('max_tokens') is not None:
        settings['max_tokens'] = req['max_tokens']
    return functions, natives, settings

def openai_native(t, undeclared):
    ty = t.get('type')
    if ty == 'web_search':
        filters = t.get('filters') or {}
        return web_search(search_context_size=t.get('search_context_size'),
                          user_location=user_location(t.get('user_location')),
                          allowed_domains=filters.get('allowed_domains'), blocked_domains=filters.get('blocked_domains'),
                          external_web_access=t.get('external_web_access'))
    if ty == 'file_search':
        return FileSearchTool(file_store_ids=list(t.get('vector_store_ids') or []))
    if ty == 'code_interpreter':
        return CodeExecutionTool()
    if ty == 'image_generation':
        return ImageGenerationTool()
    if ty == 'mcp':
        url = t.get('server_url') or f"{MCP_SERVER_TOOL_CONNECTOR_URI_SCHEME}:{t['connector_id']}"
        return mcp_server(t['server_label'], url, authorization_token=t.get('authorization'),
                          allowed_tools=t.get('allowed_tools'), description=t.get('server_description'),
                          headers=t.get('headers'))
    if ty == 'tool_search' and t.get('execution') != 'client':
        return ToolSearchTool(strategy=None)
    undeclared.append((ty if ty != 'tool_search' else 'tool_search(execution=client)',
                       'no Pydantic AI class produces this wire type'))
    return None

def openai_responses_config(req, undeclared):
    functions, natives, settings = [], [], {}
    for t in req.get('tools') or []:
        if t.get('type') == 'function':
            functions.append(tool_def(t['name'], t.get('description'), t.get('parameters'), t.get('defer_loading')))
        elif (native := openai_native(t, undeclared)) is not None:
            natives.append((native, t['type']))
    reasoning = req.get('reasoning') or {}
    for key, setting in (('effort', 'openai_reasoning_effort'), ('summary', 'openai_reasoning_summary'),
                         ('context', 'openai_reasoning_context')):
        if reasoning.get(key):
            settings[setting] = reasoning[key]
    if req.get('max_output_tokens') is not None:
        settings['max_tokens'] = req['max_output_tokens']
    return functions, natives, settings

def openai_chat_config(req, undeclared):
    functions, natives, settings = [], [], {}
    for t in req.get('tools') or []:
        fn = t.get('function')
        if t.get('type') == 'function' and fn:
            functions.append(tool_def(fn['name'], fn.get('description'), fn.get('parameters'), None))
        else:
            undeclared.append((t.get('type'), 'no Pydantic AI class produces this wire type'))
    if req.get('reasoning_effort'):
        settings['openai_reasoning_effort'] = req['reasoning_effort']
    max_tokens = req.get('max_completion_tokens', req.get('max_tokens'))
    if max_tokens is not None:
        settings['max_tokens'] = max_tokens
    return functions, natives, settings

def google_config(req, undeclared):
    functions, natives, settings = [], [], {}
    for t in req.get('tools') or []:
        for key, value in t.items():
            if key == 'functionDeclarations':
                for fd in value or []:
                    schema = fd.get('parametersJsonSchema') or fd.get('parameters_json_schema') or fd.get('parameters')
                    functions.append(tool_def(fd['name'], fd.get('description'), schema, None))
            elif snake(key) == 'google_search':
                natives.append((WebSearchTool(), key))
            elif snake(key) == 'url_context':
                natives.append((WebFetchTool(), key))
            elif snake(key) == 'code_execution':
                natives.append((CodeExecutionTool(), key))
            elif snake(key) == 'file_search':
                stores = (value or {}).get('fileSearchStoreNames') or (value or {}).get('file_search_store_names') or []
                natives.append((FileSearchTool(file_store_ids=list(stores)), key))
            else:
                undeclared.append((key, 'no Pydantic AI class produces this wire type'))
    generation = req.get('generationConfig') or {}
    if generation.get('thinkingConfig'):
        settings['google_thinking_config'] = {snake(k): v for k, v in generation['thinkingConfig'].items()}
    if generation.get('maxOutputTokens') is not None:
        settings['max_tokens'] = generation['maxOutputTokens']
    return functions, natives, settings

CONFIG_BUILDERS = {'anth': anthropic_config, 'oai-resp': openai_responses_config, 'oai-chat': openai_chat_config,
                   'gem': google_config}

def configure(m, model):
    """-> (ModelRequestParameters, request settings, undeclared [(wire type, reason)], notes). Same in both modes."""
    req = json.loads((Path(corpus_dir) / 'requests' / f"{m['id']}.json").read_text())
    undeclared, notes = [], []
    functions, natives, settings = CONFIG_BUILDERS[m['api']](req, undeclared)
    profile = model.profile

    # Anthropic: a code execution version the model profile cannot send is left to the SDK default.
    version = settings.get('anthropic_code_execution_tool_version')
    if version is not None and version not in profile.get('anthropic_supported_code_execution_tool_versions', ('20250825',)):
        del settings['anthropic_code_execution_tool_version']
        notes.append(f'code_execution version {version} not selectable; SDK default used')

    # Anthropic: models that reject a thinking budget (`anthropic_disallows_budget_thinking`) get adaptive thinking, the
    # setting the SDK names for them; only an inferred recording can carry a budget for such a model.
    thinking = settings.get('anthropic_thinking')
    if thinking and thinking.get('type') == 'enabled' and profile.get('anthropic_disallows_budget_thinking', False):
        settings['anthropic_thinking'] = {'type': 'adaptive'}
        notes.append(f'thinking {json.dumps(thinking, sort_keys=True)} replaced by adaptive (budget thinking rejected by this model)')

    # Native tools the model class or its profile would refuse are left out instead of failing the request.
    supported = profile.get('supported_native_tools', SUPPORTED_NATIVE_TOOLS)
    kept = []
    for tool, wire in natives:
        if not isinstance(tool, tuple(supported)):
            undeclared.append((wire, f'{type(model).__name__} does not support {type(tool).__name__}'))
            continue
        restricted = model.unsupported_native_tool_settings(tool)
        if restricted:  # still declare the tool, without the filter or limit this model cannot apply
            tool = dataclasses.replace(tool, **{name: None for name in restricted})
            notes.append(f'{type(tool).__name__}: dropped {sorted(restricted)} (not applicable to {type(model).__name__})')
            if model.unsupported_native_tool_settings(tool):
                undeclared.append((wire, f'{type(tool).__name__} settings not applicable'))
                continue
        kept.append((tool, wire))
    natives = kept
    if m['api'] == 'gem' and natives and functions and not profile.get('google_supports_tool_combination', False):
        for _, wire in natives:
            undeclared.append((wire, 'model cannot combine built-in and function tools'))
        natives = []
    natives = [tool for tool, _ in natives]
    if any(isinstance(tool, MemoryTool) for tool in natives) and not any(f.name == 'memory' for f in functions):
        functions.append(tool_def('memory', 'memory', None, False))  # MemoryTool requires it; sent as the native tool

    # Deferred tools join the tool-search corpus when a tool-search tool is declared.
    if any(isinstance(tool, ToolSearchTool) for tool in natives):
        functions = [dataclasses.replace(f, with_native=ToolSearchTool.kind) if f.defer_loading else f for f in functions]

    params = ModelRequestParameters(function_tools=functions, native_tools=natives)
    # Dry run of the SDK's own request preparation: raises here (HarnessConfigError) for a configuration it rejects, and
    # shows tools it would withhold (a deferred tool with no tool-search surface on this model), which are made plain.
    _, resolved = model.prepare_request({**settings}, params)
    withheld = {name for name, vis in (resolved.tool_visibility or {}).items() if vis in ('withheld', 'via_history')}
    if withheld:
        params = dataclasses.replace(params, function_tools=[
            dataclasses.replace(f, defer_loading=False, with_native=None) if f.name in withheld else f for f in functions])
        notes.append(f'deferred tools made plain: {sorted(withheld)}')
    return params, settings, undeclared, notes

async def call(model, mode, params, extra):
    kwargs = dict(model_settings={**settings(mode), **extra}, model_request_parameters=params, instrument=False)
    if mode == 'stream':
        async with model_request_stream(model, MESSAGES, **kwargs) as stream:
            async for _event in stream:  # consume every event
                pass
            return stream.get()  # the library's own aggregation of the stream
    return await model_request(model, MESSAGES, **kwargs)

class HarnessConfigError(Exception):
    """The recorded request settings could not be turned into a Pydantic AI configuration."""

async def run_one(m, mode, variant):
    out = {'id': m['id'], 'sdk': 'pydanticai', 'mode': mode, 'variant': variant}
    try:
        model = model_for(m, variant)
        try:
            params, extra, undeclared, notes = configure(m, model)
        except Exception as e:
            raise HarnessConfigError(f'{type(e).__name__}: {e}') from e
        out['undeclared'] = [wire for wire, _ in undeclared]
        out['undeclared_reasons'] = {wire: why for wire, why in undeclared}
        out['config_notes'] = notes
        response = await call(model, mode, params, extra)
        out['result'] = ModelMessagesTypeAdapter.dump_python([response], mode='json')[0]
    except BaseException as e:  # one bad recording must never stop the run
        if isinstance(e, (KeyboardInterrupt, asyncio.CancelledError)):
            raise
        out['error'] = {'name': type(e).__name__, 'message': str(e)[:500]}
    (Path(out_dir) / f"{m['id']}.{mode}.{variant}.json").write_text(json.dumps(out))

async def main():
    jobs = [(m, mode, variant) for m in manifest if not only or m['id'].startswith(only)
            for variant in variants for mode in modes
            if not (mode == 'json' and variant not in ('event', 'again'))]  # the JSON body has no transport variants
    queue = iter(jobs)
    done = 0
    async def worker():
        nonlocal done
        for m, mode, variant in queue:
            await run_one(m, mode, variant)
            done += 1
            if done % 500 == 0:
                print(f'pydanticai {done}/{len(jobs)}', file=sys.stderr, flush=True)
    await asyncio.gather(*(worker() for _ in range(CONCURRENCY)))
    print(f'pydanticai done {done}')

asyncio.run(main())
