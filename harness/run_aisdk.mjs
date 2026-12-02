// Vercel AI SDK harness: run every recording through generateText (not streamed) and streamText (streamed).
//
// Usage: node harness/run_aisdk.mjs <corpus_dir> <out_dir> [--variants event,whole,...] [--only <id-prefix>] [--modes stream,json]
//
// Each run writes <out_dir>/<id>.<mode>.<variant>.json with the fields both functions document as their result.
// Both calls get the same options, built from the recorded request: client tools (no execute function, so the
// SDK stops after one step), provider-executed tools, thinking / reasoning settings and max output tokens.
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';

const require = createRequire(path.resolve('js/package.json'));
const { generateText, streamText, tool, jsonSchema } = await import(require.resolve('ai'));
const { createOpenAI } = await import(require.resolve('@ai-sdk/openai'));
const { createAnthropic } = await import(require.resolve('@ai-sdk/anthropic'));
const { createGoogleGenerativeAI } = await import(require.resolve('@ai-sdk/google'));

const [corpusDir, outDir, ...rest] = process.argv.slice(2);
const arg = name => { const i = rest.indexOf(name); return i >= 0 ? rest[i + 1] : undefined; };
const variants = (arg('--variants') ?? 'event').split(',');
const modes = (arg('--modes') ?? 'json,stream').split(',');
const only = arg('--only');
const PORT = process.env.REPLAY_PORT ?? '8787';
const CONCURRENCY = Number(process.env.CONCURRENCY ?? 8);

const manifest = JSON.parse(fs.readFileSync(path.join(corpusDir, 'manifest.json'), 'utf8'));
const requestOf = id => JSON.parse(fs.readFileSync(path.join(corpusDir, 'requests', `${id}.json`), 'utf8'));
fs.mkdirSync(outDir, { recursive: true });

// A fixed id source, so ids the SDK invents are the same in both runs and never show up as a difference.
const fixedIds = () => { let n = 0; return () => `gen-${String(++n).padStart(4, '0')}`; };

const providers = {
  openai: createOpenAI({ apiKey: 'replay' }),
  anthropic: createAnthropic({ apiKey: 'replay' }),
  google: createGoogleGenerativeAI({ apiKey: 'replay' }),
};

function modelFor(m, variant, mode) {
  const { api, model: id } = m; // the model name the provider reported; the URL names the recording
  const base = `http://127.0.0.1:${PORT}/r/${m.id}/t/${variant}`;
  const headers = { 'x-replay-tag': `aisdk:${mode}` }; // lets the server log show which call made the request
  if (api === 'oai-chat') return createOpenAI({ baseURL: `${base}/v1`, apiKey: 'replay', headers }).chat(id);
  if (api === 'oai-resp') return createOpenAI({ baseURL: `${base}/v1`, apiKey: 'replay', headers }).responses(id);
  if (api === 'anth') return createAnthropic({ baseURL: `${base}/v1`, apiKey: 'replay', headers, generateId: fixedIds() })(id);
  if (api === 'gem') return createGoogleGenerativeAI({ baseURL: `${base}/v1beta`, apiKey: 'replay', headers, generateId: fixedIds() })(id);
  throw new Error(`unknown api ${api}`);
}

// ---- request settings -> AI SDK options ------------------------------------------------------------------
// The recorded request (corpus/requests/<id>.json, provider wire format) is replayed as far as the SDK has a
// first-class option for it: client tools, provider-executed tools, thinking / reasoning, max output tokens.
// tool_choice, structured-output settings and sampling parameters are not replayed.

const camel = k => k.replace(/_([a-z0-9])/g, (_, c) => c.toUpperCase());
// snake_case wire keys -> camelCase option keys; a null on the wire means "not set", so it is dropped
const camelKeys = v => Array.isArray(v) ? v.map(camelKeys)
  : v && typeof v === 'object'
    ? Object.fromEntries(Object.entries(v).filter(([, x]) => x !== null).map(([k, x]) => [camel(k), camelKeys(x)])) : v;
const anyObject = { type: 'object', properties: {}, additionalProperties: true };
const clientTool = (description, schema) =>
  tool({ description: description ?? '', inputSchema: jsonSchema(schema && typeof schema === 'object' ? schema : anyObject) });

// Provider tool id ("anthropic.web_search_20250305", "openai.web_search", ...) -> factory, read off the SDK itself.
const PROBE_ARGS = [{}, { vectorStoreIds: ['vs_replay'] }, { serverLabel: 'replay', serverUrl: 'https://example.com/mcp' },
  { name: 'replay' }, { displayWidthPx: 1024, displayHeightPx: 768 }];
const factories = {};
for (const provider of Object.values(providers)) {
  for (const factory of Object.values(provider.tools ?? {})) {
    for (const args of PROBE_ARGS) {
      try { const t = factory(args); if (t?.id) { factories[t.id] = factory; break; } } catch { /* try the next argument shape */ }
    }
  }
}

function providerTool(id, wire) {
  // the SDK names the two tool-search tools without the wire name's second "tool_"
  const factory = factories[id] ?? factories[id.replace('tool_search_tool_', 'tool_search_')];
  if (!factory) return undefined;
  const { type: _type, name: _name, cacheControl: _cc, ...args } = camelKeys(wire);
  for (const candidate of [args, ...PROBE_ARGS]) {
    try { return factory(candidate); } catch { /* fall back to minimal arguments */ }
  }
  return undefined;
}

function optionsFor(m) {
  const req = requestOf(m.id);
  const tools = {}, undeclared = [], providerOptions = {};
  let maxOutputTokens;
  const declare = (key, id, wire, label) => {
    const t = providerTool(id, wire);
    if (t) tools[key] = t; else undeclared.push(label);
  };
  if (m.api === 'anth') {
    for (const t of req.tools ?? []) {
      if (!t.type || t.type === 'custom') tools[t.name] = clientTool(t.description, t.input_schema);
      else if (t.type === 'mcp_toolset') continue; // declared through mcp_servers below
      else declare(t.name ?? t.type, `anthropic.${t.type}`, t, t.type);
    }
    const anthropic = {};
    if (req.thinking) anthropic.thinking = camelKeys(req.thinking);
    if (req.mcp_servers?.length) anthropic.mcpServers = camelKeys(req.mcp_servers);
    if (Object.keys(anthropic).length) providerOptions.anthropic = anthropic;
    maxOutputTokens = req.max_tokens;
  } else if (m.api === 'oai-resp') {
    for (const t of req.tools ?? []) {
      if (t.type === 'function') tools[t.name] = clientTool(t.description, t.parameters);
      else declare(t.type === 'custom' ? t.name : t.type, `openai.${t.type}`, t, t.type);
    }
    const openai = {};
    if (req.reasoning?.effort) openai.reasoningEffort = req.reasoning.effort;
    if (req.reasoning?.summary) openai.reasoningSummary = req.reasoning.summary;
    if (Object.keys(openai).length) providerOptions.openai = openai;
    maxOutputTokens = req.max_output_tokens;
  } else if (m.api === 'oai-chat') {
    for (const t of req.tools ?? []) {
      if (t.type === 'function') tools[t.function.name] = clientTool(t.function.description, t.function.parameters);
      else undeclared.push(t.type);
    }
    maxOutputTokens = req.max_completion_tokens ?? req.max_tokens;
  } else if (m.api === 'gem') {
    for (const t of req.tools ?? []) {
      for (const [kind, value] of Object.entries(t)) {
        if (kind === 'functionDeclarations') {
          for (const d of value) tools[d.name] = clientTool(d.description, d.parametersJsonSchema);
        } else {
          const snake = kind.replace(/[A-Z]/g, c => `_${c.toLowerCase()}`);
          declare(snake, `google.${snake}`, value ?? {}, kind);
        }
      }
    }
    const thinkingConfig = req.generationConfig?.thinkingConfig;
    if (thinkingConfig) providerOptions.google = { thinkingConfig };
    maxOutputTokens = req.generationConfig?.maxOutputTokens;
  }
  return { tools, undeclared, providerOptions, maxOutputTokens };
}

function plain(value, depth = 0) {
  if (value === undefined) return undefined;
  if (value === null || typeof value === 'string' || typeof value === 'number' || typeof value === 'boolean') return value;
  if (typeof value === 'bigint') return Number(value);
  if (value instanceof Date) return { $date: true };
  if (value instanceof Uint8Array) return { $bytes: value.length };
  if (value instanceof Error) return { $error: value.name, message: String(value.message).slice(0, 300) };
  if (depth > 40) return '$deep';
  if (Array.isArray(value)) return value.map(v => plain(v, depth + 1) ?? null);
  if (typeof value === 'object') {
    const out = {};
    for (const k of Object.keys(value)) {
      const v = plain(value[k], depth + 1);
      if (v !== undefined) out[k] = v;
    }
    return out;
  }
  return `$${typeof value}`;
}

const FIELDS = ['content', 'text', 'reasoning', 'reasoningText', 'sources', 'files', 'toolCalls', 'toolResults',
  'finishReason', 'rawFinishReason', 'usage', 'totalUsage', 'providerMetadata', 'warnings'];

async function runOne(m, mode, variant) {
  const out = { id: m.id, sdk: 'aisdk', mode, variant };
  try {
    let settings;
    try {
      settings = optionsFor(m);
    } catch (e) {
      throw Object.assign(new Error(String(e?.message ?? e)), { name: 'HarnessConfigError' });
    }
    if (settings.undeclared.length) out.undeclared = settings.undeclared;
    const options = {
      model: modelFor(m, variant, mode),
      prompt: 'replay',
      tools: settings.tools,
      ...(Object.keys(settings.providerOptions).length ? { providerOptions: settings.providerOptions } : {}),
      ...(Number.isFinite(settings.maxOutputTokens) ? { maxOutputTokens: settings.maxOutputTokens } : {}),
      maxRetries: 0,
      _internal: { generateId: fixedIds() },
    };
    let result;
    let streamError;
    if (mode === 'stream') {
      result = streamText({ ...options, onError: ({ error }) => { streamError = error; } });
      await result.consumeStream({ onError: e => { streamError = e; } });
    } else {
      result = await generateText(options);
    }
    const r = {};
    for (const f of FIELDS) r[f] = plain(await result[f]);
    const response = await result.response;
    r.response = { id: response?.id, modelId: response?.modelId };
    r.steps = (await result.steps)?.length;
    out.result = r;
    if (streamError) out.streamError = plain(streamError);
  } catch (e) {
    out.error = { name: e?.name, message: String(e?.message ?? e).slice(0, 500) };
  }
  fs.writeFileSync(path.join(outDir, `${m.id}.${mode}.${variant}.json`), JSON.stringify(out));
}

const jobs = [];
for (const m of manifest) {
  if (only && !m.id.startsWith(only)) continue;
  for (const variant of variants) {
    for (const mode of modes) {
      if (mode === 'json' && variant !== 'event' && variant !== 'again') continue; // the JSON body has no transport variants
      jobs.push([m, mode, variant]);
    }
  }
}
let next = 0, done = 0;
async function worker() {
  while (next < jobs.length) {
    const [m, mode, variant] = jobs[next++];
    await runOne(m, mode, variant);
    if (++done % 500 === 0) console.error(`aisdk ${done}/${jobs.length}`);
  }
}
await Promise.all(Array.from({ length: CONCURRENCY }, worker));
console.log(`aisdk done ${done}`);
