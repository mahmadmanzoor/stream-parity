# Triage brief: root-cause the differences found by a replay test of one LLM SDK

You are root-causing test violations for a research paper. Wrong or loosely supported claims about a public
open-source project would be damaging, so every statement you make must be backed by code you read in the
INSTALLED version and, where cheap, by a reproduction. Say "unknown" rather than guess.

## The study in one paragraph
1,158 recorded provider response streams (OpenAI Chat Completions `oai-chat`, OpenAI Responses `oai-resp`,
Anthropic Messages `anth`, Gemini `gem`) are replayed through an SDK from a local server. Each recording is
served two ways: as the recorded SSE stream, and as the single JSON body that carries the same response
(built with the provider's own accumulator). Relation `mode`: the SDK's non-streaming call on the body and its
streaming call on the stream must give the same result. Relations `whole`, `bytes`, `utf8`, `crlf`, `comment`,
`nospace`: writing the same SSE events to the socket differently (one write; random byte cuts; cuts inside
multi-byte UTF-8 characters; CRLF line endings; a `: keep-alive` comment line before every event; no space
after `data:`/`event:`) must not change the streamed result. Results are compared on a "core view".

## Files (working directory: the `sp` directory this brief is in; use absolute paths)
- `harness/project.py`      the core view (text, reasoning, tool_calls, tool_ids, server_tools, citations, finish, usage, error) per SDK
- `harness/core_compare.py` how relations are checked (repeat-run control, both-failed exclusion)
- `results/core/<sdk>.json` per relation: `table` and `differences` = list of {id, api, field, first, second, random_on_one_side}.
                            For `mode`: first = non-streamed (json), second = streamed. For a variant: first = baseline stream, second = variant.
- `results/raw/<sdk>/<id>.<mode>.<variant>.json`  full SDK result (`result`) or `error`; mode `json`|`stream`; variants `event` (baseline), `again` (repeat), and the six rewrites
- `corpus/streams/<id>.sse`   the recorded stream; `corpus/bodies/<id>.json` the equivalent body; `corpus/requests/<id>.json` request settings replayed (tools, thinking, max tokens)
- `corpus/manifest.json`      per recording: api, model, source repo/path, flags (`ambiguous_body`, `stale_usage_breakdown`, `opaque_fields_differ`, `request_recorded`)
- `harness/run_<sdk>.*`       the harness (which SDK calls, which options). `harness/server.py` the replay server (running on 127.0.0.1:8787; do not stop or edit it)
- SDK source: `.venv/lib/python3.12/site-packages/` (Python SDKs) or `js/node_modules/` (AI SDK; TypeScript sources are under each package's `src/`)
- To rerun one recording: `.venv/bin/python -W ignore harness/run_<sdk>.py corpus /tmp/triage_<sdk> --only <id> --modes json,stream --variants event`
  (write only to a `/tmp/triage_<sdk>` directory, never to `results/raw`). You may write small scripts under `/tmp/triage_<sdk>/`.

## What to do
1. Load `results/core/<sdk>.json`. For relation `mode`, and for every transport relation that has differences,
   group the differing recordings by root cause. Every differing recording must end up in exactly one finding
   (or in an explicit `unexplained` finding).
2. For each group, find the mechanism in the installed SDK source: which function on the non-streaming path does
   what (file:line), which function on the streaming path does what (file:line), and why the results differ.
   Check the wire data (`corpus/streams`, `corpus/bodies`) to be sure both paths received the same information.
3. Classify each finding:
   - `sdk`       both paths got the same information and the SDK code turns it into different core results. Sub-kind:
                 `lost-in-stream`, `lost-in-json`, `different-value`, `raises-in-stream`, `raises-in-json`.
   - `upstream`  same, but the code at fault is in a dependency (name the package, version, file:line), e.g. `google-genai`.
   - `oracle`    the JSON body is not what the real API would send for this stream (a flaw in how the body was derived), so the difference says nothing about the SDK. Explain exactly what is off in the body.
   - `harness`   caused by harness configuration (an option the harness sets or fails to set), not by the SDK on realistic input. Explain.
   - `design`    intended and documented behaviour (cite the doc string, comment or documentation).
   - `unknown`   could not be determined.
4. Where it is cheap, confirm the mechanism with a minimal reproduction (for example feed the two inputs to the
   SDK's own parsing function, or rerun one recording with one option changed) and record the command and the
   observed output. Check at least: the smallest recording of each finding.
5. Check whether the finding is already reported upstream: `gh search issues --repo <owner/repo> "<symptom keywords>" --limit 5`
   (gh is authenticated). Record issue numbers, titles and state if relevant, or "none found". Do not post anything anywhere.

## Output
Write `results/findings/<sdk>.json`: a JSON list of findings, each
```
{"id": "<SDK-PREFIX>-<n>", "title": "<one plain sentence: what differs and when>",
 "relation": "mode" | "<variant>" | ["comment","nospace"], "apis": ["anth"], "class": "sdk", "kind": "lost-in-stream",
 "recordings": ["<id>", ...], "n": <count>, "fields": ["usage"],
 "non_streamed": "<what the non-streamed result has>", "streamed": "<what the streamed result has>",
 "trigger": "<the wire condition that triggers it, with a short JSON snippet>",
 "mechanism": "<step by step, plain words>",
 "evidence": [{"file": "<path relative to site-packages or node_modules>", "lines": "123-130", "quote": "<at most 4 lines>"}],
 "repro": {"command": "...", "observed": "..."} | null,
 "upstream_issues": [{"number": 1, "title": "...", "state": "open"}] | [],
 "confidence": "high" | "medium" | "low", "notes": "<caveats; what would make this wrong>"}
```
Sort by `n` descending. `recordings` must list every id. The sum of `n` over findings of a relation must equal
the number of differing recordings of that relation in `results/core/<sdk>.json` (state the check in your report).

Final message: a compact table (id, class/kind, n, apis, title), the count check, and anything you could not
resolve. Keep it under 60 lines. Do not edit any file other than `results/findings/<sdk>.json` and your `/tmp/triage_<sdk>` scratch.
