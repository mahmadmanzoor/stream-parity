# Same Response, Two Code Paths

*Replay testing of streaming parity in LLM SDKs*

Applications call language models through SDKs. A provider can send a response as one JSON document or as a stream of events, and the SDK has separate code for each. This study replays the same real recorded responses both ways through four SDKs (Vercel AI SDK, LiteLLM, LangChain and Pydantic AI) and checks that the two results agree. It also checks that writing the same stream to the network in six different ways changes nothing. Nothing needs to be known about the correct result: the two results only have to equal each other. Every difference was traced to the code that causes it and then checked in a second, independent pass.

[Paper (PDF)](docs/paper.pdf) | [Project page](https://mahmadmanzoor.github.io/stream-parity/) | [DOI](https://doi.org/10.5281/zenodo.24734123)

This is a preprint and has not been peer reviewed.

Version 1.1 (2 December 2026) corrects the list of causes that were already reported upstream: seven, where version 1.0 named three. See `review/UPSTREAM.md`. Version 1.2 edits the acknowledgment. No measurement changed.

## Main results

| Measure | Value |
| --- | --- |
| Recorded streams | 1,158 |
| Open-source projects they come from | 7 |
| SDKs tested | 4 |
| SDK runs | 46,320 |
| Stream versus non-stream comparisons where the SDK gives two different results (2.0%) | 93 of 4,592 |
| Transport runs that differ | 415 of 27,792 |
| Distinct causes traced to code | 20 |
| Vercel AI SDK: stream versus non-stream, SDK-caused / compared | 5 / 1,148 (0.4%) |
| Vercel AI SDK: stream versus non-stream, caused by the test rig | 0 |
| LiteLLM: stream versus non-stream, SDK-caused / compared | 35 / 1,149 (3.0%) |
| LiteLLM: stream versus non-stream, caused by the test rig | 40 |
| LangChain: stream versus non-stream, SDK-caused / compared | 52 / 1,148 (4.5%) |
| LangChain: stream versus non-stream, caused by the test rig | 21 |
| Pydantic AI: stream versus non-stream, SDK-caused / compared | 1 / 1,147 (0.1%) |
| Pydantic AI: stream versus non-stream, caused by the test rig | 2 |

Writing the same stream to the network in six different ways changed the result in 415 of 27,792 runs. Every nonzero cell is a Gemini recording.

## Findings

NS is the non-streamed result, S the streamed result of the same response.

**Vercel AI SDK (`ai` 7.0.187, `@ai-sdk/anthropic` 4.0.113)**

| Id | Format | n | Description |
| --- | --- | --- | --- |
| `AI-1` | Anthropic | 3 | A tool-search result arrives without its call (the call was made in an earlier turn), and the BM25 search tool is declared under its wire name `tool_search_tool_bm25` (with the key used in the SDK's documentation, `toolSearch`, both calls agree). NS: throws “Tool call not found”. S: returns the result. Both label it as the regex search tool. |
| `AI-2` | Anthropic | 1 | A citation of type `content_block_location` has no `file_id` key (Anthropic's current API reference declares the key required, so current responses most likely include it). NS: throws “Invalid JSON response”. S: returns the text, without citations, and reports a validation error per chunk. |
| `AI-3` | Anthropic | 1 | A tool call is cut off by `max_tokens`. NS: returns the call with empty arguments. S: returns no call. |

**LiteLLM 1.111.1**

| Id | Format | n | Description |
| --- | --- | --- | --- |
| `LL-1` | Gemini | 83 | Transport, `comment`: a comment line makes the stream reader buffer every later event without parsing it. The call returns an empty answer, finish reason `stop`, and no error. |
| `LL-11` | Chat | 4 | The model refuses. NS: refusal text in `message.refusal`. S: refusal lost, content empty, finish reason `stop`. |
| `LL-3` | Responses | 7 | The answer has `url_citation` annotations (web search). NS: kept. S: dropped. |
| `LL-4` | Gemini | 7 | No thinking-token count is sent. NS: `reasoning_tokens` is null. S: it is 0 (a difference of representation only). |
| `LL-5` | Responses | 6 | The answer has a `file_citation` or `container_file_citation` annotation. NS: raises. S: returns the answer. |
| `LL-6` | Responses | 4 | The output holds only MCP listing or approval items, or a local shell call. NS: raises “Unknown items”. S: returns an empty answer. |
| `LL-7` | Responses | 3 | The output has an `apply_patch` call. NS: returned as a tool call. S: dropped, and the finish reason is `stop`. |
| `LL-8` | Anthropic | 2 | Thinking is only redacted. NS: `reasoning_tokens` is null. S: it is 0, although thinking took place. |
| `LL-9` | Anthropic | 1 | A tool call's input arrives whole in the block-start event (programmatic tool calling). NS: arguments kept. S: arguments are `{}`. |
| `LL-10` | Gemini | 1 | The response counts tool-use prompt tokens. NS: `total_tokens` is the provider's total. S: recomputed as prompt plus completion, which leaves them out. |

**LangChain (`langchain-anthropic` 1.7.13, `langchain-google-genai` 4.5.4, `langchain-core` 1.8.5)**

| Id | Format | n | Description |
| --- | --- | --- | --- |
| `LC-2` | Anthropic | 28 | The response wrote to the prompt cache. NS: the cache-write count sits under per-TTL keys and `cache_creation` is 0. S: the same count sits in `cache_creation`. |
| `LC-3` | Anthropic | 18 | The final stream event carries only the output count (older recordings; every Claude 4 or later recording repeats the input count). NS: input tokens reported. S: `input_tokens` is 0. |
| `LC-5` | Gemini | 3 | A text part ends in a newline. NS: trailing newlines removed. S: kept. (A fourth affected recording is counted under LC-6.) |
| `LC-6` | Gemini | 2 | A later chunk reports a lower token count than an earlier one. NS: final counts. S: keeps the earlier, larger count. |
| `LC-7` | Responses | 1 | A function call is cut off by `max_output_tokens`. NS: an invalid tool call. S: a valid call with repaired arguments. |

**Pydantic AI 2.66.0**

| Id | Format | n | Description |
| --- | --- | --- | --- |
| `PA-3` | Anthropic | 1 | The response contains a server-side model `fallback` block (a beta feature; the input is a test fixture). NS: raises `AssertionError`. S: skips the block and returns. |

**`google-genai` 3.6.1, reached through LangChain and Pydantic AI**

| Id | Format | n | Description |
| --- | --- | --- | --- |
| `GG-1` | Gemini | 83 | Transport, `comment` and `nospace`: the stream reader accepts only lines that start with `data:` and a space, so the streamed call raises on every recording. |

## Repository layout

- `corpus/`: `streams/`, `bodies/`, `requests/`, `manifest.json`, `excluded.json`, `NOTICE.md`
- `harness/`: the replay server, the SDK runners, the comparison and analysis scripts
- `results/`: `core/`, `findings/`, `summary.json`
- `paper/`: the LaTeX source and the PDF
- `docs/`: the project page
- `repro/`: minimal reproductions of the findings

## Reproduce

The corpus is already in the repository. The next commands run the study from it.

```
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
(cd js && npm ci)
.venv/bin/python harness/server.py corpus 8787 results/logs/requests.jsonl &
./run_all.sh
.venv/bin/python harness/core_compare.py corpus results
.venv/bin/python harness/usage_conventions.py corpus results
.venv/bin/python harness/analyze.py corpus results paper/tables
(cd paper && tectonic -X compile main.tex)
.venv/bin/python harness/make_site.py
```

- `harness/harvest.py` rebuilds the corpus from the source repositories.
- `harness/derive.py` builds the equivalent bodies.
- `harness/features.py` tags content and writes the replayed request settings.

## Limits

- The non-streamed body is derived from the stream, with the provider's own accumulator, and for Gemini with the study's own merge rule. One derived body pattern (no token usage at all) caused 40 false differences, which are excluded from the results.
- Request settings are replayed for tools, thinking and token limits only. Settings that were not replayed caused 23 false differences. A second review pass caught them, and they are excluded from the results.
- The recordings come from test suites and are not a sample of production traffic, so the rates describe this corpus.
- Results hold for the SDK versions tested in early December 2026. Some causes may already be fixed.

## Licence

The code is under the MIT licence. The recordings are under the licences of their source projects, see `corpus/NOTICE.md`.

## Citation

```bibtex
@misc{ahmad2026streamparity,
  title  = {Same Response, Two Code Paths: Replay Testing of Streaming Parity in LLM SDKs},
  author = {Ahmad, Muhammad},
  year   = {2026},
  note   = {Preprint},
  doi    = {10.5281/zenodo.24734123},
  url    = {https://doi.org/10.5281/zenodo.24734123}
}
```
