# Where the recordings come from

The files in `streams/` are recorded provider responses taken from the test suites of the open-source projects below, at the commits shown. They were not recorded by this study. Each project keeps them under its own licence, and they are redistributed here under those licences; the licence texts are in `LICENSES/`.

| Repository | Commit | Streams | Licence | Licence text |
|---|---|---|---|---|
| [pydantic/pydantic-ai](https://github.com/pydantic/pydantic-ai) | `a654dd2dd5a2` | 468 | MIT | `LICENSES/pydantic-ai.txt` |
| [Mirascope/mirascope](https://github.com/Mirascope/mirascope) | `13a9d7ec3cf7` | 432 | MIT | `LICENSES/mirascope.txt` |
| [traceloop/openllmetry](https://github.com/traceloop/openllmetry) | `b870d8afabc4` | 73 | Apache-2.0 | `LICENSES/openllmetry.txt` |
| [langchain-ai/langchain](https://github.com/langchain-ai/langchain) | `f52d748abe5d` | 71 | MIT | `LICENSES/langchain.txt` |
| [vercel/ai](https://github.com/vercel/ai) | `cb13b4432936` | 63 | Apache-2.0 | `LICENSES/ai.txt` |
| [simonw/llm-anthropic](https://github.com/simonw/llm-anthropic) | `30d4d939c4b4` | 32 | Apache-2.0 | `LICENSES/llm-anthropic.txt` |
| [open-telemetry/opentelemetry-python-contrib](https://github.com/open-telemetry/opentelemetry-python-contrib) | `8a2edd6f1fcb` | 19 | Apache-2.0 | `LICENSES/otel-contrib.txt` |

## What was changed

- Each stream is stored as the list of server-sent events it carried, written with LF line endings. For `vercel/ai`, whose fixture files hold one JSON chunk per line, the event framing was rebuilt.
- `bodies/` and `requests/` are derived files made by this study (`harness/derive.py`, `harness/features.py`). `requests/` holds the tool declarations, thinking settings and token limit of the recorded request; prompt content is removed.
- `manifest.json` gives, for every stream, the repository, commit, file path and position inside that file it was taken from. `excluded.json` lists the recordings that were left out and why.

Recordings can contain model output, test prompts and request identifiers. They contain no API keys: request headers are not stored.
