"""How does each SDK count tokens? Read it off the data instead of the documentation.

Usage: python harness/usage_conventions.py <corpus_dir> <results_dir>

For every recording the provider's own usage numbers are known (they are in the body). Each SDK reports an
"input" and an "output" count. This script tests, per SDK and wire API, which combination of the provider's
numbers each reported count equals. Only recordings where the candidate formulas give different values can tell
them apart (for example an Anthropic response with cache reads), so only those are counted.

Writes <results_dir>/usage_conventions.json and prints the table.
"""
from __future__ import annotations

import collections
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from project import CORE  # noqa: E402

APIS = ["oai-chat", "oai-resp", "anth", "gem"]


def n(x):
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) else 0


def wire(api, body):
    """Provider numbers, and the candidate formulas for the SDK's input and output counts."""
    if api == "anth":
        u = body.get("usage") or {}
        i, cr, cw, o = n(u.get("input_tokens")), n(u.get("cache_read_input_tokens")), n(u.get("cache_creation_input_tokens")), n(u.get("output_tokens"))
        return ({"input_tokens": i, "input + cache_read": i + cr, "input + cache_read + cache_write": i + cr + cw},
                {"output_tokens": o})
    if api == "oai-chat":
        u = body.get("usage") or {}
        p, c = n(u.get("prompt_tokens")), n(u.get("completion_tokens"))
        cached = n((u.get("prompt_tokens_details") or {}).get("cached_tokens"))
        r = n((u.get("completion_tokens_details") or {}).get("reasoning_tokens"))
        return ({"prompt_tokens": p, "prompt - cached": p - cached}, {"completion_tokens": c, "completion - reasoning": c - r})
    if api == "oai-resp":
        u = body.get("usage") or {}
        p, c = n(u.get("input_tokens")), n(u.get("output_tokens"))
        cached = n((u.get("input_tokens_details") or {}).get("cached_tokens"))
        r = n((u.get("output_tokens_details") or {}).get("reasoning_tokens"))
        return ({"input_tokens": p, "input - cached": p - cached}, {"output_tokens": c, "output - reasoning": c - r})
    if api == "gem":
        u = body.get("usageMetadata") or {}
        p, c, t = n(u.get("promptTokenCount")), n(u.get("candidatesTokenCount")), n(u.get("thoughtsTokenCount"))
        cached, tool = n(u.get("cachedContentTokenCount")), n(u.get("toolUsePromptTokenCount"))
        return ({"prompt": p, "prompt - cached": p - cached, "prompt + tool_use_prompt": p + tool},
                {"candidates": c, "candidates + thoughts": c + t})
    raise KeyError(api)


def main():
    corpus, results = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve()
    manifest = json.loads((corpus / "manifest.json").read_text())
    table = {}
    for sdk, core in CORE.items():
        if not (results / "raw" / sdk).is_dir():
            continue
        for api in APIS:
            cell = {"input": collections.Counter(), "output": collections.Counter()}
            for m in manifest:
                if m["api"] != api:
                    continue
                f = results / "raw" / sdk / f"{m['id']}.json.event.json"
                if not f.exists():
                    continue
                view = core(json.loads(f.read_text(encoding="utf-8")))
                if not view.get("usage"):
                    continue
                body = json.loads((corpus / "bodies" / f"{m['id']}.json").read_text(encoding="utf-8"))
                for side, cands in zip(("input", "output"), wire(api, body)):
                    if len(set(cands.values())) < 2:
                        continue  # the formulas agree on this recording, so it cannot tell them apart
                    got = view["usage"][side]
                    hits = [name for name, value in cands.items() if value == got]
                    cell[side][" | ".join(hits) if hits else "none of these"] += 1
            table[f"{sdk} {api}"] = {k: dict(v) for k, v in cell.items()}
    (results / "usage_conventions.json").write_text(json.dumps(table, indent=1) + "\n")
    for key, cell in table.items():
        print(f"{key:22s} input: {cell['input']}   output: {cell['output']}")


if __name__ == "__main__":
    main()
