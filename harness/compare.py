"""Compare the results of the runs and group every difference by where it sits in the result object.

Usage: python harness/compare.py <corpus_dir> <results_dir> [sdk ...]

Relations checked, per SDK and recording:
  mode       non-streamed result (json.event)  vs  streamed result (stream.event)
  <variant>  streamed result, baseline writes (stream.event)  vs  same stream written another way (stream.<variant>)

Writes <results_dir>/diffs/<sdk>.<relation>.json: for every recording the list of differing paths, plus a cluster
table (path pattern -> recordings). Nothing is judged here; `triage.json` assigns clusters to findings.
"""
from __future__ import annotations

import collections
import difflib
import json
import pathlib
import re
import sys

CORPUS = pathlib.Path(sys.argv[1]).resolve()
RESULTS = pathlib.Path(sys.argv[2]).resolve()
SDKS = sys.argv[3:] or ["aisdk", "litellm", "langchain", "pydanticai"]
VARIANTS = ["whole", "bytes", "utf8", "crlf", "comment", "nospace"]


def signature(x):
    """What kind of element this is, for lining up two lists of parts. Not its content."""
    if isinstance(x, dict):
        for key in ("type", "part_kind", "kind", "role"):
            if isinstance(x.get(key), str):
                extra = x.get("kind") if key == "type" and isinstance(x.get("kind"), str) else None
                return f"{x[key]}/{extra}" if extra else x[key]
        return "{" + ",".join(sorted(x)[:6]) + "}"
    return type(x).__name__


def walk(a, b, path, out, limit=400):
    """Append (path, kind, a, b) for every place where two JSON values differ.

    Lists of objects are lined up by element kind first (difflib), so one extra element is reported as one
    extra element and does not shift every element after it.
    """
    if len(out) >= limit:
        return
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in b:
                out.append((f"{path}.{k}", "only_first", a[k], None))
            elif k not in a:
                out.append((f"{path}.{k}", "only_second", None, b[k]))
            else:
                walk(a[k], b[k], f"{path}.{k}", out, limit)
    elif isinstance(a, list) and isinstance(b, list):
        if any(isinstance(x, dict) for x in a + b):
            sa, sb = [signature(x) for x in a], [signature(x) for x in b]
            for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, sa, sb, autojunk=False).get_opcodes():
                if op == "equal" or (op == "replace" and i2 - i1 == j2 - j1):
                    for i, j in zip(range(i1, i2), range(j1, j2)):
                        if sa[i] == sb[j]:
                            walk(a[i], b[j], f"{path}[{i}]", out, limit)
                        else:
                            out.append((f"{path}[{i}]<{sa[i]}>", "element_only_first", a[i], None))
                            out.append((f"{path}[{j}]<{sb[j]}>", "element_only_second", None, b[j]))
                else:
                    for i in range(i1, i2):
                        out.append((f"{path}[{i}]<{sa[i]}>", "element_only_first", a[i], None))
                    for j in range(j1, j2):
                        out.append((f"{path}[{j}]<{sb[j]}>", "element_only_second", None, b[j]))
        else:
            if len(a) != len(b):
                out.append((path, "length", len(a), len(b)))
            for i, (x, y) in enumerate(zip(a, b)):
                walk(x, y, f"{path}[{i}]", out, limit)
    else:
        same = a == b and (type(a) is type(b) or (isinstance(a, (int, float)) and isinstance(b, (int, float))
                                                  and not isinstance(a, bool) and not isinstance(b, bool)))
        if not same:
            out.append((path, "value", a, b))


def pattern(path: str) -> str:
    return re.sub(r"\[\d+\]", "[]", path)


def short(v, n=140):
    s = json.dumps(v, ensure_ascii=False, default=str)
    return s if len(s) <= n else s[:n] + "…"


def load(sdk, fid, mode, variant):
    f = RESULTS / "raw" / sdk / f"{fid}.{mode}.{variant}.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text(encoding="utf-8"))
    if "error" in d:
        return {"$raised": d["error"]}
    out = d.get("result")
    if "streamError" in d:
        out = {"$streamError": d["streamError"], **(out or {})}
    return out


def compare(sdk, relation, manifest):
    first_key = ("json", "event") if relation == "mode" else ("stream", "event")
    second_key = ("stream", "event") if relation == "mode" else ("stream", relation)
    per_recording, clusters = {}, collections.defaultdict(list)
    missing = 0
    for m in manifest:
        fid = m["id"]
        if relation == "mode" and m.get("ambiguous_body"):
            continue  # the derived body is not unique for these; see the manifest
        a, b = load(sdk, fid, *first_key), load(sdk, fid, *second_key)
        if a is None or b is None:
            missing += 1
            continue
        diffs = []
        walk(a, b, "$", diffs)
        per_recording[fid] = [{"path": p, "kind": k, "first": short(x), "second": short(y)} for p, k, x, y in diffs]
        for p, k, _x, _y in diffs:
            key = f"{m['api']} | {pattern(p)} | {k}"
            if fid not in clusters[key]:
                clusters[key].append(fid)
    out = {
        "sdk": sdk, "relation": relation, "compared": len(per_recording), "missing": missing,
        "recordings_with_difference": sum(1 for v in per_recording.values() if v),
        "clusters": {k: {"count": len(v), "examples": v[:5]} for k, v in sorted(clusters.items(), key=lambda kv: -len(kv[1]))},
        "per_recording": {k: v for k, v in per_recording.items() if v},
    }
    (RESULTS / "diffs").mkdir(exist_ok=True)
    (RESULTS / "diffs" / f"{sdk}.{relation}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return out


def main():
    manifest = json.loads((CORPUS / "manifest.json").read_text())
    for sdk in SDKS:
        if not (RESULTS / "raw" / sdk).is_dir():
            continue
        for relation in ["mode"] + VARIANTS:
            if relation != "mode" and not any((RESULTS / "raw" / sdk).glob(f"*.stream.{relation}.json")):
                continue
            out = compare(sdk, relation, manifest)
            by_api = collections.Counter(fid.split("-")[0] + "-" + fid.split("-")[1] if fid.startswith("oai") else fid.split("-")[0] for fid in out["per_recording"])
            print(f"{sdk:11s} {relation:8s} compared {out['compared']:5d}  differ {out['recordings_with_difference']:5d}  clusters {len(out['clusters']):4d}  {dict(by_api)}")


if __name__ == "__main__":
    main()
