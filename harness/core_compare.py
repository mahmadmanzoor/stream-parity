"""Check the metamorphic relations on the core view (see project.py).

Usage: python harness/core_compare.py <corpus_dir> <results_dir> [sdk ...]

Relations, per SDK and recording
  mode       core(not streamed)            ==  core(streamed, baseline writes)
  <variant>  core(streamed, baseline)      ==  core(streamed, same events written another way)

Control: every baseline run is done twice (`event` and `again`). A core field whose value changes between the two
identical runs is produced locally and at random (generated ids). Such a field is left out when it is random on
both sides of a relation, and counted as a difference when it is random on one side only, because then one mode
keeps the provider's value and the other replaces it.

A recording on which the SDK raises on both sides of a relation has no result to compare; it is counted as
`both_failed` and left out of the relation.

Writes <results_dir>/core/<sdk>.json and prints one table per relation.
"""
from __future__ import annotations

import collections
import functools
import json
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from project import CORE, FIELDS  # noqa: E402

VARIANTS = ["whole", "bytes", "utf8", "crlf", "comment", "nospace"]
APIS = ["oai-chat", "oai-resp", "anth", "gem"]


@functools.lru_cache(maxsize=None)
def load(results, sdk, fid, mode, variant):
    f = results / "raw" / sdk / f"{fid}.{mode}.{variant}.json"
    if not f.exists():
        return None
    return CORE[sdk](json.loads(f.read_text(encoding="utf-8")))


def short(v, n=200):
    s = json.dumps(v, ensure_ascii=False, default=str)
    return s if len(s) <= n else s[:n] + "…"


def relation(results, sdk, manifest, name):
    left_mode, right_mode, right_variant = ("json", "stream", "event") if name == "mode" else ("stream", "stream", name)
    table = {api: {f: collections.Counter() for f in FIELDS + ["any"]} for api in APIS}
    diffs = []
    for m in manifest:
        fid, api = m["id"], m["api"]
        if name == "mode" and m.get("ambiguous_body"):
            continue
        a, b = load(results, sdk, fid, left_mode, "event"), load(results, sdk, fid, right_mode, right_variant)
        if a is None or b is None:
            table[api]["any"]["missing"] += 1
            continue
        if a["error"] and a["text"] is None and b["error"] and b["text"] is None:
            # the SDK refused or failed the call on both sides, so there is no result to compare
            table[api]["any"]["both_failed"] += 1
            if a["error"] != b["error"]:
                table[api]["any"]["both_failed_differently"] += 1
            continue
        a2, b2 = load(results, sdk, fid, left_mode, "again"), load(results, sdk, fid, right_mode, "again")
        any_diff = False
        for f in FIELDS:
            rand_a = a2 is not None and a2[f] != a[f]
            rand_b = b2 is not None and b2[f] != load(results, sdk, fid, right_mode, "event")[f]
            if rand_a and rand_b:
                table[api][f]["random_both"] += 1
                continue
            table[api][f]["compared"] += 1
            if a[f] != b[f] or rand_a != rand_b:
                table[api][f]["differ"] += 1
                any_diff = True
                diffs.append({"id": fid, "api": api, "field": f, "first": short(a[f]), "second": short(b[f]),
                              "random_on_one_side": rand_a != rand_b})
        table[api]["any"]["compared"] += 1
        if any_diff:
            table[api]["any"]["differ"] += 1
    return {"table": {api: {f: dict(c) for f, c in fields.items()} for api, fields in table.items()}, "differences": diffs}


def main():
    corpus, results = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve()
    sdks = sys.argv[3:] or list(CORE)
    manifest = json.loads((corpus / "manifest.json").read_text())
    out_dir = results / os.environ.get("CORE_OUT", "core")
    out_dir.mkdir(exist_ok=True)
    for sdk in sdks:
        if not (results / "raw" / sdk).is_dir():
            continue
        out = {}
        for name in ["mode"] + VARIANTS:
            if name != "mode" and not any((results / "raw" / sdk).glob(f"*.stream.{name}.json")):
                continue
            out[name] = relation(results, sdk, manifest, name)
        (out_dir / f"{sdk}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        for name, rel in out.items():
            cells = []
            for api in APIS:
                t = rel["table"][api]
                cells.append(f"{api} {t['any'].get('differ', 0)}/{t['any'].get('compared', 0)}")
            byfield = collections.Counter(d["field"] for d in rel["differences"])
            print(f"{sdk:11s} {name:8s} " + "  ".join(cells) + "   " + " ".join(f"{k}={v}" for k, v in byfield.most_common()))


if __name__ == "__main__":
    main()
