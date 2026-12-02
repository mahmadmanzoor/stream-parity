"""Print the differences recorded for one recording. Usage: python harness/show.py <results_dir> <sdk> <relation> <id> [max]"""
import json, sys
res, sdk, rel, fid = sys.argv[1:5]
n = int(sys.argv[5]) if len(sys.argv) > 5 else 40
d = json.load(open(f"{res}/diffs/{sdk}.{rel}.json"))
for x in d["per_recording"].get(fid, [])[:n]:
    print(f"{x['kind']:20s} {x['path']}\n      first : {x['first']}\n      second: {x['second']}")
