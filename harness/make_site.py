#!/usr/bin/env python3
"""Generate docs/index.html and README.md from results/summary.json and
paper/findings_text.json. Every number is read from those files.

Usage (from the repository root): python harness/make_site.py
Standard library only.
"""
import html
import json
import re
import shutil
import sys
from pathlib import Path

DOI = "10.5281/zenodo.24734123"  # the DOI of all versions of the record; it resolves to the newest one

ROOT = Path(__file__).resolve().parent.parent
TITLE = "Same Response, Two Code Paths"
SUBTITLE = "Replay testing of streaming parity in LLM SDKs"
AUTHOR = "Muhammad Ahmad"
AUTHOR_URL = "https://mahmadmanzoor.com"
CODE_URL = "https://github.com/mahmadmanzoor/stream-parity"
PAGE_URL = "https://mahmadmanzoor.github.io/stream-parity/"
STATUS = "Preprint, not peer reviewed."
DESCRIPTION = ("Replay testing of streaming parity in LLM SDKs: the same recorded "
               "responses sent as a stream and as one JSON body through four SDKs.")

SDKS = [("aisdk", "Vercel AI SDK"), ("litellm", "LiteLLM"),
        ("langchain", "LangChain"), ("pydanticai", "Pydantic AI")]
APIS = [("oai-chat", "OpenAI Chat Completions"), ("oai-resp", "OpenAI Responses"),
        ("anth", "Anthropic Messages"), ("gem", "Gemini")]
REWRITES = ["whole", "bytes", "utf8", "crlf", "comment", "nospace"]
LEGEND = [("whole", "one write"), ("bytes", "cut at random bytes"),
          ("utf8", "cut inside multi-byte characters"), ("crlf", "CRLF line endings"),
          ("comment", "an SSE comment line before every event"),
          ("nospace", "no space after the field colon")]
REFUSAL_COLS = [("oai-chat", "json", "Chat Completions not streamed"),
                ("oai-chat", "stream", "Chat Completions streamed"),
                ("oai-resp", "json", "Responses not streamed"),
                ("oai-resp", "stream", "Responses streamed")]
REFUSAL_LEGEND = [("field", "a refusal field of the result"),
                  ("text", "the answer text"), ("lost", "nowhere in the result")]
REFUSAL_NOTE = ("Replayed without the structured-output setting of the original request. "
                "With that setting supplied, LangChain's streamed Chat Completions cell "
                "becomes field. LiteLLM's cells do not change.")
REFUSAL_VALUES = {"field", "text", "lost", "elsewhere", "raises"}

BULLETS_USE = [
    "A feature checked without streaming is not thereby checked with streaming. "
    "Refusals, citations, provider-executed tools and token counts are where the modes differed.",
    "An empty streamed answer with a normal finish reason does not prove the model said nothing.",
    "Compare usage numbers across both modes before they feed billing.",
    "A proxy or gateway that adds SSE keep-alive comments in front of Gemini breaks "
    "three of the four SDKs on that format, one of them without an error.",
]
BULLETS_LIMITS = [
    "The non-streamed body is derived from the stream, with the provider's own "
    "accumulator, and for Gemini with the study's own merge rule. One derived body "
    "pattern (no token usage at all) caused {ViolOracle} false differences, which are "
    "excluded from the results.",
    "Request settings are replayed for tools, thinking and token limits only. "
    "Settings that were not replayed caused {ViolHarness} false differences. "
    "A second review pass caught them, and they are excluded from the results.",
    "The recordings come from test suites and are not a sample of production traffic, "
    "so the rates describe this corpus.",
    "Results hold for the SDK versions tested in early December 2026. "
    "Some causes may already be fixed.",
]
REPRO = """python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
(cd js && npm ci)
.venv/bin/python harness/server.py corpus 8787 results/logs/requests.jsonl &
./run_all.sh
.venv/bin/python harness/core_compare.py corpus results
.venv/bin/python harness/usage_conventions.py corpus results
.venv/bin/python harness/analyze.py corpus results paper/tables
(cd paper && tectonic -X compile main.tex)
.venv/bin/python harness/make_site.py"""
SUMMARY_P1 = ("Applications call language models through SDKs. A provider can send a "
              "response as one JSON document or as a stream of events, and the SDK has "
              "separate code for each.")
SUMMARY_P2 = ("This study replays the same real recorded responses both ways through four "
              "SDKs (Vercel AI SDK, LiteLLM, LangChain and Pydantic AI) and checks that "
              "the two results agree. It also checks that writing the same stream to the "
              "network in six different ways changes nothing. Nothing needs to be known "
              "about the correct result: the two results only have to equal each other. "
              "Every difference was traced to the code that causes it and then checked "
              "in a second, independent pass.")


def die(msg):
    sys.exit("make_site.py: " + msg)


# ---------------------------------------------------------------- data
summary = json.loads((ROOT / "results/summary.json").read_text())
ftext = json.loads((ROOT / "paper/findings_text.json").read_text())
NUM = {k: v.replace("{,}", ",") for k, v in summary["numbers"].items()}
if any("\\" in v or "{" in v for v in NUM.values()):
    die("leftover LaTeX in numbers")
REL = summary["relations"]
REF = summary["refusals"]
PER = summary["findings"]["per_finding"]


def num(key):
    if key not in NUM:
        die("missing number " + key)
    return NUM[key]


def to_int(s):
    return int(s.replace(",", ""))


def fmt(n):
    return f"{n:,}"


MODE_ATTR = summary["findings"]["mode_attributed"]


def pct(d, c):
    return f"{100.0 * d / c:.1f}"


SDK_NUMKEY = {"aisdk": "Ai", "litellm": "Lite", "langchain": "Lang", "pydanticai": "Pyd"}
mode_rows = []   # (name, cells incl. All and rig column, sdk_n, compared, pct, rig_n)
tot_sdk = tot_rig = tot_cmp = 0
for sdk, name in SDKS:
    k = SDK_NUMKEY[sdk]
    cells = []
    sd = rig = c = 0
    for a, _ in APIS:
        r = REL[sdk]["mode"][a]
        at = MODE_ATTR[sdk][a]
        if at["sdk"] + at["harness"] + at["oracle"] != r["differ"]:
            die(f"attribution does not sum to differ for {sdk} {a}")
        cells.append(f"{fmt(at['sdk'])} / {fmt(r['compared'])}")
        sd += at["sdk"]
        rig += at["harness"] + at["oracle"]
        c += r["compared"]
    p = num(f"Mode{k}SdkPct")
    if p != pct(sd, c):
        die(f"percentage mismatch for {sdk}: {p} vs {pct(sd, c)}")
    if (fmt(sd), fmt(c)) != (num(f"Mode{k}Sdk"), num(f"Mode{k}Compared")):
        die("mode totals disagree with numbers for " + sdk)
    cells.append(f"{fmt(sd)} / {fmt(c)} ({p}%)")
    cells.append(fmt(rig))
    mode_rows.append((name, cells, sd, c, p, rig))
    tot_sdk += sd
    tot_rig += rig
    tot_cmp += c
if fmt(tot_sdk) != num("ModeSdkAll"):
    die("SDK-caused total disagrees with ModeSdkAll")
if fmt(tot_cmp) != num("ModeComparedAll"):
    die("compared total disagrees with ModeComparedAll")
if pct(tot_sdk, tot_cmp) != num("ModeSdkPctAll"):
    die("overall percentage disagrees with ModeSdkPctAll")
if tot_rig != to_int(num("ViolHarness")) + to_int(num("ViolOracle")):
    die("rig-caused total disagrees with ViolHarness + ViolOracle")
if tot_sdk + tot_rig != to_int(num("ModeDifferAll")):
    die("SDK plus rig differences disagree with ModeDifferAll")
if tot_sdk != to_int(num("ViolSdk")):
    die("SDK-caused total disagrees with ViolSdk")
if to_int(num("FindMode")) + to_int(num("FindTransport")) != to_int(num("FindAll")):
    die("finding counts disagree")
BULLETS_LIMITS = [b.replace("{ViolHarness}", num("ViolHarness")).replace("{ViolOracle}", num("ViolOracle")) for b in BULLETS_LIMITS]

transport_rows = []
for sdk, name in SDKS:
    cells = []
    for rel in REWRITES:
        total = sum(REL[sdk][rel][a]["differ"] for a, _ in APIS)
        gem = REL[sdk][rel]["gem"]["differ"]
        if total != gem:
            die(f"nonzero transport cell not all Gemini: {sdk} {rel}")
        cells.append(fmt(total))
    transport_rows.append((name, cells))
all_transport = sum(sum(REL[s][r][a]["differ"] for a, _ in APIS)
                    for s, _ in SDKS for r in REWRITES)
if fmt(all_transport) != num("TransportViolAll"):
    die("transport total disagrees with numbers")

refusal_rows = []
for sdk, name in SDKS:
    cells = []
    for api, mode, _ in REFUSAL_COLS:
        keys = list(REF[api][sdk][mode].keys())
        if not keys or not set(keys) <= REFUSAL_VALUES:
            die(f"unexpected refusal values {keys}")
        cells.append(", ".join(keys))
    refusal_rows.append((name, cells))


# ---------------------------------------------------------------- LaTeX
def tex(s, kind):
    """Convert light LaTeX. kind is 'html' or 'md'."""
    s = s.replace("\\_", "_")
    s = s.replace("\\{", "\x00").replace("\\}", "\x01")
    if kind == "html":
        s = html.escape(s, quote=False)
        s = re.sub(r"\\text(?:tt|sf)\{([^{}]*)\}", r"<code>\1</code>", s)
    else:
        s = re.sub(r"\\text(?:tt|sf)\{([^{}]*)\}", r"`\1`", s)
        s = s.replace("|", "\\|")
    s = s.replace("``", "\u201c").replace("''", "\u201d")
    s = s.replace("\x00", "{").replace("\x01", "}")
    if "\\" in s:
        die("leftover backslash after conversion: " + s)
    return s


groups = []  # (group key, heading, [(display id, format, n, desc)])
for fid in ftext["_order"]:
    key = fid.split("-")[0]
    num_part = fid.split("-")[1]
    shown_key = "GG" if fid == "LC-1" else key
    if shown_key not in ftext["_groups"]:
        die("unknown group " + shown_key)
    if fid not in PER or fid not in ftext:
        die("finding missing in data: " + fid)
    fmt_, desc = ftext[fid]
    if fid == "LC-1":
        num_part = "1"
    row = (f"{shown_key}-{num_part}", fmt_, PER[fid]["n"], desc)
    if not groups or groups[-1][0] != shown_key:
        groups.append((shown_key, ftext["_groups"][shown_key], []))
    groups[-1][2].append(row)
shown_ids = [r[0] for g in groups for r in g[2]]
if len(shown_ids) != len(set(shown_ids)):
    die("duplicate displayed ids")

doi_url = f"https://doi.org/{DOI}" if DOI else ""
BIB = ["@misc{ahmad2026streamparity,",
       "  title  = {Same Response, Two Code Paths: Replay Testing of Streaming Parity in LLM SDKs},",
       "  author = {Ahmad, Muhammad},",
       "  year   = {2026},",
       "  note   = {Preprint}" + ("," if DOI else "")]
if DOI:
    BIB += [f"  doi    = {{{DOI}}},", f"  url    = {{{doi_url}}}"]
BIB.append("}")
BIB = "\n".join(BIB)

TILES = [
    (num("Streams"), "recorded streams"),
    (num("Repos"), "open-source projects they come from"),
    (num("Sdks"), "SDKs tested"),
    (num("RunsTotal"), "SDK runs"),
    (f"{num('ModeSdkAll')} of {num('ModeComparedAll')}",
     f"stream versus non-stream comparisons where the SDK gives two different results ({num('ModeSdkPctAll')}%)"),
    (f"{num('TransportViolAll')} of {num('TransportRunsAll')}", "transport runs that differ"),
    (num("FindAll"), "distinct causes traced to code"),
]

# ---------------------------------------------------------------- HTML
CSS = """\
:root { --paper:#F3F6F8; --ink:#14233A; --soft:#4C5C70; --line:#CBD5DE; --copy:#0F6E8C; --clean:#D6DFE6; --panel:#FFFFFF; }
@media (prefers-color-scheme: dark) { :root { --paper:#10192A; --ink:#E9EEF3; --soft:#A7B5C4; --line:#2E3D52; --copy:#4FB7D6; --clean:#26344A; --panel:#17233A; } }
* { box-sizing:border-box; }
html { -webkit-text-size-adjust:100%; }
body { margin:0; background:var(--paper); color:var(--ink); font:18px/1.62 "Source Serif 4",Georgia,serif; }
main { max-width:1040px; margin:0 auto; padding:56px 24px 88px; }
.col { max-width:680px; }
h1,h2,h3,.btn,th,caption,figcaption,.who,.status,.tile { font-family:"Libre Franklin",system-ui,sans-serif; }
h1 { font-size:clamp(34px,6.2vw,62px); line-height:1.06; letter-spacing:-.02em; font-weight:700; margin:0 0 12px; max-width:15ch; }
.sub { font-size:clamp(19px,2.4vw,24px); line-height:1.35; color:var(--soft); margin:0 0 20px; max-width:34ch; }
.who { font-size:15px; color:var(--soft); margin:0 0 6px; }
.who a { color:inherit; }
.status { font-size:15px; color:var(--soft); margin:0 0 24px; }
.links { display:flex; flex-wrap:wrap; gap:10px; margin:0 0 48px; padding:0; list-style:none; }
.btn { display:inline-block; padding:10px 18px; border:1.5px solid var(--ink); border-radius:4px; color:var(--ink); text-decoration:none; font-size:15px; font-weight:500; }
.btn:hover { background:var(--ink); color:var(--paper); }
.btn.main { background:var(--ink); color:var(--paper); }
.btn.main:hover { background:var(--copy); border-color:var(--copy); }
a { color:var(--copy); }
a:focus-visible { outline:3px solid var(--copy); outline-offset:2px; }
h2 { font-size:25px; line-height:1.2; letter-spacing:-.01em; margin:60px 0 12px; }
h3 { font-size:17px; line-height:1.3; font-weight:700; margin:32px 0 4px; }
p { margin:0 0 16px; }
.diagram { display:block; width:100%; height:auto; margin:8px 0 0; max-width:760px; }
.diagram .box { fill:var(--panel); stroke:var(--ink); stroke-width:1.5; }
.diagram .goal { fill:var(--ink); stroke:var(--ink); stroke-width:1.5; }
.diagram text { font:500 17px "Libre Franklin",system-ui,sans-serif; fill:var(--ink); }
.diagram .goal-t { fill:var(--paper); }
.diagram .lbl { font-size:15px; fill:var(--soft); }
.diagram .arrow { stroke:var(--copy); stroke-width:2; fill:none; }
.diagram .head { fill:var(--copy); }
.tiles { display:grid; grid-template-columns:repeat(auto-fill,minmax(190px,1fr)); gap:12px; margin:20px 0 8px; padding:0; list-style:none; }
.tile { background:var(--panel); border:1px solid var(--line); border-radius:4px; padding:14px 16px; }
.tile b { display:block; font-size:26px; line-height:1.15; font-weight:700; letter-spacing:-.01em; font-variant-numeric:tabular-nums; }
.tile span { display:block; font-size:14px; line-height:1.35; color:var(--soft); margin-top:4px; }
table { border-collapse:collapse; width:100%; margin:20px 0 8px; font-size:16px; font-variant-numeric:tabular-nums; }
caption { text-align:left; font-size:14px; color:var(--soft); padding-bottom:8px; line-height:1.4; }
th,td { padding:7px 12px 7px 0; border-bottom:1px solid var(--line); text-align:right; }
th { font-size:14px; font-weight:500; }
th:first-child { text-align:left; }
thead th { font-weight:700; vertical-align:bottom; border-bottom:1.5px solid var(--ink); }
.find td, .find th { text-align:left; vertical-align:top; }
.find td:nth-child(3) { text-align:right; }
.find td:first-child, .find th:first-child, .find td:nth-child(2) { white-space:nowrap; }
.find td:nth-child(3), .find thead th:nth-child(3) { text-align:right; }
.note { font:15px/1.45 "Libre Franklin",system-ui,sans-serif; color:var(--soft); margin:8px 0 16px; max-width:68ch; }
ul.plain { padding-left:22px; margin:0 0 16px; }
ul.plain li { margin:0 0 10px; }
pre { background:var(--panel); border:1px solid var(--line); border-radius:4px; padding:14px 16px; overflow-x:auto; font:14px/1.5 ui-monospace,Menlo,monospace; }
code { font:.88em ui-monospace,Menlo,monospace; }
.wide { overflow-x:auto; -webkit-overflow-scrolling:touch; }
footer { margin-top:64px; padding-top:18px; border-top:1px solid var(--line); font-size:15px; color:var(--soft); }
@media (max-width:560px) { body { font-size:17px; } main { padding:36px 16px 64px; } .links { margin-bottom:36px; } }
"""


def e(s):
    return html.escape(str(s), quote=True)


def table(caption, head, rows, cls="", first_head="", min_width=None):
    out = []
    style = f' style="min-width:{min_width}px"' if min_width else ""
    out.append('<div class="wide" tabindex="0" role="region" aria-label="' + e(caption) + '">')
    out.append(f'<table class="{cls}"{style}>' if cls or style else "<table>")
    out.append(f"<caption>{e(caption)}</caption>")
    out.append("<thead><tr>" + f'<th scope="col">{e(first_head)}</th>' +
               "".join(f'<th scope="col">{h}</th>' for h in head) + "</tr></thead>")
    out.append("<tbody>")
    for name, cells in rows:
        out.append(f'<tr><th scope="row">{e(name)}</th>' +
                   "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    out.append("</tbody></table></div>")
    return "\n".join(out)


def diagram():
    return """<svg class="diagram" viewBox="0 0 830 250" role="img" aria-label="A recorded stream goes to a replay server. The server sends it to an SDK as a stream and as one JSON body. The two SDK results are compared: same result?">
<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
<rect class="box" x="4" y="95" width="150" height="60" rx="4"/><text x="79" y="130" text-anchor="middle">Recorded stream</text>
<path class="arrow" d="M154 125H196" marker-end="url(#ah)"/>
<rect class="box" x="200" y="95" width="130" height="60" rx="4"/><text x="265" y="130" text-anchor="middle">Replay server</text>
<path class="arrow" d="M330 112L428 48" marker-end="url(#ah)"/>
<path class="arrow" d="M330 138L428 202" marker-end="url(#ah)"/>
<text class="lbl" x="366" y="64" text-anchor="end">as a stream</text>
<text class="lbl" x="366" y="196" text-anchor="end">as one JSON body</text>
<rect class="box" x="432" y="18" width="200" height="60" rx="4"/><text x="532" y="53" text-anchor="middle">SDK streaming call</text>
<rect class="box" x="432" y="172" width="200" height="60" rx="4"/><text x="532" y="207" text-anchor="middle">SDK non-streaming call</text>
<path class="arrow" d="M632 60L690 100" marker-end="url(#ah)"/>
<path class="arrow" d="M632 190L690 150" marker-end="url(#ah)"/>
<rect class="goal" x="694" y="95" width="132" height="60" rx="4"/><text class="goal-t" x="760" y="130" text-anchor="middle">Same result?</text>
</svg>"""


def build_html():
    p = []
    a = p.append
    a("<!doctype html>")
    a('<html lang="en">')
    a("<head>")
    a('<meta charset="utf-8">')
    a('<meta name="viewport" content="width=device-width, initial-scale=1">')
    a(f"<title>{e(TITLE)}</title>")
    a(f'<meta name="description" content="{e(DESCRIPTION)}">')
    # Link preview for chat apps and social sites. docs/og.png is the method figure, 1600 x 838.
    a('<meta property="og:type" content="website">')
    a(f'<meta property="og:title" content="{e(TITLE)}: {e(SUBTITLE)}">')
    a(f'<meta property="og:description" content="{e(DESCRIPTION)}">')
    a(f'<meta property="og:url" content="{e(PAGE_URL)}">')
    a(f'<meta property="og:image" content="{e(PAGE_URL)}og.png">')
    a('<meta property="og:image:width" content="1600">')
    a('<meta property="og:image:height" content="838">')
    a('<meta name="twitter:card" content="summary_large_image">')
    a('<link rel="preconnect" href="https://fonts.googleapis.com">')
    a('<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>')
    a('<link href="https://fonts.googleapis.com/css2?family=Libre+Franklin:wght@500;700&family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;1,8..60,400&display=swap" rel="stylesheet">')
    a("<style>")
    a(CSS.rstrip())
    a("</style>")
    a("</head>")
    a("<body>")
    a("<main>")
    a(f"<h1>{e(TITLE)}</h1>")
    a(f'<p class="sub">{e(SUBTITLE)}</p>')
    a(f'<p class="who">{e(AUTHOR)}. <a href="{AUTHOR_URL}">mahmadmanzoor.com</a></p>')
    a(f'<p class="status">{e(STATUS)}</p>')
    a('<ul class="links">')
    a('<li><a class="btn main" href="paper.pdf">Paper (PDF)</a></li>')
    if DOI:
        a(f'<li><a class="btn" href="{e(doi_url)}">DOI</a></li>')
    a(f'<li><a class="btn" href="{CODE_URL}">Code and data</a></li>')
    a("</ul>")
    a('<div class="col">')
    a("<h2>Summary</h2>")
    a(f"<p>{e(SUMMARY_P1)}</p>")
    a(f"<p>{e(SUMMARY_P2)}</p>")
    a("</div>")
    a("<h2>How it works</h2>")
    a(diagram())
    a('<p class="note">Each recorded stream is replayed twice. Both calls go to the same SDK, and the two results are compared.</p>')
    a("<h2>Key numbers</h2>")
    a('<ul class="tiles">')
    for big, label in TILES:
        a(f'<li class="tile"><b>{e(big)}</b><span>{e(label)}</span></li>')
    a("</ul>")

    a("<h2>Stream versus non-stream</h2>")
    a(table("Recordings where the SDK returns two different results for the same response, out of those compared.",
            [e(n) for _, n in APIS] + ["All", "Caused by the test rig"],
            [(r[0], r[1]) for r in mode_rows], first_head="SDK", min_width=760))
    a(f'<p class="note">A further {e(num("ViolRig"))} differences were caused by the test rig, not by the SDK, '
      f'and are not counted above. {e(num("ViolHarness"))} came from settings of the original requests that the rig '
      "did not replay (beta features for Anthropic, structured output for OpenAI, one web-search option); they "
      f'disappear when the setting is supplied. {e(num("ViolOracle"))} came from streams recorded without token usage: '
      "the body derived from them has no usage either, which OpenAI's real non-streaming endpoint always sends. "
      "On those, LiteLLM reports zero tokens when not streaming and a local estimate when streaming.</p>")

    a("<h2>Same stream, written differently</h2>")
    a(table("Recordings whose result differs from the one written in a single piece, summed over the four APIs.",
            [r for r in REWRITES], transport_rows, first_head="SDK", min_width=560))
    a('<p class="note">' + "; ".join(f"<code>{r}</code>: {e(t)}" for r, t in LEGEND) + ".</p>")
    a('<p class="note">Every nonzero cell is the Gemini recordings.</p>')

    a("<h2>Where an OpenAI refusal ends up</h2>")
    a(table("Where each SDK puts a refusal from the OpenAI APIs.",
            [e(c) for _, _, c in REFUSAL_COLS], refusal_rows, first_head="SDK", min_width=640))
    a('<p class="note">' + "; ".join(f"<code>{r}</code>: {e(t)}" for r, t in REFUSAL_LEGEND) + ".</p>")
    a(f'<p class="note">{e(REFUSAL_NOTE)}</p>')

    a("<h2>What was found</h2>")
    a('<p class="note">NS is the non-streamed result, S the streamed result of the same response.</p>')
    for _, heading, rows in groups:
        a(f"<h3>{tex(heading, 'html')}</h3>")
        body = []
        for fid, fm, n, desc in rows:
            body.append(f'<tr><th scope="row">{e(fid)}</th><td>{e(fm)}</td><td>{e(n)}</td><td>{tex(desc, "html")}</td></tr>')
        a('<div class="wide"><table class="find" style="min-width:560px">')
        a('<thead><tr><th scope="col">Id</th><th scope="col">Format</th><th scope="col">n</th><th scope="col">Description</th></tr></thead>')
        a("<tbody>" + "".join(body) + "</tbody></table></div>")

    a('<div class="col">')
    a("<h2>If you build on these SDKs</h2>")
    a('<ul class="plain">' + "".join(f"<li>{e(b)}</li>" for b in BULLETS_USE) + "</ul>")
    a("<h2>Limits</h2>")
    a('<ul class="plain">' + "".join(f"<li>{e(b)}</li>" for b in BULLETS_LIMITS) + "</ul>")
    a("<h2>Reproduce</h2>")
    a("<pre><code>" + e(REPRO) + "</code></pre>")
    a("<h2>Cite</h2>")
    a("<pre><code>" + e(BIB) + "</code></pre>")
    a(f"<footer>{e(STATUS)}</footer>")
    a("</div>")
    a("</main>")
    a("</body>")
    a("</html>")
    return "\n".join(p) + "\n"


# ---------------------------------------------------------------- README
def md_table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(" --- " for _ in head) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def build_readme():
    L = []
    a = L.append
    a(f"# {TITLE}")
    a("")
    a(f"*{SUBTITLE}*")
    a("")
    a(f"{SUMMARY_P1} {SUMMARY_P2}")
    a("")
    links = ["[Paper (PDF)](docs/paper.pdf)", f"[Project page]({PAGE_URL})"]
    if DOI:
        links.append(f"[DOI]({doi_url})")
    a(" | ".join(links))
    a("")
    a("This is a preprint and has not been peer reviewed.")
    a("")
    a("Version 1.1 (2 December 2026) corrects the list of causes that were already reported "
      "upstream: seven, where version 1.0 named three. See `review/UPSTREAM.md`. "
      "Version 1.2 edits the acknowledgment. No measurement changed.")
    a("")
    a("## Main results")
    a("")
    rows = [(label[0].upper() + label[1:], big) for big, label in TILES]
    for n, _, sd, c, p, rig in mode_rows:
        rows.append((f"{n}: stream versus non-stream, SDK-caused / compared",
                     f"{fmt(sd)} / {fmt(c)} ({p}%)"))
        rows.append((f"{n}: stream versus non-stream, caused by the test rig", fmt(rig)))
    a(md_table(["Measure", "Value"], rows))
    a("")
    a(f"Writing the same stream to the network in six different ways changed the result "
      f"in {num('TransportViolAll')} of {num('TransportRunsAll')} runs. "
      "Every nonzero cell is a Gemini recording.")
    a("")
    a("## Findings")
    a("")
    a("NS is the non-streamed result, S the streamed result of the same response.")
    for _, heading, rws in groups:
        a("")
        a(f"**{tex(heading, 'md')}**")
        a("")
        a(md_table(["Id", "Format", "n", "Description"],
                   [(f"`{fid}`", fm, n, tex(d, "md")) for fid, fm, n, d in rws]))
    a("")
    a("## Repository layout")
    a("")
    a("- `corpus/`: `streams/`, `bodies/`, `requests/`, `manifest.json`, `excluded.json`, `NOTICE.md`")
    a("- `harness/`: the replay server, the SDK runners, the comparison and analysis scripts")
    a("- `results/`: `core/`, `findings/`, `summary.json`")
    a("- `paper/`: the LaTeX source and the PDF")
    a("- `docs/`: the project page")
    a("- `repro/`: minimal reproductions of the findings")
    a("")
    a("## Reproduce")
    a("")
    a("The corpus is already in the repository. The next commands run the study from it.")
    a("")
    a("```")
    a(REPRO)
    a("```")
    a("")
    a("- `harness/harvest.py` rebuilds the corpus from the source repositories.")
    a("- `harness/derive.py` builds the equivalent bodies.")
    a("- `harness/features.py` tags content and writes the replayed request settings.")
    a("")
    a("## Limits")
    a("")
    for b in BULLETS_LIMITS:
        a(f"- {b}")
    a("")
    a("## Licence")
    a("")
    a("The code is under the MIT licence. The recordings are under the licences of their "
      "source projects, see `corpus/NOTICE.md`.")
    a("")
    a("## Citation")
    a("")
    a("```bibtex")
    a(BIB)
    a("```")
    return "\n".join(L) + "\n"


def main():
    page = build_html()
    readme = build_readme()
    for name, text in (("index.html", page), ("README.md", readme)):
        if "\u2014" in text:
            die("em dash in " + name)
        if "{,}" in text or re.search(r"\\(text|_)", text):
            die("leftover LaTeX in " + name)
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "index.html").write_text(page, encoding="utf-8")
    (ROOT / "README.md").write_text(readme, encoding="utf-8")
    pdf = ROOT / "paper/main.pdf"
    if pdf.exists():
        shutil.copyfile(pdf, docs / "paper.pdf")
    print("wrote docs/index.html and README.md" + (" and docs/paper.pdf" if pdf.exists() else ""))


if __name__ == "__main__":
    main()
