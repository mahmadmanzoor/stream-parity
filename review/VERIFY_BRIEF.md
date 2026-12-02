# Verification brief: try to refute the findings of a replay test of one LLM SDK

A first analyst root-caused the test violations and wrote findings. Your job is to check them as a sceptical
reviewer who gains nothing from agreeing. These findings will be published in a paper under a real person's name
and name real open-source projects, so a wrong, overstated or loosely worded claim is the failure to prevent.
Do not trust the first analyst's text: re-derive everything from the installed source and the data.

Read `TRIAGE_BRIEF.md` next to this file first (it describes the study, the files and the finding format).
The comparison that defines a violation is in `harness/core_compare.py` and `harness/project.py`; the body
derivation (the oracle) is in `harness/derive.py`; the harness for the SDK is `harness/run_<sdk>.*`.

## For every finding in `results/findings/<sdk>.json`
1. Evidence: open each cited file at the cited lines in the INSTALLED package. Does the quoted code exist there and
   does it do what the finding says? Read enough surrounding code to be sure no other branch contradicts it.
2. Data: for the smallest recording and one other recording of the finding (if it has more than one), look at the
   raw results (`results/raw/<sdk>/<id>.json.event.json` and `.stream.event.json`, or the variant file) and at the wire
   data (`corpus/streams/<id>.sse`, `corpus/bodies/<id>.json`). Does the described difference really appear, and is the
   wire condition named in `trigger` really present? Check that the listed recordings all share that condition
   (script it over all of them when the condition is mechanical).
3. Reproduce: rerun the smallest recording into `/tmp/verify_<sdk>` (command in the triage brief) and confirm the
   difference still appears. Where the mechanism names one function, call it directly if that is quick.
4. Alternative explanations: could the difference come from (a) the derived body not being what the real API sends
   (oracle), (b) a harness option (harness), (c) a dependency instead of the SDK (upstream), (d) intended and
   documented behaviour (design)? Look for documentation or code comments that say the behaviour is intended.
   If the class should change, say so.
5. Wording: is every sentence of `title`, `non_streamed`, `streamed`, `trigger` and `mechanism` literally true for
   every listed recording? Note anything that is true only for some, or that claims more than the evidence shows.
6. Scope: state precisely when a user of the SDK would hit this (which provider API, which response content, which
   SDK options), and whether current provider behaviour still produces the trigger (say "unknown" if you cannot tell).
7. Upstream: where the finding says the issue search was not done or was cut short, run
   `gh search issues --repo <owner/repo> "<keywords>" --limit 5` (and `gh search prs` likewise) and record what you find.
   Do not post or comment anywhere.

## Output
Write `results/findings/<sdk>.verified.json`: a JSON list, one object per finding, in the same order:
```
{"id": "...", "verdict": "confirmed" | "confirmed-with-corrections" | "refuted" | "cannot-verify",
 "class": "<class you conclude>", "kind": "<kind you conclude>",
 "checked": ["evidence", "data", "repro", "all-recordings-share-trigger", ...],
 "corrections": "<what must change in the wording or the counts, or empty>",
 "paper_sentence": "<one or two plain sentences, safe to print, that state the finding exactly, with the count and the trigger>",
 "when_it_matters": "<one sentence on who hits this and whether today's API still produces the trigger>",
 "upstream_issues": [{"number": 1, "title": "...", "state": "open"}],
 "notes": "<anything a careful reader should know>"}
```
Plain words, short sentences, no hype. Final message: a table (id, verdict, class, one-line correction if any) and a
list of anything refuted or changed. Under 50 lines. Only write that file and your `/tmp/verify_<sdk>` scratch.
