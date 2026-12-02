# How the findings were reviewed

Every recording that violated a relation was traced to a cause in two passes.

1. `TRIAGE_BRIEF.md`: the first pass. It groups the differing recordings by root cause, cites the code in the installed SDK version, and reproduces each cause on its smallest recording. Its output is `results/findings/<sdk>.json`.
2. `VERIFY_BRIEF.md`: the second pass, run independently and asked to refute the first. Its output is `results/findings/<sdk>.verified.json`, which overrides the first pass where they disagree.

The second pass changed the class of two causes from "SDK" to "harness" (LC-4 and LC-8; PA-2 was already classed that way in the first pass) and corrected the wording or the cited code of several others. A third, paper-level review then moved one more cause (LL-2) from "SDK" to "oracle", because it depends on a derived body the provider would not send; that decision is recorded in the `adjudication` field of `results/findings/litellm.verified.json`. The paper reports only causes that all passes attribute to the SDK or to a dependency.

Both passes were carried out by AI coding assistants following these briefs, and their output was checked against the data by the scripts in `harness/` (every differing recording is assigned to exactly one cause; `harness/analyze.py` fails if the counts do not add up).

## Upstream status

Both passes also searched each project for an existing report of every cause and recorded what they found in the `upstream_issues` field. That search missed four causes. A later check on 2 December 2026, after version 1.0 of the paper, found reports for LC-2, LC-3, LC-7 and GG-1. `UPSTREAM.md` lists the upstream status of every cause and replaces the `upstream_issues` fields, which are kept as they were written.
