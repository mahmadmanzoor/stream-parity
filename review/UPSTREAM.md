# Upstream status of the 20 causes

Checked on 2 December 2026. States are those shown on GitHub that day.

Version 1.0 of the paper named three causes as already reported (LL-3, LL-11, PA-3). A wider search after its release found four more (LC-2, LC-3, LC-7, GG-1). Version 1.1 corrects the sentence. No measurement changed.

## Already reported by others: the same behaviour (7)

| Cause | Report | State |
| --- | --- | --- |
| LL-3 | BerriAI/litellm pull requests [43818](https://github.com/BerriAI/litellm/pull/43818) and [45812](https://github.com/BerriAI/litellm/pull/45812); earlier [44339](https://github.com/BerriAI/litellm/pull/44339) | open; open; closed |
| LL-11 | BerriAI/litellm pull request [45423](https://github.com/BerriAI/litellm/pull/45423) | open |
| PA-3 | pydantic/pydantic-ai issue [12149](https://github.com/pydantic/pydantic-ai/issues/12149); pull request [12155](https://github.com/pydantic/pydantic-ai/pull/12155) | open; closed, not merged |
| LC-2 | langchain-ai/langchain pull request [42188](https://github.com/langchain-ai/langchain/pull/42188), opened 1 December 2026 | open |
| LC-3 | langchain-ai/langchain pull request [41743](https://github.com/langchain-ai/langchain/pull/41743), opened 7 November 2026 | open |
| LC-7 | langchain-ai/langchain issue [41285](https://github.com/langchain-ai/langchain/issues/41285), opened 17 October 2026; earlier [39275](https://github.com/langchain-ai/langchain/issues/39275) | open; closed |
| GG-1 | googleapis/python-genai pull requests [487](https://github.com/googleapis/python-genai/pull/487) (comment lines) and [2584](https://github.com/googleapis/python-genai/pull/2584) (`data:` without a space) | closed, not merged; open |

Notes:

- LC-7: the issue describes the streamed side only (arguments cut off when the stream ends are repaired into a valid call). The paper adds that the non-streamed path marks the same call invalid.
- GG-1 is the cause listed as LC-1 and PA-1 in the per-SDK findings files. It sits in Google's `google-genai` package, upstream of both SDKs.

## Related reports by others for another route or trigger (3)

| Cause | Report | State |
| --- | --- | --- |
| LL-5 | BerriAI/litellm issue [15098](https://github.com/BerriAI/litellm/issues/15098) | closed |
| LL-6 | BerriAI/litellm issues [37039](https://github.com/BerriAI/litellm/issues/37039) and [25429](https://github.com/BerriAI/litellm/issues/25429) | closed; closed |
| LL-10 | BerriAI/litellm issues [33530](https://github.com/BerriAI/litellm/issues/33530) and [47502](https://github.com/BerriAI/litellm/issues/47502) | closed; open |

## Reported from this study (3)

Filed by the author on 2 December 2026, after version 1.1 of the paper was published. The paper therefore still counts LL-5 under "related reports" and LL-7 and AI-3 under "none found".

| Cause | Report | State |
| --- | --- | --- |
| LL-5 | BerriAI/litellm issue [55699](https://github.com/BerriAI/litellm/issues/55699) | open |
| LL-7 | BerriAI/litellm issue [55700](https://github.com/BerriAI/litellm/issues/55700) | open |
| AI-3 | vercel/ai issue [25736](https://github.com/vercel/ai/issues/25736) | open |

## No report found (8)

AI-1, AI-2, LL-1, LL-4, LL-8, LL-9, LC-5, LC-6.

The search was not exhaustive. A report may exist under wording we did not try.
