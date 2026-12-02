"""Build, for every recorded stream, the single JSON body that carries the same response without streaming.

Usage: python harness/derive.py <corpus_dir>

How each wire API gets its body:
  oai-resp  the `response` object inside the terminal `response.completed` / `response.incomplete` event.
            The API defines that object as the full response, so nothing is computed here.
  anth      Anthropic's own accumulator from the official Python SDK (anthropic.lib.streaming).
  oai-chat  OpenAI's own accumulator from the official Python SDK (ChatCompletionStreamState).
  gem       Google ships no accumulator, so `merge_gemini` below joins the chunks. Results on Gemini rest on it.

For anth and oai-chat an independent accumulator written from the API reference (`ref_anthropic`, `ref_chat`)
is run as well, and the two results are compared. Disagreements are written to derive_report.json.
"""
from __future__ import annotations

import copy
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import sse  # noqa: E402

CORPUS = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None


def payloads_of(fid: str) -> list[dict]:
    text = (CORPUS / "streams" / f"{fid}.sse").read_text(encoding="utf-8")
    return [json.loads(e.data) for e in sse.parse(text) if e.data.strip() != "[DONE]"]


# ---------------------------------------------------------------- OpenAI Responses

def derive_responses(payloads):
    return copy.deepcopy(payloads[-1]["response"])


OPAQUE = ("encrypted_content", "fingerprint")  # ciphertext the API re-encrypts each time it sends it


def self_check_responses(payloads):
    """Does a Responses stream agree with its own terminal response object?

    A Responses stream states most things twice: in delta events, in `output_item.done` events, and again in the
    terminal response. A recording where these disagree (seen in a few test fixtures that were shortened by hand,
    and in one where ids rotate) has no single non-streamed equivalent, so it is kept out of the mode relation.
    Returns (problems, opaque) where `opaque` counts fields that differ only in re-encrypted ciphertext.
    """
    final = payloads[-1]["response"].get("output") or []
    problems, opaque = [], 0
    done_events = [p for p in payloads if p.get("type") == "response.output_item.done"]
    if len(done_events) != len(final):
        problems.append(f"{len(done_events)} output_item.done events, {len(final)} items in the terminal response")
    for p in done_events:
        i, item = p.get("output_index"), p["item"]
        if not isinstance(i, int) or i >= len(final):
            continue
        for line in diff(item, final[i], f"output[{i}]", limit=50):
            if any(f".{k}:" in line for k in OPAQUE):
                opaque += 1
            else:
                problems.append("item event differs from terminal response at " + line.split(":")[0])
    text, args, summary = {}, {}, {}
    for p in payloads:
        t = p.get("type")
        if t == "response.output_text.delta":
            k = (p.get("output_index"), p.get("content_index"))
            text[k] = text.get(k, "") + p.get("delta", "")
        elif t == "response.function_call_arguments.delta":
            args[p.get("output_index")] = args.get(p.get("output_index"), "") + p.get("delta", "")
        elif t == "response.reasoning_summary_text.delta":
            k = (p.get("output_index"), p.get("summary_index"))
            summary[k] = summary.get(k, "") + p.get("delta", "")
    for (oi, ci), acc in text.items():
        try:
            want = final[oi]["content"][ci].get("text")
        except (IndexError, KeyError, TypeError):
            want = None
        if want != acc:
            problems.append(f"text deltas of output[{oi}].content[{ci}] do not add up to the terminal text")
    for oi, acc in args.items():
        want = final[oi].get("arguments") if oi < len(final) else None
        if want != acc:
            problems.append(f"argument deltas of output[{oi}] do not add up to the terminal arguments")
    for (oi, si), acc in summary.items():
        try:
            want = final[oi]["summary"][si].get("text")
        except (IndexError, KeyError, TypeError):
            want = None
        if want != acc:
            problems.append(f"summary deltas of output[{oi}].summary[{si}] do not add up to the terminal summary")
    return sorted(set(problems)), opaque


# ---------------------------------------------------------------- Anthropic

def official_anthropic(payloads):
    import httpx
    from anthropic.lib.streaming._beta_messages import accumulate_event

    snapshot, bufs = None, {}
    headers = httpx.Headers({})
    for p in payloads:
        if p.get("type") in ("ping",):
            continue
        snapshot = accumulate_event(event=p, current_snapshot=snapshot, json_bufs=bufs, request_headers=headers)
    return snapshot.to_dict(mode="json")


def ref_anthropic(payloads):
    """Independent reading of https://docs.anthropic.com/en/docs/build-with-claude/streaming."""
    msg, bufs = None, {}
    for p in payloads:
        t = p.get("type")
        if t == "message_start":
            msg = copy.deepcopy(p["message"])
        elif t == "content_block_start":
            block = copy.deepcopy(p["content_block"])
            while len(msg["content"]) <= p["index"]:
                msg["content"].append(None)
            msg["content"][p["index"]] = block
            if block.get("type") == "fallback" and isinstance(block.get("to"), dict) and block["to"].get("model"):
                msg["model"] = block["to"]["model"]
        elif t == "content_block_delta":
            block, d = msg["content"][p["index"]], p["delta"]
            dt = d.get("type")
            if dt == "text_delta":
                block["text"] = block.get("text", "") + d["text"]
            elif dt == "input_json_delta":
                bufs[p["index"]] = bufs.get(p["index"], "") + d["partial_json"]
            elif dt == "thinking_delta":
                block["thinking"] = block.get("thinking", "") + d["thinking"]
            elif dt == "signature_delta":
                block["signature"] = d["signature"]
            elif dt == "citations_delta":
                block["citations"] = (block.get("citations") or []) + [d["citation"]]
            elif dt == "compaction_delta":
                block["content"] = d.get("content")
                if "encrypted_content" in d:
                    block["encrypted_content"] = d["encrypted_content"]
        elif t == "content_block_stop":
            buf = bufs.get(p["index"])
            if buf:
                msg["content"][p["index"]]["input"] = json.loads(buf)
        elif t == "message_delta":
            for k, v in (p.get("delta") or {}).items():
                if k == "container" and v is None:
                    continue
                msg[k] = v
            for k, v in (p.get("usage") or {}).items():
                if v is not None:
                    msg.setdefault("usage", {})[k] = v
            for k in ("context_management", "input_transformations"):
                if p.get(k) is not None:
                    msg[k] = p[k]
    return msg


# ---------------------------------------------------------------- OpenAI Chat Completions

def official_chat(payloads):
    from openai.lib.streaming.chat import ChatCompletionStreamState
    from openai.types.chat import ChatCompletionChunk

    state = ChatCompletionStreamState()
    for p in payloads:
        state.handle_chunk(ChatCompletionChunk.construct(**p) if False else ChatCompletionChunk.model_validate(p))
    body = state.current_completion_snapshot.to_dict(mode="json")
    return _strip_sdk_only(body)


def _strip_sdk_only(body):
    """`parsed` and `parsed_arguments` are conveniences of the SDK object, not fields of the API."""
    for ch in body.get("choices", []):
        m = ch.get("message") or {}
        m.pop("parsed", None)
        for tc in m.get("tool_calls") or []:
            (tc.get("function") or {}).pop("parsed_arguments", None)
            tc.pop("index", None)
    body["object"] = "chat.completion"
    return body


def ref_chat(payloads):
    """Independent reading of https://platform.openai.com/docs/api-reference/chat-streaming."""
    first = next(p for p in payloads if p.get("id"))
    out = {k: v for k, v in first.items() if k not in ("choices", "usage", "object", "obfuscation")}
    out["object"] = "chat.completion"
    msg: dict = {}
    choice = {"index": 0, "message": msg, "finish_reason": None}
    logprobs = None
    for p in payloads:
        for k, v in p.items():
            if k not in ("choices", "object", "obfuscation", "id", "created") and v is not None:
                out[k] = v
        for c in p.get("choices") or []:
            d = c.get("delta") or {}
            for k, v in d.items():
                if k == "tool_calls":
                    calls = msg.setdefault("tool_calls", [])
                    for tc in v or []:
                        i = tc["index"]
                        while len(calls) <= i:
                            calls.append({"function": {"arguments": ""}})
                        cur = calls[i]
                        for kk, vv in tc.items():
                            if kk == "index":
                                continue
                            if kk == "function":
                                for fk, fv in (vv or {}).items():
                                    if isinstance(fv, str) and isinstance(cur["function"].get(fk), str):
                                        cur["function"][fk] += fv
                                    elif fv is not None:
                                        cur["function"][fk] = fv
                            elif vv is not None:
                                cur[kk] = vv
                elif isinstance(v, str) and isinstance(msg.get(k), str) and k != "role":
                    msg[k] += v
                elif isinstance(v, list) and isinstance(msg.get(k), list):
                    msg[k].extend(v)
                elif v is not None or k not in msg:
                    msg[k] = v
            if c.get("finish_reason"):
                choice["finish_reason"] = c["finish_reason"]
            lp = c.get("logprobs")
            if lp:
                logprobs = logprobs or {}
                for lk, lv in lp.items():
                    if isinstance(lv, list):
                        logprobs.setdefault(lk, [])
                        logprobs[lk] = (logprobs[lk] or []) + lv
                    elif lk not in logprobs:
                        logprobs[lk] = lv
    choice["logprobs"] = logprobs
    out["choices"] = [choice]
    return out


# ---------------------------------------------------------------- Gemini

def _plain_text_part(part):
    return isinstance(part.get("text"), str) and set(part) <= {"text", "thought", "thoughtSignature"}


def merge_gemini(payloads):
    """Join streamGenerateContent chunks into one generateContent body.

    Adjacent text parts of the same kind (answer text or thought text) are joined, because a non-streamed
    response carries each run of text as one part. Every other field takes the value of the last chunk that
    has it; usage counts on the stream are running totals, so the last one is the total.
    Returns (body, notes) where notes lists anything the merge had to decide.
    """
    out: dict = {}
    cand: dict | None = None
    notes = []
    grounding_seen = 0
    for p in payloads:
        for k, v in p.items():
            if k != "candidates":
                out[k] = copy.deepcopy(v)
        for c in p.get("candidates") or []:
            if cand is None:
                cand = {"content": {"parts": [], "role": "model"}}
            for k, v in c.items():
                if k == "content":
                    if isinstance(v, dict):
                        if v.get("role"):
                            cand["content"]["role"] = v["role"]
                        for part in v.get("parts") or []:
                            parts = cand["content"]["parts"]
                            last = parts[-1] if parts else None
                            if (last is not None and _plain_text_part(part) and _plain_text_part(last)
                                    and bool(part.get("thought")) == bool(last.get("thought"))
                                    and not ("thoughtSignature" in part and "thoughtSignature" in last)):
                                last["text"] += part["text"]
                                if "thoughtSignature" in part:
                                    last["thoughtSignature"] = part["thoughtSignature"]
                            else:
                                parts.append(copy.deepcopy(part))
                elif k == "groundingMetadata":
                    grounding_seen += 1
                    cand[k] = copy.deepcopy(v)
                else:
                    cand[k] = copy.deepcopy(v)
    if grounding_seen > 1:
        notes.append(f"groundingMetadata in {grounding_seen} chunks; last one kept")
    # drop empty text parts that only existed to carry nothing
    cand["content"]["parts"] = [p for p in cand["content"]["parts"] if not (_plain_text_part(p) and p["text"] == "" and "thoughtSignature" not in p)] or cand["content"]["parts"][:0]
    if not cand["content"]["parts"]:
        notes.append("no parts")
    result = {"candidates": [cand]}
    result.update(out)
    return result, notes


# ---------------------------------------------------------------- comparison helper

def diff(a, b, path="$", ignore_null=True, out=None, limit=20):
    """Paths where two JSON values differ. With ignore_null, a key that is null on one side and absent on the other is equal."""
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            av, bv = a.get(k), b.get(k)
            if ignore_null and av is None and bv is None:
                continue
            if k not in a or k not in b:
                out.append(f"{path}.{k}: only in {'A' if k in a else 'B'}")
                continue
            diff(av, bv, f"{path}.{k}", ignore_null, out, limit)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} vs {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, f"{path}[{i}]", ignore_null, out, limit)
    elif a != b or type(a) is not type(b):
        if not (isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool) and a == b):
            out.append(f"{path}: {json.dumps(a)[:80]} vs {json.dumps(b)[:80]}")
    return out


def main():
    manifest = json.loads((CORPUS / "manifest.json").read_text())
    bodies = CORPUS / "bodies"
    bodies.mkdir(exist_ok=True)
    for old in bodies.glob("*.json"):
        old.unlink()
    report = {"agree": {}, "disagree": [], "failed": [], "gemini_notes": {}}
    for m in manifest:
        fid, api = m["id"], m["api"]
        ps = payloads_of(fid)
        try:
            if api == "oai-resp":
                body = derive_responses(ps)
                problems, opaque = self_check_responses(ps)
                if problems:
                    m["ambiguous_body"] = "stream disagrees with its own terminal response: " + "; ".join(problems[:3])
                    report.setdefault("responses_self_inconsistent", {})[fid] = problems
                else:
                    m.pop("ambiguous_body", None)
                if opaque:
                    m["opaque_fields_differ"] = opaque
                    report.setdefault("responses_opaque_only", []).append(fid)
            elif api == "anth":
                body = official_anthropic(ps)
                ref = ref_anthropic(ps)
                # A stream gives the per-TTL cache-write breakdown (usage.cache_creation) only in message_start,
                # while the total (cache_creation_input_tokens) is updated in message_delta. When the two no
                # longer add up, the stream never stated the final breakdown, so the body leaves it out.
                for b in (body, ref):
                    u = b.get("usage") or {}
                    nested = u.get("cache_creation")
                    if isinstance(nested, dict) and sum(v for v in nested.values() if isinstance(v, (int, float))) != (u.get("cache_creation_input_tokens") or 0):
                        del u["cache_creation"]
                        m["stale_usage_breakdown"] = True
                if m.get("stale_usage_breakdown"):
                    report.setdefault("anthropic_stale_cache_breakdown", []).append(fid)
                d = diff(body, ref)
                if d:
                    report["disagree"].append({"id": fid, "diff": d})
                else:
                    report["agree"][api] = report["agree"].get(api, 0) + 1
            elif api == "oai-chat":
                body = official_chat(ps)
                ref = ref_chat(ps)
                d = diff(body, ref)
                if d and all(x.startswith("$.usage:") for x in d) and body.get("usage") is None and ref.get("usage"):
                    # ChatCompletionStreamState assigns `usage` from every chunk, so a chunk that follows the
                    # usage chunk (here: a moderation chunk) resets it to null. The stream did carry the usage,
                    # so the body keeps it. Counted separately in the report.
                    body["usage"] = ref["usage"]
                    report.setdefault("official_chat_usage_reset", []).append(fid)
                    report["agree"][api] = report["agree"].get(api, 0) + 1
                elif d:
                    report["disagree"].append({"id": fid, "diff": d})
                else:
                    report["agree"][api] = report["agree"].get(api, 0) + 1
            else:
                body, notes = merge_gemini(ps)
                if notes:
                    report["gemini_notes"][fid] = notes
                    m["ambiguous_body"] = "; ".join(notes)
        except Exception as e:  # noqa: BLE001
            report["failed"].append({"id": fid, "error": f"{type(e).__name__}: {e}"[:300]})
            continue
        (bodies / f"{fid}.json").write_text(json.dumps(body, ensure_ascii=False) + "\n", encoding="utf-8")
    (CORPUS / "derive_report.json").write_text(json.dumps(report, indent=1) + "\n")
    (CORPUS / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print("bodies", len(list(bodies.glob('*.json'))), "agree", report["agree"], "disagree", len(report["disagree"]),
          "failed", len(report["failed"]), "gemini notes", len(report["gemini_notes"]))
    for x in report["failed"][:10]:
        print(" FAILED", x)
    import collections
    pat = collections.Counter()
    for x in report["disagree"]:
        for line in x["diff"]:
            import re
            pat[(x["id"].split("-")[0], re.sub(r"\[\d+\]", "[]", line.split(":")[0]) + " :: " + line.split(":", 1)[1].strip()[:50])] += 1
    for k, v in pat.most_common(40):
        print(" ", v, k)


if __name__ == "__main__":
    main()
