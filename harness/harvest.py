"""Collect recorded provider streams from the test suites of open-source SDKs into one corpus.

Usage: python harness/harvest.py <third_party_dir> <corpus_dir>

Sources are recordings of real API traffic that open-source projects keep for their own tests; see SOURCES below.
vercel/ai stores one JSON chunk per line; every other project stores HTTP cassettes (vcrpy or a close variant).

Every stream is stored as the list of SSE events it carried. Streams are de-duplicated by content, checked for
completeness, and written with a manifest that records where each one came from and why any was left out.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import pathlib
import re
import subprocess
import sys

import yaml

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import sse  # noqa: E402

TP = pathlib.Path(sys.argv[1]).resolve()
OUT = pathlib.Path(sys.argv[2]).resolve()

URI_API = [
    ("oai-chat", re.compile(r"^https://api\.openai\.com/v1/chat/completions(\?|$)")),
    ("oai-resp", re.compile(r"^https://api\.openai\.com/v1/responses(\?|$)")),
    ("anth", re.compile(r"^https://api\.anthropic\.com/v1/messages(\?|$)")),
    ("gem", re.compile(r"^https://generativelanguage\.googleapis\.com/v1(beta|alpha)?/models/[^/:]+:streamGenerateContent")),
]


def commit_of(repo: pathlib.Path) -> str:
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def sniff_api(events: list[sse.Event]) -> str | None:
    """Wire API of a stream, from its first JSON payload."""
    for e in events:
        if e.data.strip() == "[DONE]":
            continue
        try:
            d = json.loads(e.data)
        except json.JSONDecodeError:
            return None
        if not isinstance(d, dict):
            return None
        t = d.get("type")
        if d.get("object") == "chat.completion.chunk":
            return "oai-chat"
        if isinstance(t, str) and t.startswith("response."):
            return "oai-resp"
        if t in ("message_start", "ping") or (isinstance(t, str) and t.startswith(("content_block", "message_"))):
            return "anth"
        if "candidates" in d or "usageMetadata" in d or "promptFeedback" in d:
            return "gem"
        return None
    return None


# ---------------------------------------------------------------- completeness checks

def model_of(api: str, payloads: list) -> str | None:
    """The model name the provider reported in the stream. Harnesses send it back as the requested model."""
    if api == "anth":
        return next((p["message"].get("model") for p in payloads if p.get("type") == "message_start"), None)
    if api == "oai-resp":
        return payloads[-1]["response"].get("model")
    if api == "oai-chat":
        return next((p["model"] for p in payloads if p.get("model")), None)
    if api == "gem":
        return next((p["modelVersion"] for p in reversed(payloads) if p.get("modelVersion")), None)
    return None


DEFAULT_MODEL = {"anth": "claude-sonnet-4-5", "oai-resp": "gpt-5", "oai-chat": "gpt-5", "gem": "gemini-2.5-flash"}


def check(api: str, payloads: list) -> str | None:
    """Return None when the stream is a complete, successful, single-answer stream; otherwise the reason it is not."""
    if not payloads:
        return "empty"
    if any(not isinstance(p, dict) for p in payloads):
        return "non-object payload"
    if api == "anth":
        types = [p.get("type") for p in payloads]
        if "error" in types:
            return "error event"
        if types[0] != "message_start" and types[:2] != ["ping", "message_start"]:
            return "does not start with message_start"
        if types.count("message_start") != 1:
            return "more than one message"
        if "message_stop" not in types:
            return "no message_stop"
        if "message_delta" not in types:
            return "no message_delta"
        return None
    if api == "oai-resp":
        types = [p.get("type") for p in payloads]
        if "error" in types or "response.failed" in types:
            return "error event"
        if types[-1] not in ("response.completed", "response.incomplete"):
            return "no terminal response event"
        if not isinstance(payloads[-1].get("response"), dict):
            return "terminal event has no response"
        return None
    if api == "oai-chat":
        if any("error" in p for p in payloads):
            return "error event"
        finish = [c.get("finish_reason") for p in payloads for c in p.get("choices") or [] if c.get("finish_reason")]
        if not finish:
            return "no finish_reason"
        if any(c.get("index", 0) != 0 for p in payloads for c in p.get("choices") or []):
            return "more than one choice"
        return None
    if api == "gem":
        if any("error" in p for p in payloads):
            return "error event"
        cands = [c for p in payloads for c in p.get("candidates") or []]
        if not cands:
            return "no candidates"
        if any(c.get("index", 0) != 0 for c in cands):
            return "more than one candidate"
        if not any(c.get("finishReason") for c in cands):
            return "no finishReason"
        if any(c.get("finishReason") == "CONTINUATION" for c in cands):
            return "asks for a follow-up request"  # a replay cannot answer the follow-up, so the SDK would loop
        for c in cands:
            for part in (c.get("content") or {}).get("parts") or []:
                fc = part.get("functionCall")
                if isinstance(fc, dict) and ("partialArgs" in fc or "willContinue" in fc):
                    return "streamed function-call arguments"
        return None
    return "unknown api"


# ---------------------------------------------------------------- readers

def from_ai_chunks(path: pathlib.Path):
    """vercel/ai keeps one JSON chunk per line. Rebuild the event list with each provider's framing."""
    events: list[sse.Event] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        events.append(sse.Event(None, line))
    api = sniff_api(events)
    if api in ("anth", "oai-resp"):
        named = []
        for e in events:
            try:
                t = json.loads(e.data).get("type")
            except (json.JSONDecodeError, AttributeError):
                t = None
            named.append(sse.Event(t if isinstance(t, str) else None, e.data))
        events = named
    elif api == "oai-chat":
        events.append(sse.Event(None, "[DONE]"))
    return api, events


def load_yaml(path: pathlib.Path):
    raw = path.read_bytes()
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    return yaml.load(raw, Loader=yaml.CSafeLoader)


def text_of(x):
    if isinstance(x, bytes):
        if x[:2] == b"\x1f\x8b":
            try:
                x = gzip.decompress(x)
            except OSError:
                return None
        try:
            return x.decode("utf-8")
        except UnicodeDecodeError:
            return None
    return x if isinstance(x, str) else None


def request_json(req):
    """The JSON body of a recorded request, or None. Cassette formats store it as text, bytes or parsed data."""
    body = (req or {}).get("body")
    if isinstance(body, dict):
        if body.get("type") == "json" and isinstance(body.get("content"), dict):
            return json.loads(json.dumps(body["content"], default=str))
        body = body.get("string", body.get("content"))
    text = text_of(body)
    if not text:
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def cassette_interactions(doc):
    """Yield (uri, status, response_text, request_json) for the two cassette layouts in use."""
    if not isinstance(doc, dict):
        return
    if "interactions" in doc:
        for it in doc["interactions"] or []:
            req, resp = it.get("request") or {}, it.get("response") or {}
            status = resp.get("status")
            if isinstance(status, dict):
                status = status.get("code")
            body = resp.get("body") or {}
            text = None
            if isinstance(body, dict):
                if isinstance(body.get("string"), (str, bytes)):
                    text = text_of(body["string"])
                elif body.get("type") == "text":
                    text = text_of(body.get("content"))
            yield req.get("uri"), status, text, request_json(req)
    elif "requests" in doc and "responses" in doc:
        for req, resp in zip(doc["requests"], doc["responses"]):
            status = resp.get("status")
            if isinstance(status, dict):
                status = status.get("code")
            body = resp.get("body") or {}
            text = text_of(body.get("string")) if isinstance(body, dict) else text_of(body)
            yield req.get("uri"), status, text, request_json(req)


# ---------------------------------------------------------------- main

# name -> (short name used in ids, repository, glob patterns for cassettes)
SOURCES = {
    "ai": ("ai", "vercel/ai", []),
    "langchain": ("langchain", "langchain-ai/langchain", ["libs/partners/*/tests/cassettes/*.yaml*"]),
    "pydantic-ai": ("pydantic", "pydantic/pydantic-ai", ["tests/models/**/cassettes/**/*.yaml"]),
    "openllmetry": ("openllmetry", "traceloop/openllmetry", ["packages/*/tests/**/cassettes/**/*.yaml"]),
    "otel-contrib": ("otel", "open-telemetry/opentelemetry-python-contrib", ["instrumentation-genai/**/cassettes/**/*.yaml"]),
    "mirascope": ("mirascope", "Mirascope/mirascope", ["python/tests/**/cassettes/**/*.yaml"]),
    "llm-gemini": ("llmgemini", "simonw/llm-gemini", ["tests/cassettes/**/*.yaml"]),
    "llm-anthropic": ("llmanthropic", "simonw/llm-anthropic", ["tests/cassettes/**/*.yaml"]),
    "braintrust": ("braintrust", "braintrustdata/braintrust-sdk", ["py/src/braintrust/**/cassettes/**/*.yaml"]),
}


def main():
    commits = {name: commit_of(TP / name) for name in SOURCES if (TP / name).is_dir()}
    candidates = []  # (source, relpath, index, api_hint, events, framing_rebuilt)

    for f in sorted((TP / "ai" / "packages").glob("*/src/**/__fixtures__/*.chunks.txt")):
        rel = f.relative_to(TP / "ai").as_posix()
        pkg = rel.split("/")[1]
        if pkg not in ("openai", "anthropic", "google"):
            continue
        api, events = from_ai_chunks(f)
        candidates.append(("ai", rel, 0, api, events, True, None))

    for src, (_short, _repo, patterns) in SOURCES.items():
        if src not in commits:
            continue
        files = sorted({f for pattern in patterns for f in (TP / src).glob(pattern)})
        for f in files:
            rel = f.relative_to(TP / src).as_posix()
            try:
                doc = load_yaml(f)
            except (yaml.YAMLError, OSError, UnicodeDecodeError):
                continue
            for i, (uri, status, text, request) in enumerate(cassette_interactions(doc)):
                if status != 200 or not text or not text.lstrip().startswith(("event:", "data:")):
                    continue
                events = sse.parse(text)
                if uri and "REDACTED" not in uri:
                    api = next((a for a, p in URI_API if p.search(uri)), None)
                    if api is None:
                        continue  # another host or endpoint
                    if sniff_api(events) != api:
                        continue
                elif src == "langchain":
                    api = sniff_api(events)  # langchain redacts the URI; fall back on the payload shape
                else:
                    continue
                candidates.append((src, rel, i, api, events, False, request))

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "streams").mkdir(exist_ok=True)
    for old in (OUT / "streams").glob("*.sse"):
        old.unlink()

    seen: dict[str, str] = {}
    manifest, excluded = [], []
    (OUT / "recorded_requests").mkdir(exist_ok=True)
    for old in (OUT / "recorded_requests").glob("*.json"):
        old.unlink()
    for src, rel, idx, api, events, rebuilt, request in candidates:
        where = {"source": src, "path": rel, "interaction": idx}
        if api is None:
            excluded.append({**where, "reason": "not one of the four wire APIs"})
            continue
        payloads, bad = [], False
        for e in events:
            if e.data.strip() == "[DONE]":
                continue
            try:
                payloads.append(json.loads(e.data))
            except json.JSONDecodeError:
                bad = True
                break
        if bad:
            excluded.append({**where, "api": api, "reason": "payload is not JSON"})
            continue
        # LangChain's Codex cassettes record the ChatGPT backend, not the public API.
        if src == "langchain" and "Codex" in rel:
            excluded.append({**where, "api": api, "reason": "ChatGPT Codex backend, not the public API"})
            continue
        reason = check(api, payloads)
        if reason:
            excluded.append({**where, "api": api, "reason": reason})
            continue
        canon = json.dumps([[e.event, e.data] for e in events], ensure_ascii=False, separators=(",", ":"))
        digest = hashlib.sha256(canon.encode("utf-8")).hexdigest()
        if digest in seen:
            excluded.append({**where, "api": api, "reason": "duplicate of " + seen[digest]})
            continue
        fid = f"{api}-{SOURCES[src][0]}-{digest[:10]}"
        seen[digest] = fid
        body = sse.serialize(events)
        (OUT / "streams" / f"{fid}.sse").write_text(body, encoding="utf-8", newline="")
        if request is not None:
            (OUT / "recorded_requests" / f"{fid}.json").write_text(json.dumps(request, ensure_ascii=False) + "\n", encoding="utf-8")
        manifest.append({
            "id": fid, "api": api, "model": (model_of(api, payloads) or DEFAULT_MODEL[api]).split("/")[-1],
            "model_reported": model_of(api, payloads) is not None,
            **where, "repo": SOURCES[src][1], "commit": commits[src], "events": len(events),
            "bytes": len(body.encode("utf-8")), "sha256": digest, "framing_rebuilt": rebuilt,
            "request_recorded": request is not None,
        })

    manifest.sort(key=lambda m: m["id"])
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    (OUT / "excluded.json").write_text(json.dumps(excluded, indent=1) + "\n")

    import collections
    by = collections.Counter((m["api"], m["source"]) for m in manifest)
    print("kept", len(manifest), "excluded", len(excluded), "of", len(candidates))
    for k in sorted(by):
        print(" ", k, by[k])
    print("excluded by reason:")
    for k, v in collections.Counter((e.get("api"), e["reason"].split(" of ")[0]) for e in excluded).most_common():
        print(" ", v, k)


if __name__ == "__main__":
    main()
