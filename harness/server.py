"""Replay server: answers the four provider endpoints from the corpus instead of from a model.

Usage: python harness/server.py <corpus_dir> [port] [request_log.jsonl]

The path prefix `/r/<recording id>` picks the recording, so the SDK can send the real model name. The request
decides the delivery: a streaming request gets the recorded SSE stream, a non-streaming request gets the derived
JSON body. An optional `/t/<variant>` after the recording changes how the same stream is put on the wire (see
VARIANTS); the events themselves never change. Example base URL: http://127.0.0.1:8787/r/<id>/t/crlf/v1

Endpoints
  POST /v1/chat/completions                              OpenAI Chat Completions   (stream: true|false in the body)
  POST /v1/responses                                     OpenAI Responses          (stream: true|false in the body)
  POST /v1/messages                                      Anthropic Messages        (stream: true|false in the body)
  POST /<version>/models/<id>:generateContent            Gemini, not streamed
  POST /<version>/models/<id>:streamGenerateContent      Gemini, streamed
"""
from __future__ import annotations

import asyncio
import json
import pathlib
import random
import re
import socket
import sys
import time
import zlib

CORPUS = pathlib.Path(sys.argv[1]).resolve()
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8787
LOG = open(sys.argv[3], "a", buffering=1) if len(sys.argv) > 3 else None

VARIANTS = {
    "event": "one write per SSE event (baseline)",
    "again": "the baseline once more, to tell random values from real differences",
    "whole": "the whole stream in a single write",
    "bytes": "writes cut at pseudo-random byte offsets, fixed seed per recording",
    "utf8": "one write per event, plus a cut inside every multi-byte UTF-8 character",
    "crlf": "CRLF line endings instead of LF",
    "comment": "an SSE comment line (': keep-alive') before every event",
    "nospace": "no space after the colon of each field ('data:{...}')",
}
MAX_WRITES = 3000
GEM_PATH = re.compile(r"^/(v1|v1beta|v1alpha)/models/(.+):(generateContent|streamGenerateContent)$")


def split_events(raw: bytes) -> list[bytes]:
    """Cut a canonical LF stream into its events, keeping the blank line that ends each one."""
    parts = raw.split(b"\n\n")
    return [p + b"\n\n" for p in parts if p]


def utf8_cuts(seg: bytes) -> list[bytes]:
    """Cut after the first byte of every multi-byte UTF-8 character."""
    out, start = [], 0
    for i, b in enumerate(seg):
        if b >= 0xC0:  # lead byte of a 2 to 4 byte sequence
            out.append(seg[start:i + 1])
            start = i + 1
    out.append(seg[start:])
    return [s for s in out if s]


def segments(raw: bytes, variant: str, fid: str) -> tuple[list[bytes], float]:
    """Byte segments to write, and the pause between writes that keeps them apart on the socket."""
    if variant == "whole":
        return [raw], 0.0
    events = split_events(raw)
    if variant in ("event", "again"):
        return events, 0.0
    if variant == "crlf":
        return [e.replace(b"\n", b"\r\n") for e in events], 0.0
    if variant == "comment":
        return [b": keep-alive\n\n" + e for e in events], 0.0
    if variant == "nospace":
        return [re.sub(rb"(?m)^(data|event): ", rb"\1:", e) for e in events], 0.0
    if variant == "utf8":
        out = [s for e in events for s in utf8_cuts(e)]
        if len(out) > MAX_WRITES:  # keep the run time bounded on recordings with a lot of non-ASCII text
            out = out[:MAX_WRITES - 1] + [b"".join(out[MAX_WRITES - 1:])]
        return out, 0.001
    if variant == "bytes":
        rng = random.Random(zlib.crc32(fid.encode()))
        mean = max(24, len(raw) // MAX_WRITES * 2)
        out, i = [], 0
        while i < len(raw):
            n = rng.randint(1, 2 * mean)
            out.append(raw[i:i + n])
            i += n
        return out, 0.001
    raise KeyError(variant)


async def read_request(reader: asyncio.StreamReader):
    head = await reader.readuntil(b"\r\n\r\n")
    lines = head.decode("latin-1").split("\r\n")
    method, target, _ = lines[0].split(" ", 2)
    headers = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    body = b""
    if headers.get("transfer-encoding", "").lower() == "chunked":
        while True:
            size = int((await reader.readline()).strip() or b"0", 16)
            if size == 0:
                await reader.readline()
                break
            body += await reader.readexactly(size)
            await reader.readexactly(2)
    elif "content-length" in headers:
        body = await reader.readexactly(int(headers["content-length"]))
    return method, target, headers, body


def respond(status: int, ctype: str, body: bytes, extra: dict | None = None) -> bytes:
    reason = {200: "OK", 400: "Bad Request", 404: "Not Found"}.get(status, "OK")
    lines = [f"HTTP/1.1 {status} {reason}", f"content-type: {ctype}", f"content-length: {len(body)}", "connection: close"]
    for k, v in (extra or {}).items():
        lines.append(f"{k}: {v}")
    return ("\r\n".join(lines) + "\r\n\r\n").encode() + body


async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
    sock = writer.get_extra_info("socket")
    if sock is not None:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    entry = {"t": round(time.time(), 3)}
    try:
        method, target, headers, body = await read_request(reader)
        path = target.split("?", 1)[0]
        variant, fid = "event", None
        m = re.match(r"^/r/([a-z0-9-]+)(?:/t/([a-z0-9]+))?(/.*)$", path)
        if m:
            fid, variant, path = m.group(1), m.group(2) or "event", m.group(3)
        try:
            req = json.loads(body) if body else {}
        except json.JSONDecodeError:
            req = {}
        api = model = None
        stream = bool(req.get("stream")) if isinstance(req, dict) else False
        g = GEM_PATH.match(path)
        if g:
            api, model, stream = "gem", g.group(2), g.group(3) == "streamGenerateContent"
        elif path.endswith("/chat/completions"):
            api, model = "oai-chat", req.get("model")
        elif path.endswith("/responses"):
            api, model = "oai-resp", req.get("model")
        elif path.endswith("/messages"):
            api, model = "anth", req.get("model")
        entry["model"] = model
        if isinstance(req, dict):  # what the SDK declared, for checking the harness configuration
            kinds = []
            for t in req.get("tools") or []:
                if isinstance(t, dict):
                    kinds.append(t.get("type") if t.get("type") not in (None, "custom") or "name" not in t else "client")
                    if kinds[-1] is None:
                        kinds[-1] = "client" if "name" in t else ",".join(sorted(t))
            entry["tools"] = sorted(set(map(str, kinds)))
            entry["n_tools"] = len(req.get("tools") or [])
            entry["thinking"] = bool(req.get("thinking") or req.get("reasoning") or (req.get("generationConfig") or {}).get("thinkingConfig"))
        entry.update({"path": path, "variant": variant, "api": api, "id": fid, "stream": stream,
                      "ua": headers.get("user-agent", "")[:60], "tag": headers.get("x-replay-tag", "")})
        if api is None or not fid or not fid.startswith(api + "-") or variant not in VARIANTS:
            entry["status"] = 404
            writer.write(respond(404, "application/json", json.dumps({"error": {"message": f"no route for {path} model {fid}", "type": "not_found_error"}}).encode()))
            await writer.drain()
            return
        ids = {"x-request-id": "req_replay", "request-id": "req_replay"}
        if not stream:
            f = CORPUS / "bodies" / f"{fid}.json"
            if not f.exists():
                entry["status"] = 404
                writer.write(respond(404, "application/json", b'{"error":{"message":"unknown recording","type":"not_found_error"}}'))
                await writer.drain()
                return
            entry["status"] = 200
            writer.write(respond(200, "application/json", f.read_bytes().rstrip(b"\n"), ids))
            await writer.drain()
            return
        f = CORPUS / "streams" / f"{fid}.sse"
        if not f.exists():
            entry["status"] = 404
            writer.write(respond(404, "application/json", b'{"error":{"message":"unknown recording","type":"not_found_error"}}'))
            await writer.drain()
            return
        segs, pause = segments(f.read_bytes(), variant, fid)
        entry.update({"status": 200, "writes": len(segs)})
        head = ["HTTP/1.1 200 OK", "content-type: text/event-stream; charset=utf-8", "cache-control: no-cache",
                "transfer-encoding: chunked", "connection: close"] + [f"{k}: {v}" for k, v in ids.items()]
        writer.write(("\r\n".join(head) + "\r\n\r\n").encode())
        await writer.drain()
        for seg in segs:
            writer.write(b"%x\r\n" % len(seg) + seg + b"\r\n")
            await writer.drain()
            if pause:
                await asyncio.sleep(pause)
        writer.write(b"0\r\n\r\n")
        await writer.drain()
    except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError) as e:
        entry["error"] = type(e).__name__
    finally:
        if LOG and "path" in entry:
            LOG.write(json.dumps(entry) + "\n")
        try:
            writer.close()
            await writer.wait_closed()
        except Exception:  # noqa: BLE001
            pass


async def main():
    server = await asyncio.start_server(handle, "127.0.0.1", PORT, backlog=512)
    print(f"replay server on http://127.0.0.1:{PORT}  corpus={CORPUS}", flush=True)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
