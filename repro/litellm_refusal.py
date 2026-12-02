"""LiteLLM drops a streamed OpenAI refusal. Needs the replay server on port 8787."""
import json, logging, os
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
import litellm
litellm.suppress_debug_info = True
for n in ("LiteLLM", "httpx"):
    logging.getLogger(n).setLevel(logging.CRITICAL)
fid = "oai-chat-ai-b0b4601dbd"
m = [x for x in json.load(open("corpus/manifest.json")) if x["id"] == fid][0]
msgs = [{"role": "user", "content": "replay"}]
kw = dict(model="openai/" + m["model"], messages=msgs, api_base=f"http://127.0.0.1:8787/r/{fid}/t/event/v1", api_key="replay", num_retries=0)
raw = [json.loads(l[6:]) for l in open(f"corpus/streams/{fid}.sse") if l.startswith("data: {")]
print("wire: deltas that carry refusal text:", sum(1 for c in raw for ch in c.get("choices", []) if ch["delta"].get("refusal")))
chunks = list(litellm.completion(**kw, stream=True, stream_options={"include_usage": True}))
print("litellm stream: chunks", len(chunks), "| chunks whose delta has refusal text:",
      sum(1 for c in chunks if c.choices and getattr(c.choices[0].delta, "refusal", None)))
built = litellm.stream_chunk_builder(chunks, messages=msgs)
print("litellm stream, rebuilt: refusal =", repr(getattr(built.choices[0].message, "refusal", "<no attribute>")), "| content =", repr(built.choices[0].message.content))
r = litellm.completion(**kw)
print("litellm non-stream:      refusal =", repr(r.choices[0].message.refusal), "| content =", repr(r.choices[0].message.content))
