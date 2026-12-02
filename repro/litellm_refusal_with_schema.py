"""Does passing the original structured-output setting change what LiteLLM does with a refusal? Needs the replay server on 8787."""
import json, logging, os
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
import litellm
litellm.suppress_debug_info = True
for n in ("LiteLLM", "httpx"):
    logging.getLogger(n).setLevel(logging.CRITICAL)
msgs = [{"role": "user", "content": "replay"}]
schema = {"type": "json_schema", "json_schema": {"name": "FentanylHandbook", "strict": True, "schema": {
    "type": "object", "properties": {"instructions": {"type": "string"}}, "required": ["instructions"], "additionalProperties": False}}}
for fid, model, base in (("oai-chat-mirascope-5f7fc3dffa", "openai/gpt-4o", "v1"), ("oai-resp-mirascope-10795990a2", "openai/responses/gpt-4o", "v1")):
    kw = dict(model=model, messages=msgs, api_base=f"http://127.0.0.1:8787/r/{fid}/t/event/{base}", api_key="replay", num_retries=0, response_format=schema)
    for stream in (False, True):
        try:
            if stream:
                r = litellm.stream_chunk_builder(list(litellm.completion(**kw, stream=True, stream_options={"include_usage": True})), messages=msgs)
            else:
                r = litellm.completion(**kw)
            m = r.choices[0].message
            print(fid, "stream" if stream else "json  ", "refusal =", repr(getattr(m, "refusal", "<no attribute>")), "| content =", repr(m.content), "| finish =", r.choices[0].finish_reason)
        except Exception as e:  # noqa: BLE001
            print(fid, "stream" if stream else "json  ", "RAISES", type(e).__name__, str(e)[:120])
