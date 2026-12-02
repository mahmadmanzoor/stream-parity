#!/bin/bash
# Run every SDK on every recording: not streamed and streamed, each twice (event, again), then the transport variants.
# Usage: ./run_all.sh [sdk ...]     needs the replay server on port 8787 (python harness/server.py corpus 8787 results/logs/requests.jsonl)
set -u
cd "$(dirname "$0")"
SDKS=${@:-aisdk litellm langchain pydanticai}
for sdk in $SDKS; do
  case $sdk in
    aisdk) run="node harness/run_aisdk.mjs" ;;
    *) run=".venv/bin/python -W ignore harness/run_$sdk.py" ;;
  esac
  $run corpus results/raw/$sdk --modes json,stream --variants event,again 2>&1 | grep -E "done|Error" | tail -2
  $run corpus results/raw/$sdk --modes stream --variants whole,bytes,utf8,crlf,comment,nospace 2>&1 | grep -E "done|Error" | tail -2
  echo "$sdk files: $(ls results/raw/$sdk | wc -l)"
done
