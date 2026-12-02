#!/bin/bash
# Build the files attached to the archived record: the paper and a snapshot of code, findings and results.
# The corpus itself (streams, bodies, requests) stays in the repository; this snapshot carries its manifest.
# Usage: harness/make_release.sh <out_dir>
set -eu
cd "$(dirname "$0")/.."
OUT=${1:-release}
mkdir -p "$OUT"
cp paper/main.pdf "$OUT/Ahmad_2026_Same_Response_Two_Code_Paths.pdf"
rm -f "$OUT/stream-parity-code-and-results.zip"
zip -q -r "$OUT/stream-parity-code-and-results.zip" \
  README.md LICENSE requirements.txt run_all.sh harness repro review js/package.json js/package-lock.json \
  results/summary.json results/usage_conventions.json results/core results/findings \
  paper/main.tex paper/sec_*.tex paper/bib.tex paper/fig_method.tex paper/numbers.tex paper/tables paper/findings_text.json \
  corpus/manifest.json corpus/excluded.json corpus/features.json corpus/derive_report.json corpus/NOTICE.md corpus/LICENSES \
  -x '*/__pycache__/*' -x '*.DS_Store'
ls -la "$OUT"
