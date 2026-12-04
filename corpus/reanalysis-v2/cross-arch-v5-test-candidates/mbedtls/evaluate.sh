#!/usr/bin/env bash
set -euo pipefail

pilot=corpus/reanalysis-v2/cross-arch-v5-test-candidates/mbedtls
record=corpus/reanalysis-v2/reproduction-record
device=${1:-cuda}
tokenizer=checkpoints/full_1e
evaluators="$pilot/evaluators"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

sha256sum --check "$record/parent-and-tokenizer.sha256"
sha256sum --check "$record/multibuild-v4/best-checkpoint.sha256"
python - "$pilot" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

pilot = Path(sys.argv[1])
manifest = json.loads((pilot / "manifest.json").read_text())
for name, expected in manifest["output_sha256"].items():
    if hashlib.sha256((pilot / name).read_bytes()).hexdigest() != expected:
        raise SystemExit(f"Frozen benchmark checksum mismatch: {name}")
PY

for condition in amd64-cross-version arm64-cross-version; do
  dataset="$pilot/$condition"
  output="$pilot/results/$condition"
  mkdir -p "$output"

  for checkpoint in parent v4; do
    case "$checkpoint" in
      parent) model=checkpoints/pq_v5_noname_balanced/best; threshold=0.727922797203064 ;;
      v4) model=checkpoints/reanalysis_v4_multibuild_balanced_1ep_retry/best; threshold=0.787136971950531 ;;
    esac

    common=(--dataset "$dataset" --model "$model" --tokenizer "$tokenizer"
      --device "$device" --normalization none --max-length 512 --batch-size 4)
    if [[ ! -s "$output/$checkpoint-pairs.json" || ! -s "$output/$checkpoint-pairs.csv" ]]; then
      python -u "$evaluators/evaluate_function_pairs.py" "${common[@]}" \
        --export-root "$dataset" --threshold "$threshold" \
        --output "$output/$checkpoint-pairs.json" \
        --details-output "$output/$checkpoint-pairs.csv"
    fi
    if [[ ! -s "$output/$checkpoint-retrieval.json" || ! -s "$output/$checkpoint-retrieval.jsonl" ]]; then
      python -u "$evaluators/evaluate_version_retrieval.py" "${common[@]}" \
        --output "$output/$checkpoint-retrieval.json" \
        --details-output "$output/$checkpoint-retrieval.jsonl"
    fi
  done
done
