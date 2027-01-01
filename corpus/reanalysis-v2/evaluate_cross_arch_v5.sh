#!/usr/bin/env bash
set -euo pipefail

root=corpus/reanalysis-v2
run=${1:-checkpoints/reanalysis_v5_cross_arch_balanced_1ep_retry}
device=${2:-cuda}
model="$run/best"
record="$root/reproduction-record/cross-arch-v5"
dataset="$root/pairs-cross-arch-v5"
benchmark="$root/cross-arch-v5-test-candidates"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

test -s "$run/final/model.safetensors"
test -s "$model/model.safetensors"
mkdir -p "$record"
if [[ ! -e "$record/best-checkpoint.sha256" ]]; then
  sha256sum "$model/config.json" "$model/model.safetensors" > "$record/best-checkpoint.sha256"
fi
sha256sum -c "$record/best-checkpoint.sha256"
for name in training.log training-command.txt requirements-run.txt; do
  if [[ -f "$run/$name" ]]; then cp "$run/$name" "$record/$name"; fi
done
# Older run manifests included ignored scratch files alongside the training modules.
if [[ -f "$run/training-code.sha256" ]]; then
  sed '/_temp_notes[.]py$/d' "$run/training-code.sha256" > "$record/training-code.sha256"
fi
cp "$root/pairs-cross-arch-v5-tokenized/manifest.json" "$record/tokenized-manifest.json"

for split in validation blind_test; do
  python -u "$root/evaluate_expanded_v3.py" --dataset "$dataset" \
    --split "$split" --checkpoint expanded --expanded-model "$model" \
    --run-record "$record" --stage both --device "$device"
done

threshold=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["train_calibration"]["threshold"])' \
  "$dataset/results/validation/expanded-pairs.json")
printf 'V5 validation threshold: %s\n' "$threshold"

for family in mbedtls nettle; do
  pilot="$benchmark/$family"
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
    test_data="$pilot/$condition"
    out="$pilot/results/$condition"
    mkdir -p "$out"
    common=(--dataset "$test_data" --model "$model" --tokenizer checkpoints/full_1e
      --device "$device" --normalization none --max-length 512 --batch-size 4)
    if [[ ! -s "$out/v5-pairs.json" || ! -s "$out/v5-pairs.csv" ]]; then
      python -u -m Evaluation.evaluate_function_pairs "${common[@]}" \
        --export-root "$test_data" --threshold "$threshold" \
        --output "$out/v5-pairs.json" --details-output "$out/v5-pairs.csv"
    fi
    if [[ ! -s "$out/v5-retrieval.json" || ! -s "$out/v5-retrieval.jsonl" ]]; then
      python -u -m Evaluation.evaluate_version_retrieval "${common[@]}" \
        --output "$out/v5-retrieval.json" --details-output "$out/v5-retrieval.jsonl"
    fi
  done
done

archive="$PWD/v5-evaluation-$(date -u +%Y%m%dT%H%M%SZ).zip"
zip -qr "$archive" "$record" "$dataset/results" "$benchmark"/{mbedtls,nettle}/results
unzip -tq "$archive"
printf 'Download %s\n' "$archive"
