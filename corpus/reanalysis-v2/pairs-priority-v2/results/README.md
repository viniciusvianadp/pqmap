# V2 evaluation results

This directory contains summary JSON files, per-pair CSV scores, and per-query
JSONL rankings for the frozen v2 benchmark. All three checkpoints used the same
test pairs, retrieval queries, and candidate galleries. The test results were
inspected for checkpoint comparison.

## Pair classification

| Checkpoint | Validation calibration | Test |
| --- | --- | --- |
| Original | Threshold recorded in the test summary | [Summary](blind-test-original-checkpoint.json) · [Pair scores](blind-test-original-checkpoint-pairs.csv) |
| Priority fine-tune | [Summary](validation-calibration.json) · [Pair scores](validation-calibration-pairs.csv) | [Summary](blind-test-fixed-threshold.json) · [Pair scores](blind-test-fixed-threshold-pairs.csv) |
| Balanced-batch fine-tune | [Summary](balanced-batches-validation.json) · [Pair scores](balanced-batches-validation-pairs.csv) | [Summary](balanced-batches-blind-test.json) · [Pair scores](balanced-batches-blind-test-pairs.csv) |

Calibration metrics use the same validation pairs that selected the threshold.
Each checkpoint's threshold was held fixed for the test.

## Full-gallery retrieval

| Checkpoint | Validation | Test |
| --- | --- | --- |
| Original | — | [Summary](blind-test-retrieval-original-checkpoint.json) · [Rankings](blind-test-retrieval-original-checkpoint.jsonl) |
| Priority fine-tune | — | [Summary](blind-test-retrieval.json) · [Rankings](blind-test-retrieval.jsonl) |
| Balanced-batch fine-tune | [Summary](balanced-batches-validation-retrieval.json) · [Rankings](balanced-batches-validation-retrieval.jsonl) | [Summary](balanced-batches-blind-test-retrieval.json) · [Rankings](balanced-batches-blind-test-retrieval.jsonl) |

See the [v2 experiment record](../../DATASET-AND-TRAINING-METHODOLOGY.md)
for the main results and their interpretation.
