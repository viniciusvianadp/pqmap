# V2 priority pair set

The [pair builder](../../../DatasetBuilder/build_reanalysis_v2_pairs.py)
produced three splits of 660 pairs each, with 330 positive and 330 negative
pairs per split. Each of the five supervised library components contributes
66 positive identities per split.

Validation and test use held-out query builds and function identities. The
reference gallery also supplies training pairs. The [manifest](manifest.json)
records the split seed, input hashes, and overlap checks. The
[build-group manifest](build-group-split-manifest.csv) lists the build roles.

## Files

- `endpoints.jsonl` contains the function records, pseudocode, and provenance.
  Obtain it from the bulk corpus archive if it is absent from the checkout.
- `train_pairs.jsonl`, `validation_pairs.jsonl`, and `blind_test_pairs.jsonl`
  contain the frozen pairs. The corresponding `train.json`, `validation.json`,
  and `blind_test.json` are evaluator-compatible copies.
- `eval.json` and `eval_pairs.jsonl` are copies of the validation files for
  compatibility. Pass `--pairs-file blind_test_pairs.jsonl` explicitly
  when running test retrieval.

See the [training commands](TOKENIZATION-AND-TRAINING.md), the
[result index](results/README.md), and the
[v2 experiment record](../DATASET-AND-TRAINING-METHODOLOGY.md).
