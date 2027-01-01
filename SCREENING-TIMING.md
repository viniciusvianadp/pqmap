# Whole-binary screening runtime

The completed [v4 benchmark](corpus/reanalysis-v2/screening-timing-v4/)
contains 12 pilots and 60 measured trials (five per ELF binary). It used four
PyTorch CPU threads and a frozen 16-function reference gallery.

- [Summary](corpus/reanalysis-v2/screening-timing-v4/summary.csv) gives
  per-binary medians and ranges for analysis and export, embedding including
  model loading, retrieval, and end-to-end runtime.
- [Measured trials](corpus/reanalysis-v2/screening-timing-v4/runs.csv) and
  [pilots](corpus/reanalysis-v2/screening-timing-v4/pilot.csv) retain individual
  timings. The [configuration](corpus/reanalysis-v2/screening-timing-v4/configuration.json)
  records the input hashes, source fingerprint, and execution environment.

## Replay

Run from the root of a Git checkout with the project virtual environment
and Ghidra installed. The runner records the revision using `git rev-parse HEAD`. Place the ELF inputs and the frozen
`v5-public-key-plus-dhm-ecdh` gallery in their recorded locations under the
`../corpus/` workspace. Use the gallery manifest to identify and
verify the checkpoint and tokenizer under `checkpoints/`.

```bash
./venv/bin/python -m Evaluation.screening_timing \
  ../corpus/reanalysis-v2/screening-timing-replay \
  --binary dh-exchange --pilot-only
```

Use a different output directory and omit `--binary` and `--pilot-only`
for the full schedule. Add `--max-trials N` to run in blocks. To resume,
rerun with the same output directory, inputs, and software configuration.
Trials with a saved `measurement.json` are skipped. An interrupted trial
starts again from the beginning.

## Colab comparison

The [L4 trials](corpus/reanalysis-v2/screening-timing-l4-v1/runs.csv) repeat
the same 12 workloads using FP16 autocast for embeddings. The ratio of summed
end-to-end medians was 42.44×. The hosts also differed.
The [FP32 control](corpus/reanalysis-v2/screening-fp32-control-v1/fp32-comparison.csv)
checks ranking agreement for the three affected binaries.

[Recalculate the speedup and check the input hashes](corpus/reanalysis-v2/SUPPLEMENTARY-EXPERIMENTS.md#cpu-and-l4-screening)
using the recorded trials. The comparison uses 16 references.

The [L4 replay](corpus/reanalysis-v2/SUPPLEMENTARY-EXPERIMENTS.md#nvidia-l4-replay)
gave 42.26× using the same historical CPU baseline. All 60 measured trials
and three FP32 controls reproduced their original ordered rankings and scores.
