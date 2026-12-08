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

Run from the repository root with the project virtual environment and
Ghidra installed. Place the ELF inputs and the frozen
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
