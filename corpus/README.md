# Thesis evaluation artifacts

The corpus retains the frozen splits, acquisition and analysis records, and
evaluation outputs for the distribution-build experiments.

| Experiment | Datasets and results | Run record |
| --- | --- | --- |
| V2 | [Priority pair set](reanalysis-v2/pairs-priority-v2/) | [Training commands](reanalysis-v2/pairs-priority-v2/TOKENIZATION-AND-TRAINING.md) |
| Expanded v3 | [Pair set](reanalysis-v2/pairs-expanded-v3/) | [Record](reanalysis-v2/reproduction-record/expanded-v3/) |
| Multi-build v4 | [Pair set](reanalysis-v2/pairs-multibuild-v4/) | [Record](reanalysis-v2/reproduction-record/multibuild-v4/) |
| Cross-architecture v5 | [Pair set](reanalysis-v2/pairs-cross-arch-v5/) and [matched benchmark](reanalysis-v2/cross-arch-v5-test-candidates/) | [Record](reanalysis-v2/reproduction-record/cross-arch-v5/) |

The [original category labels and review inputs](../labels/) are available.
The original checkpoint's exact training corpus is undocumented. Timing
directories retain preliminary pilot results.

## V2 and v3 script map

| Stage | Scripts |
| --- | --- |
| Acquire and audit binaries | [Package acquisition](../DatasetBuilder/acquire_distribution_packages_v2.py), [ELF audit](../DatasetBuilder/audit_distribution_binaries_v2.py), [fresh v3 packages](reanalysis-v2/acquire_fresh_test_packages.py) |
| Export and label functions | [Ghidra export](../DatasetBuilder/run_distribution_ghidra_v2.py), [symbol coverage](../DatasetBuilder/audit_ghidra_symbol_coverage_v2.py), [address resolution](../DatasetBuilder/audit_ghidra_address_matches_v2.py), [endpoint inventory](../DatasetBuilder/build_address_resolved_inventory_v2.py) |
| Construct splits | [V2 pair builder](../DatasetBuilder/build_reanalysis_v2_pairs.py), [v3 identity reservation](reanalysis-v2/reserve_fresh_test_identities.py), [v3 pair builder](reanalysis-v2/build_expanded_pairs.py) |
| Train and evaluate | [Tokenization](../DatasetBuilder/prepare_reanalysis_v2_tokenized.py), [fine-tuning](../Training/train.py), [v3 evaluation](reanalysis-v2/evaluate_expanded_v3.py) |

## Replay matched Nettle retrieval

Install the project dependencies and extract the checkpoint and tokenizer
archives from the repository root. Then run:

```bash
sha256sum -c corpus/reanalysis-v2/reproduction-record/cross-arch-v5/best-checkpoint.sha256
work=$(mktemp -d)
python -m Evaluation.evaluate_version_retrieval \
  --dataset corpus/reanalysis-v2/cross-arch-v5-test-candidates/nettle/arm64-cross-version \
  --model checkpoints/reanalysis_v5_cross_arch_balanced_1ep_retry/best \
  --tokenizer checkpoints/full_1e --normalization none --device cpu \
  --output "$work/retrieval.json" --details-output "$work/retrieval.jsonl"
printf 'Results: %s\n' "$work"
```

Compare Recall@1 and MRR with the [saved v5 report](reanalysis-v2/cross-arch-v5-test-candidates/nettle/results/arm64-cross-version/v5-retrieval.json).
Use `--device cuda` if available.

## Separate downloads

- **Checkpoints and tokenizer.** Preserve the `checkpoints/` paths in the
  [parent and tokenizer hashes](reanalysis-v2/reproduction-record/parent-and-tokenizer.sha256)
  and the per-run checkpoint hashes.
- **Bulk corpus.** Extract the archive at the repository root and verify it
  against [bulk-artifacts.sha256](bulk-artifacts.sha256). Rebuilding the corpus
  from packages also requires the verified binaries and Ghidra exports.
- **Historical records.** Audit manifests and timing configurations retain
  original paths for provenance. The CFG reranking and training-size artifacts
  remain in the local experiment archive.

To package the listed bulk files from a complete local copy, run from the repository root:

```bash
sha256sum -c corpus/bulk-artifacts.sha256
cut -c67- corpus/bulk-artifacts.sha256 | tar -czf ../pqmap-thesis-corpus.tar.gz -T -
sha256sum ../pqmap-thesis-corpus.tar.gz
```
