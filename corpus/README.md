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
The original checkpoint's exact training corpus is undocumented.
The [completed v4 screening benchmark](reanalysis-v2/screening-timing-v4/)
contains 12 pilots and 60 measured trials. Earlier timing directories
retain preliminary pilot results.

## Supplementary results

[Recalculate the reported results](reanalysis-v2/SUPPLEMENTARY-EXPERIMENTS.md)
for compiler optimization, CPU versus L4 screening and HNSW search fidelity.
The guide distinguishes the thesis measurements from the
[replay results and limitations](reanalysis-v2/SUPPLEMENTARY-EXPERIMENTS.md#ai-assistance-and-validation-scope).
Use the [archive checksums](reanalysis-v2/SUPPLEMENTARY-SHA256SUMS) to
verify the separate evidence and replay files.

## V2 and v3 script map

| Stage | Scripts |
| --- | --- |
| Acquire and audit binaries | [Package acquisition](../DatasetBuilder/acquire_distribution_packages_v2.py), [ELF audit](../DatasetBuilder/audit_distribution_binaries_v2.py), [fresh v3 packages](reanalysis-v2/acquire_fresh_test_packages.py) |
| Export and label functions | [Ghidra export](../DatasetBuilder/run_distribution_ghidra_v2.py), [symbol coverage](../DatasetBuilder/audit_ghidra_symbol_coverage_v2.py), [address resolution](../DatasetBuilder/audit_ghidra_address_matches_v2.py), [endpoint inventory](../DatasetBuilder/build_address_resolved_inventory_v2.py) |
| Construct splits | [V2 pair builder](../DatasetBuilder/build_reanalysis_v2_pairs.py), [v3 identity reservation](reanalysis-v2/reserve_fresh_test_identities.py), [v3 pair builder](reanalysis-v2/build_expanded_pairs.py) |
| Train and evaluate | [Tokenization](../DatasetBuilder/prepare_reanalysis_v2_tokenized.py), [fine-tuning](../Training/train.py), [v3 evaluation](reanalysis-v2/evaluate_expanded_v3.py) |

## Replay v5 cross-architecture retrieval

Run from the repository root after installing the dependencies and extracting
the v5 checkpoint and tokenizer. This evaluates Nettle and Mbed TLS on both
query architectures. Use `device=cpu` on a CPU runtime.

```bash
sha256sum -c corpus/reanalysis-v2/reproduction-record/cross-arch-v5/best-checkpoint.sha256
work=$(mktemp -d)
device=cuda
benchmark=corpus/reanalysis-v2/cross-arch-v5-test-candidates
for family in nettle mbedtls; do
  for arch in amd64 arm64; do
    condition="$arch-cross-version"
    python -m Evaluation.evaluate_version_retrieval \
      --dataset "$benchmark/$family/$condition" \
      --model checkpoints/reanalysis_v5_cross_arch_balanced_1ep_retry/best \
      --tokenizer checkpoints/full_1e --normalization none --device "$device" \
      --output "$work/$family-$arch.json" \
      --details-output "$work/$family-$arch.jsonl"
  done
done
printf 'Results: %s\n' "$work"
```

Compare Recall@1 and MRR with `<family>/results/<condition>/v5-retrieval.json`
in the [matched benchmark](reanalysis-v2/cross-arch-v5-test-candidates/).
The archived GPU run used mixed precision. CPU scores and tie orderings may
differ slightly.

## Replay the original checkpoint on v2

Extract the bulk corpus, original checkpoint, and tokenizer from the
repository root. The adapter calibrates on v2 validation pairs and evaluates
pair classification and full-gallery retrieval on the frozen test split.

```bash
work=$(mktemp -d)
python corpus/reanalysis-v2/evaluate_expanded_v3.py \
  --dataset corpus/reanalysis-v2/pairs-priority-v2 \
  --checkpoint original --split blind_test --stage both --device cuda \
  --output-dir "$work"
printf 'Results: %s\n' "$work"
```

Use `--device cpu` on a CPU runtime. Compare `original-pairs.json` and
`original-retrieval.json` with the [saved v2 results](reanalysis-v2/pairs-priority-v2/results/README.md).
The two v2 fine-tuned checkpoints require their own weights.

## Run the terminal screening demo

Extract the CLI demo archive from the repository root. It contains a DH
example in C and a frozen 16-function gallery built with the v5 checkpoint.
Install Ghidra and the OpenSSL development headers. Set `headless` to your
Ghidra executable path.

```bash
sha256sum -c corpus/demo/SHA256SUMS
work=$(mktemp -d)
mkdir -p "$work/cache"
headless=/opt/ghidra/support/analyzeHeadless
cc -O0 corpus/demo/dh_exchange.c -lcrypto -o "$work/dh_exchange"
XDG_CACHE_HOME="$work/cache" python -m Inference.demo \
  "$work/dh_exchange" corpus/demo/dh-gallery "$work/screening" \
  --headless-path "$headless" --screen --device cpu
printf 'Results: %s\n' "$work/screening/results.json"
```

The expected finding is an imported `DH_compute_key` symbol with a static
call site. The demo illustrates screening on a known input. It does not
measure retrieval accuracy.

## Separate downloads

- **Checkpoints and tokenizer.** Preserve the `checkpoints/` paths in the
  [parent and tokenizer hashes](reanalysis-v2/reproduction-record/parent-and-tokenizer.sha256)
  and the per-run checkpoint hashes.
- **CLI demo.** Extract the demo archive at the repository root to create
  `corpus/demo/`. Install the v5 checkpoint and tokenizer separately.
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
