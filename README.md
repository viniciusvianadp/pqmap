# PQMap

**Mapping Post-Quantum Migration Risk in Binary Cryptographic Code**

PQMap is an embedding-based workflow for finding cryptographic functions in
compiled binaries that are relevant to post-quantum migration. It decompiles
binaries with Ghidra, exports function-level pseudo-code, trains a contrastive
embedding model on labeled function pairs, and performs nearest-neighbor
retrieval over a labeled reference corpus.

The project is intended as a reverse-engineering aid. It does not prove that a
binary contains a vulnerability in the traditional software-security sense.
Instead, it helps prioritize functions related to classical
public-key cryptography such as RSA, DH, DSA, ECDH, ECDSA, or EdDSA, which are
relevant to migration in a post-quantum threat model.

## Thesis releases

The releases below provide the experimental artifacts associated with
the thesis. See the [corpus documentation](corpus/README.md) for dataset
structure and evaluation commands, and the
[supplementary reproduction guide](corpus/reanalysis-v2/SUPPLEMENTARY-EXPERIMENTS.md)
for additional experiments, validation procedures and
[archive checksums](corpus/reanalysis-v2/SUPPLEMENTARY-SHA256SUMS).

| Release | Contents |
| --- | --- |
| [Main reproduction release](https://github.com/viniciusvianadp/pqmap/releases/tag/thesis-v1) | Original and v5 checkpoints, tokenizer, corpus and CLI demo. |
| [Training size](https://github.com/viniciusvianadp/pqmap/releases/tag/thesis-training-size-24k) | Artifacts for the comparison of 16,000 and 24,000 training pairs. |
| [Cross-architecture training](https://github.com/viniciusvianadp/pqmap/releases/tag/thesis-cross-arch-replay) | Repeated v5 fine-tuning and per-query exact-function retrieval results for Mbed TLS and Nettle. |
| [Compiler optimization](https://github.com/viniciusvianadp/pqmap/releases/tag/thesis-compilation-robustness) | Retrieval across six Mbed TLS builds, including inference with three additional training seeds. |
| [Screening reference gallery](https://github.com/viniciusvianadp/pqmap/releases/tag/thesis-screening-v4) | The 16 references used in the whole-binary timing benchmark (pre-release). |
| [Whole-binary screening](https://github.com/viniciusvianadp/pqmap/releases/tag/thesis-screening-replay) | Timing records for 12 binaries, candidate rankings, L4 replay and FP32 controls. |
| [Scalable retrieval](https://github.com/viniciusvianadp/pqmap/releases/tag/thesis-scalable-retrieval) | Frozen embeddings and exact and HNSW search results for galleries of up to 100,000 references. |

## Repository Layout

```text
Analyzer/                  Ghidra analyzer wrapper and Java export script
Representation/            Pseudo-code embedding helpers
tool.py                    Binary Ghidra pseudo-code export entry point
Training/                  Pair dataset loading, model, training, inference
DatasetBuilder/            Training/evaluation pair construction code
Labeling/                  Rule-based and manual-review label utilities
Inference/                 Inference corpus, sharded embedding, and retrieval
Evaluation/                Retrieval/category evaluation code
```

Large generated artifacts are intentionally not part of the repository:
checkpoints, exported corpora, Ghidra projects, extracted binaries, HuggingFace
datasets, and embedding pickle files.

## Requirements

- Ghidra with `analyzeHeadless` available

Install Python dependencies:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

If Ghidra is not on `PATH`, pass its headless analyzer explicitly:

```bash
--headless-path /path/to/ghidra/support/analyzeHeadless
```

## Pipeline Overview

### 1. Export Pseudo-Code From Binaries

For one binary:

```bash
python3 tool.py \
  /path/to/libcrypto.so \
  output/openssl/example_pseudo.json \
  --library openssl \
  --representation "" \
  --headless-path /path/to/analyzeHeadless \
  --timeout 1800
```

Each output JSON contains one record per discovered function, including name,
address, size, basic-block count, opcode hash, and decompiled pseudo-code.

The default export preserves the original JSON format, including incoming
`call_sites`. Choose at most one optional mode for direct internal calls:

| CLI option | GhidraAnalyzer option | Output |
| --- | --- | --- |
| `--include-direct-calls` | `include_direct_calls=True` | Normal records plus sorted, distinct `direct_callees` addresses |
| `--graph-only` | `graph_only=True` | Only addresses and `direct_callees`, skipping decompilation and embeddings |

The existing Python `direct_calls_from` option filters the functions to export
independently of these modes. For filtered exports, a callee address may refer
to a function outside the selected subset.

### 2. Build Pair Dataset

Pair construction uses canonical function identities from
`labels/trusted_symbols.json`. Positive pairs share the same canonical
identifier; negative pairs use different canonical identifiers.

```bash
python3 -m DatasetBuilder.build_pairs \
  --inputs input_path \
  --label_map labels/trusted_symbols.json \
  --canonical_strategy none \
  --model_name model_path \
  --output_dir output_path \
  --neg_ratio 2 \
  --hard_neg_fraction 0.5 \
  --max_pos_per_id 2 \
  --max_train_pairs 16000 \
  --max_eval_pairs 4000 \
  --max_len 512 \
  --min_size 20 \
  --min_bb 2
```

For no-name experiments, include the argument:

```bash
--symbol-normalization function_names
```

### 3. Train

```bash
python3 -m Training.train train \
  --model-path checkpoints/model_path \
  --train-ds train_ds_path \
  --eval-ds eval_ds_path \
  --output-dir checkpoints/output_path \
  --batch-size 8 \
  --eval-batch-size 32 \
  --epochs 2 \
  --lr 1e-5 \
  --warmup-steps 200 \
  --logging-step 100 \
  --eval-steps 500
```

### 4. Build Inference Corpus

```bash
python3 -m Inference.build_dataset \
  --inputs input_path \
  --label_map labels/trusted_symbols.json \
  --tokenizer ./checkpoints/tokenizer_path \
  --output output_path \
  --metadata metadata.jsonl \
  --max_len 512 \
  --min_size 20 \
  --min_bb 2
```

### 5. Embed Corpus

```bash
python3 -m Inference.infer_sharded \
  --model-path model_path \
  --ds-path dataset_path \
  --out-path file.pkl \
  --batch-size 128
```

### 6. Build Category Labels

```bash
python3 -m Labeling.build_pq_categories \
  --metadata metadata.jsonl \
  --output labels/new_labels.json \
  --details-output labels/new_labels_details.jsonl
```

The category map uses broad migration-oriented classes:

- `classical_pq_vulnerable`
- `pqc_kem`
- `pqc_signature`
- `noncrypto`

### 7. Evaluate Retrieval

```bash
python3 -m Evaluation.evaluate_retrieval \
  --embeddings embeddings.pkl \
  --metadata metadata.jsonl \
  --categories labels/labels.json \
  --output reports/retrieval_eval.json \
  --details-output reports/retrieval_eval_details.jsonl \
  --k-values 1 5 10 \
  --max-queries 5000 \
  --exclude-same-canonical
```

## Manual Review Files

The manual review JSONL files are small enough to version if they are part of
the reported evaluation:

```text
labels/manual_review_seed_v3_sourceopts.jsonl
labels/pq_categories_manual_v3_sourceopts.json
```

Rows marked `review_status: "skip"` are excluded from the strict manual
benchmark. The generated `pq_categories_manual_*.json` files are derived from
the reviewed JSONL.


## Attribution

The training code in this repository was developed from the code released with
the Dejina binary function similarity tool. The original project resources are
available from the authors' open-source page:

```text
https://sites.google.com/view/bfsd-study/open-source?authuser=0
```

The distributed tools archive did not include an explicit license file at the
time this project was prepared. This repository therefore includes this
attribution to acknowledge the source of the training-code foundation.
