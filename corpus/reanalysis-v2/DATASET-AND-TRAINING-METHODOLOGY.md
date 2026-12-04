# V2 dataset and training record

V2 tests whether the model can identify the same exported function across
distribution builds. It compares the original checkpoint with two fine-tunes.
For later experiments and replay commands, see the [corpus README](../README.md).

## Data and splits

The [v2 manifest](pairs-priority-v2/manifest.json) records the pinned Debian
and Ubuntu packages, binary audits, and input hashes. The endpoint inventory
contains 15,355 compiled function records across 24 component/build combinations.
An identity consists of the library component and exported ELF symbol. Ghidra
records were matched to those symbols, and function-like names in the pseudocode
were anonymized before pair construction.

The [split manifest](pairs-priority-v2/build-group-split-manifest.csv) records
the build assignments for five components across OpenSSL, Mbed TLS, and Nettle.
Each component uses two training builds and separate validation and test query
builds. The gallery is one of the training builds. The builder uses seed
`20261128` and holds out validation and test identities from all training pairs.

Each split has 330 positive and 330 negative pairs. Positives match identities
across builds. Negatives come from the same component and reference build, have
different identities, and exclude exact opcode-hash matches. The sampler prefers
negative functions within 25% of the query's size.

## Fine-tuning

Both fine-tunes started from `checkpoints/pq_v5_noname_balanced/best` and used
the `checkpoints/full_1e` tokenizer with a 512-token limit. Only training and
validation pairs were tokenized for fine-tuning. The stored pseudocode already
contains normalized names, so evaluation uses normalization mode `none`.

| Setting | Value |
| --- | --- |
| Runtime | Colab Tesla T4 |
| Epochs | 3 |
| Training batch size | 2 pairs |
| Validation batch size | 16 pairs |
| Optimizer steps | 990 (330 per epoch) |
| Learning rate | `1e-5` |
| Warmup steps | 10 |
| Checkpoint selection | Lowest validation loss |

The balanced-batch follow-up used seed `20261129` and put one positive and
one negative pair in each training batch. See the [training guide](pairs-priority-v2/TOKENIZATION-AND-TRAINING.md)
for the recorded commands.

## Evaluation

Each checkpoint's threshold maximized pair F1 on validation data and was
fixed for test classification. Retrieval ranks eligible functions in the
designated gallery by cosine similarity and averages over exact-score ties.

| Checkpoint | Threshold | Test pair F1 | Test retrieval MRR | Recall@1 |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.727923 | 0.9434 | 0.9011 | 0.865 |
| Priority fine-tune | 0.771899 | 0.9279 | 0.8561 | 0.818 |
| Balanced-batch fine-tune | 0.554349 | 0.9350 | 0.8757 | 0.850 |

Balanced batches improved F1 and MRR over the priority run. The original
checkpoint scored highest on both. The test split was inspected for this
comparison. [Calibration metrics, test scores, and rankings](pairs-priority-v2/results/).

## Reproduction records

The [parent and tokenizer checksum list](reproduction-record/parent-and-tokenizer.sha256)
identifies the archived inputs for replay. The release retains the v2 data,
settings, and evaluation outputs. Hashes for the two v2 fine-tuned checkpoints
and the full balanced-run training log are unavailable here. The original
checkpoint's exact training data and configuration are undocumented.

The later run records contain commands, logs, tokenized manifests, and
checkpoint hashes for [expanded v3](reproduction-record/expanded-v3/),
[multi-build v4](reproduction-record/multibuild-v4/), and
[cross-architecture v5](reproduction-record/cross-arch-v5/).
