# V2 tokenization and training

The priority run and balanced-batch follow-up use the same frozen training
and validation pairs. Validation selected the classification threshold.
The test split was held out from both training and calibration and has since
been inspected for checkpoint comparison.

## Tokenize on Colab

Mount Drive and place the PQMap code, frozen corpus, and tokenizer under
`MyDrive/dejina`. See the [release layout](../../README.md) for the required artifacts.

```bash
%%bash
set -e
cd /content/drive/MyDrive/dejina

python -u DatasetBuilder/prepare_reanalysis_v2_tokenized.py \
  corpus/reanalysis-v2/pairs-priority-v2 \
  checkpoints/full_1e \
  corpus/reanalysis-v2/pairs-priority-v2-tokenized
```

The script verifies the input hashes and writes `train/`, `validation/`,
and a settings manifest. It requires a new output directory.

## Balanced-batch fine-tune

This is the recorded T4 command. Change `--output-dir` before repeating the run.

```bash
%%bash
set -e
cd /content/drive/MyDrive/dejina

nvidia-smi

python -u -m Training.train train \
  --model-path checkpoints/pq_v5_noname_balanced/best \
  --train-ds corpus/reanalysis-v2/pairs-priority-v2-tokenized/train \
  --eval-ds corpus/reanalysis-v2/pairs-priority-v2-tokenized/validation \
  --output-dir checkpoints/reanalysis_v2_balanced_batches_v1 \
  --batch-size 2 \
  --eval-batch-size 16 \
  --epochs 3 \
  --lr 1e-5 \
  --warmup-steps 10 \
  --logging-step 25 \
  --eval-steps 100 \
  --save-steps 330 \
  --balanced-label-batches \
  --seed 20261129
```

Each batch contains one positive and one negative pair, for 330 steps per
epoch. Validation runs every 100 steps. Batch size 4 exceeded GPU memory in
the earlier attempt, so the recorded run used batch size 2.

The selected checkpoint is `checkpoints/reanalysis_v2_balanced_batches_v1/best`.
Its validation threshold was `0.5543486475944519`. See the [result index](results/README.md)
for calibration and test outputs and the [v2 experiment record](../DATASET-AND-TRAINING-METHODOLOGY.md)
for the comparison with the other checkpoints.

For a new run, retain the command, environment, training log, selected step,
and checkpoint and tokenizer hashes.
