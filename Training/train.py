"""CLI entrypoint for training and inference."""
from __future__ import annotations

import argparse
import logging

from Training.modeling import set_device
from Training.trainer import TrainingConfig, train_loop
from Training.inference import InferenceConfig, run_inference


def setup_logging() -> None:
    logging.basicConfig(
        format="%(asctime)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=logging.INFO,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train or infer embeddings.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_p = subparsers.add_parser("train", help="Fine-tune the model.")
    train_p.add_argument("--model-path", required=True, help="Base model path.")
    train_p.add_argument("--train-ds", required=True, help="Training dataset directory.")
    train_p.add_argument("--eval-ds", required=True, help="Evaluation dataset directory.")
    train_p.add_argument("--output-dir", default="./checkpoints", help="Where to save checkpoints.")
    train_p.add_argument("--batch-size", type=int, default=16)
    train_p.add_argument("--eval-batch-size", type=int, default=64)
    train_p.add_argument("--epochs", type=int, default=1)
    train_p.add_argument("--lr", type=float, default=1e-5)
    train_p.add_argument("--train-size", type=int, default=None, help="Optional train subset size.")
    train_p.add_argument("--eval-size", type=int, default=30000, help="Optional eval subset size.")
    train_p.add_argument("--warmup-steps", type=int, default=10)
    train_p.add_argument("--logging-step", type=int, default=1000)
    train_p.add_argument("--eval-steps", type=int, default=25)
    train_p.add_argument("--save-steps", type=int, default=None)
    train_p.add_argument("--drop-last", action="store_true", help="Drop last incomplete batch.")
    train_p.add_argument("--device-id", default=None, help="CUDA_VISIBLE_DEVICES override; use 'cpu' to force CPU.")
    train_p.add_argument("--balanced-label-batches", action="store_true",
                         help="Ensure every training batch contains both pair labels.")
    train_p.add_argument("--seed", type=int, default=20261129, help="Training and batch-order RNG seed.")

    infer_p = subparsers.add_parser("infer", help="Run inference to produce embeddings.")
    infer_p.add_argument("--model-path", required=True, help="Model checkpoint path.")
    infer_p.add_argument("--ds-path", required=True, help="Dataset directory.")
    infer_p.add_argument("--out-path", required=True, help="Where to write pickle (idx, embeddings).")
    infer_p.add_argument("--batch-size", type=int, default=256)
    infer_p.add_argument("--device-id", default=None, help="CUDA_VISIBLE_DEVICES override; use 'cpu' to force CPU.")

    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()

    device = set_device(args.device_id)

    if args.command == "train":
        cfg = TrainingConfig(
            model_path=args.model_path,
            train_ds=args.train_ds,
            eval_ds=args.eval_ds,
            output_dir=args.output_dir,
            batch_size=args.batch_size,
            eval_batch_size=args.eval_batch_size,
            num_epochs=args.epochs,
            lr=args.lr,
            train_size=args.train_size,
            eval_size=args.eval_size,
            warmup_steps=args.warmup_steps,
            logging_step=args.logging_step,
            eval_steps=args.eval_steps,
            save_steps=args.save_steps,
            drop_last=args.drop_last,
            balanced_label_batches=args.balanced_label_batches,
            seed=args.seed,
        )
        train_loop(cfg, device)
    elif args.command == "infer":
        cfg = InferenceConfig(
            model_path=args.model_path,
            ds_path=args.ds_path,
            out_path=args.out_path,
            batch_size=args.batch_size,
            device_id=args.device_id,
        )
        run_inference(cfg, device)


if __name__ == "__main__":
    main()
