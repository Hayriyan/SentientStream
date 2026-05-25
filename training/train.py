from __future__ import annotations

import argparse

from torch.utils.data import DataLoader

from data.datasets import EmotionClipDataset
from training.trainer import TrainerConfig, train


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SentientStream multimodal emotion model.")
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--val-manifest", required=True)
    parser.add_argument("--num-classes", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_dataset = EmotionClipDataset(args.train_manifest)
    val_dataset = EmotionClipDataset(args.val_manifest)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )
    config = TrainerConfig(
        num_classes=args.num_classes,
        epochs=args.epochs,
        learning_rate=args.lr,
        checkpoint_dir=args.checkpoint_dir,
    )
    train(train_loader, val_loader, config)


if __name__ == "__main__":
    main()
