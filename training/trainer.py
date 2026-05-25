from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.fusion_net import MultimodalFusionNet
from training.losses import FocalLoss
from training.schedulers import WarmupCosineScheduler


@dataclass(frozen=True)
class TrainerConfig:
    num_classes: int
    epochs: int = 20
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    warmup_ratio: float = 0.08
    mixed_precision: bool = True
    checkpoint_dir: str = "checkpoints"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def train(
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: TrainerConfig,
) -> MultimodalFusionNet:
    model = MultimodalFusionNet(num_classes=config.num_classes).to(config.device)
    optimizer = AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    total_steps = max(1, len(train_loader) * config.epochs)
    scheduler = WarmupCosineScheduler(
        optimizer=optimizer,
        warmup_steps=int(total_steps * config.warmup_ratio),
        total_steps=total_steps,
    )
    criterion: nn.Module = FocalLoss(gamma=2.0)
    scaler = GradScaler(enabled=config.mixed_precision and config.device.startswith("cuda"))
    checkpoint_dir = Path(config.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_accuracy = 0.0

    for epoch in range(config.epochs):
        model.train()
        running_loss = 0.0
        progress = tqdm(train_loader, desc=f"epoch {epoch + 1}/{config.epochs}")
        for batch in progress:
            frames = batch["frames"].to(config.device, non_blocking=True)
            mel = batch["mel"].to(config.device, non_blocking=True)
            labels = batch["label"].to(config.device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=scaler.is_enabled()):
                logits = model(frames=frames, mel_spectrogram=mel)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += float(loss.detach())
            progress.set_postfix(loss=running_loss / max(1, progress.n + 1))

        metrics = evaluate(model, val_loader, criterion, config.device)
        if metrics["accuracy"] >= best_accuracy:
            best_accuracy = metrics["accuracy"]
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": config.__dict__,
                    "metrics": metrics,
                },
                checkpoint_dir / "best.pt",
            )
        print(f"val_loss={metrics['loss']:.4f} val_accuracy={metrics['accuracy']:.3f}")

    return model


@torch.no_grad()
def evaluate(
    model: MultimodalFusionNet,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    count = 0
    for batch in loader:
        frames = batch["frames"].to(device, non_blocking=True)
        mel = batch["mel"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        logits = model(frames=frames, mel_spectrogram=mel)
        loss = criterion(logits, labels)
        total_loss += float(loss) * labels.numel()
        correct += int((logits.argmax(dim=-1) == labels).sum())
        count += labels.numel()
    return {"loss": total_loss / max(1, count), "accuracy": correct / max(1, count)}
