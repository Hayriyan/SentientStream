from __future__ import annotations

import csv
import random
import subprocess
from pathlib import Path

import modal


APP_NAME = "sentient-stream-train"
VOLUME_NAME = "sentient-stream-volume"
MOUNT_PATH = Path("/vol")

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0")
    .pip_install_from_requirements("requirements.txt")
    .add_local_python_source("data", "models", "training")
)

EMOTIONS = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}


def _find_pairs(dataset_root: Path, video_ext: str, audio_ext: str) -> list[dict[str, str | int]]:
    labels = sorted(path.name for path in dataset_root.iterdir() if path.is_dir())
    label_to_index = {label: index for index, label in enumerate(labels)}
    rows: list[dict[str, str | int]] = []
    for label in labels:
        for video_path in sorted((dataset_root / label).glob(f"*{video_ext}")):
            audio_path = video_path.with_suffix(audio_ext)
            if audio_path.exists():
                rows.append(
                    {
                        "video_path": str(video_path),
                        "audio_path": str(audio_path),
                        "label": label_to_index[label],
                    }
                )
    return rows


def _parse_ravdess_filename(path: Path) -> str | None:
    parts = path.stem.split("-")
    if len(parts) != 7:
        return None
    modality, channel, emotion = parts[0], parts[1], parts[2]
    if modality != "01" or channel != "01":
        return None
    return EMOTIONS.get(emotion)


def _extract_audio(video_path: Path, audio_path: Path) -> None:
    if audio_path.exists():
        return
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        str(audio_path),
    ]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _prepare_ravdess_rows(raw_root: Path, output_root: Path) -> list[dict[str, str | int]]:
    label_to_index = {emotion: index for index, emotion in enumerate(EMOTIONS.values())}
    rows: list[dict[str, str | int]] = []
    for source_video in sorted(raw_root.rglob("*.mp4")):
        emotion = _parse_ravdess_filename(source_video)
        if emotion is None:
            continue
        emotion_dir = output_root / emotion
        emotion_dir.mkdir(parents=True, exist_ok=True)
        prepared_video = emotion_dir / source_video.name
        prepared_audio = prepared_video.with_suffix(".wav")
        if not prepared_video.exists():
            try:
                prepared_video.symlink_to(source_video.resolve())
            except OSError:
                prepared_video.write_bytes(source_video.read_bytes())
        _extract_audio(prepared_video, prepared_audio)
        rows.append(
            {
                "video_path": str(prepared_video),
                "audio_path": str(prepared_audio),
                "label": label_to_index[emotion],
            }
        )
    return rows


def _write_manifest(path: Path, rows: list[dict[str, str | int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["video_path", "audio_path", "label"])
        writer.writeheader()
        writer.writerows(rows)


@app.function(image=image, volumes={MOUNT_PATH: volume}, timeout=60 * 30)
def prepare_manifests(
    dataset_root: str = "/vol/datasets/ravdess_raw/Actor_01",
    output_dir: str = "/vol/manifests",
    val_ratio: float = 0.2,
    seed: int = 42,
    video_ext: str = ".mp4",
    audio_ext: str = ".wav",
) -> dict[str, str | int]:
    root = Path(dataset_root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist on Modal Volume: {root}")

    rows = _find_pairs(root, video_ext=video_ext, audio_ext=audio_ext)
    if not rows:
        raise ValueError(
            f"No paired {video_ext}/{audio_ext} files found under {root}. "
            "Expected folders like /vol/datasets/ravdess/happy/clip_001.mp4 and .wav."
        )

    random.Random(seed).shuffle(rows)
    val_size = max(1, int(len(rows) * val_ratio))
    val_rows = rows[:val_size]
    train_rows = rows[val_size:]

    manifest_dir = Path(output_dir)
    train_manifest = manifest_dir / "train_manifest.csv"
    val_manifest = manifest_dir / "val_manifest.csv"
    _write_manifest(train_manifest, train_rows)
    _write_manifest(val_manifest, val_rows)
    volume.commit()
    return {
        "total": len(rows),
        "train": len(train_rows),
        "val": len(val_rows),
        "train_manifest": str(train_manifest),
        "val_manifest": str(val_manifest),
    }


@app.function(image=image, volumes={MOUNT_PATH: volume}, timeout=60 * 60 * 2)
def prepare_ravdess_on_modal(
    raw_root: str = "/vol/datasets/ravdess_raw",
    output_root: str = "/vol/datasets/ravdess",
    output_dir: str = "/vol/manifests",
    val_ratio: float = 0.2,
    seed: int = 42,
) -> dict[str, str | int]:
    raw_path = Path(raw_root)
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw RAVDESS folder does not exist on Modal Volume: {raw_path}")

    rows = _prepare_ravdess_rows(raw_path, Path(output_root))
    if not rows:
        raise ValueError(
            f"No official RAVDESS audio-video speech .mp4 files found under {raw_path}. "
            "Expected files like Actor_01/01-01-03-01-01-01-01.mp4."
        )

    random.Random(seed).shuffle(rows)
    val_size = max(1, int(len(rows) * val_ratio))
    val_rows = rows[:val_size]
    train_rows = rows[val_size:]

    manifest_dir = Path(output_dir)
    train_manifest = manifest_dir / "train_manifest.csv"
    val_manifest = manifest_dir / "val_manifest.csv"
    full_manifest = manifest_dir / "manifest.csv"
    _write_manifest(full_manifest, rows)
    _write_manifest(train_manifest, train_rows)
    _write_manifest(val_manifest, val_rows)
    volume.commit()
    return {
        "total": len(rows),
        "train": len(train_rows),
        "val": len(val_rows),
        "prepared_dataset": output_root,
        "manifest": str(full_manifest),
        "train_manifest": str(train_manifest),
        "val_manifest": str(val_manifest),
    }


@app.function(
    image=image,
    gpu="A10G",
    volumes={MOUNT_PATH: volume},
    timeout=60 * 60 * 8,
)
def train_on_modal(
    train_manifest: str = "/vol/manifests/train_manifest.csv",
    val_manifest: str = "/vol/manifests/val_manifest.csv",
    num_classes: int = 8,
    epochs: int = 20,
    batch_size: int = 4,
    lr: float = 3e-4,
    workers: int = 2,
    checkpoint_dir: str = "/vol/checkpoints",
) -> str:
    from torch.utils.data import DataLoader

    from data.datasets import EmotionClipDataset
    from training.trainer import TrainerConfig, train

    train_dataset = EmotionClipDataset(train_manifest)
    val_dataset = EmotionClipDataset(val_manifest)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
    )
    config = TrainerConfig(
        num_classes=num_classes,
        epochs=epochs,
        learning_rate=lr,
        checkpoint_dir=checkpoint_dir,
    )
    train(train_loader, val_loader, config)
    volume.commit()
    return str(Path(checkpoint_dir) / "best.pt")


@app.local_entrypoint()
def main(
    action: str = "train",
    local_dir: str = "datasets",
    remote_dir: str = "/datasets",
    dataset_root: str = "/vol/datasets/ravdess",
    raw_root: str = "/vol/datasets/ravdess_raw",
    num_classes: int = 8,
    epochs: int = 20,
    batch_size: int = 4,
    lr: float = 3e-4,
) -> None:
    """Run SentientStream training tasks on Modal.

    Actions:
      upload  - upload a local dataset folder into the Modal Volume
      prepare - create train/validation manifests on the Modal Volume
      prepare-ravdess - convert raw official RAVDESS .mp4 files into paired data
      train   - train from existing manifests
      all     - upload, prepare, then train
      all-ravdess - upload, prepare raw RAVDESS, then train
    """

    if action in {"upload", "all", "all-ravdess"}:
        source = Path(local_dir)
        if not source.exists():
            raise FileNotFoundError(f"Local dataset folder not found: {source}")
        with volume.batch_upload(force=True) as batch:
            batch.put_directory(source, remote_dir)
        print(f"Uploaded {source} to Modal Volume {VOLUME_NAME}:{remote_dir}")

    if action in {"prepare", "all"}:
        result = prepare_manifests.remote(dataset_root=dataset_root)
        print(f"Prepared manifests: {result}")

    if action in {"prepare-ravdess", "all-ravdess"}:
        result = prepare_ravdess_on_modal.remote(raw_root=raw_root, output_root=dataset_root)
        print(f"Prepared RAVDESS: {result}")

    if action in {"train", "all", "all-ravdess"}:
        checkpoint = train_on_modal.remote(
            num_classes=num_classes,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
        )
        print(f"Best checkpoint saved on Modal Volume: {checkpoint}")
