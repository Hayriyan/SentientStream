from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

    from .preprocess import AudioPreprocessor, VideoPreprocessor

try:
    from torch.utils.data import Dataset
except ModuleNotFoundError:
    class Dataset:  # type: ignore[no-redef]
        pass


@dataclass(frozen=True)
class EmotionSample:
    video_path: Path
    audio_path: Path
    label: int


class EmotionClipDataset(Dataset):
    """CSV-backed multimodal dataset.

    Manifest columns: ``video_path,audio_path,label``. Paths may be absolute or
    relative to the manifest directory.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        audio_preprocessor: "AudioPreprocessor | None" = None,
        video_preprocessor: "VideoPreprocessor | None" = None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.root = self.manifest_path.parent
        self.samples = self._read_manifest()
        if audio_preprocessor is None or video_preprocessor is None:
            try:
                from .preprocess import AudioPreprocessor, VideoPreprocessor
            except ImportError:
                from preprocess import AudioPreprocessor, VideoPreprocessor

        self.audio_preprocessor = audio_preprocessor or AudioPreprocessor()
        self.video_preprocessor = video_preprocessor or VideoPreprocessor()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, "torch.Tensor"]:
        import torch

        sample = self.samples[index]
        return {
            "frames": self.video_preprocessor(sample.video_path),
            "mel": self.audio_preprocessor(sample.audio_path),
            "label": torch.tensor(sample.label, dtype=torch.long),
        }

    def _read_manifest(self) -> list[EmotionSample]:
        if not self.manifest_path.exists():
            raise FileNotFoundError(
                f"Manifest not found: {self.manifest_path}\n"
                "Create one first, for example:\n"
                "  python scripts/make_manifest.py --root datasets/ravdess --output datasets/manifest.csv\n"
                "  python scripts/split_manifest.py --input datasets/manifest.csv --output-dir datasets"
            )
        with self.manifest_path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            samples = []
            for row in reader:
                video_path = self._resolve(row["video_path"])
                audio_path = self._resolve(row["audio_path"])
                samples.append(EmotionSample(video_path, audio_path, int(row["label"])))
        if not samples:
            raise ValueError(f"Manifest contains no samples: {self.manifest_path}")
        return samples

    def _resolve(self, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else self.root / path


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Validate a SentientStream dataset manifest.")
    parser.add_argument("manifest", help="CSV with video_path,audio_path,label columns.")
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}\n"
            "Create one first, for example:\n"
            "  python scripts/make_manifest.py --root datasets/ravdess --output datasets/manifest.csv\n"
            "  python scripts/split_manifest.py --input datasets/manifest.csv --output-dir datasets"
        )

    with manifest_path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Manifest contains no samples: {manifest_path}")

    print(f"Loaded {len(rows)} samples from {manifest_path}")
    print("First sample:")
    print(f"  video: {rows[0]['video_path']}")
    print(f"  audio: {rows[0]['audio_path']}")
    print(f"  label: {rows[0]['label']}")


if __name__ == "__main__":
    main()
