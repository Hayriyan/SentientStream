from __future__ import annotations

import argparse
import csv
import random
import shutil
import subprocess
from pathlib import Path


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


def parse_ravdess_filename(path: Path) -> tuple[str, str] | None:
    parts = path.stem.split("-")
    if len(parts) != 7:
        return None
    modality, channel, emotion = parts[0], parts[1], parts[2]
    if modality != "01" or channel != "01":
        return None
    if emotion not in EMOTIONS:
        return None
    return EMOTIONS[emotion], emotion


def link_or_copy_video(source: Path, destination: Path, copy_video: bool) -> None:
    if destination.exists():
        return
    if copy_video:
        shutil.copy2(source, destination)
        return
    try:
        destination.symlink_to(source.resolve())
    except OSError:
        shutil.copy2(source, destination)


def extract_audio(video_path: Path, audio_path: Path, overwrite: bool) -> None:
    if audio_path.exists() and not overwrite:
        return
    command = [
        "ffmpeg",
        "-y" if overwrite else "-n",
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


def write_manifest(path: Path, rows: list[dict[str, str | int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["video_path", "audio_path", "label"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare official RAVDESS video speech files for SentientStream training."
    )
    parser.add_argument("--raw-root", required=True, help="Folder containing extracted RAVDESS .mp4 files.")
    parser.add_argument("--output-root", default="datasets/ravdess")
    parser.add_argument("--manifest", default="datasets/manifest.csv")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--copy-video", action="store_true", help="Copy videos instead of symlinking them.")
    parser.add_argument("--overwrite-audio", action="store_true")
    args = parser.parse_args()

    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required. Install it with: brew install ffmpeg")

    raw_root = Path(args.raw_root)
    output_root = Path(args.output_root)
    if not raw_root.exists():
        raise FileNotFoundError(f"Raw RAVDESS folder not found: {raw_root}")

    rows: list[dict[str, str | int]] = []
    label_to_index = {emotion: index for index, emotion in enumerate(EMOTIONS.values())}
    videos = sorted(raw_root.rglob("*.mp4"))
    for source_video in videos:
        parsed = parse_ravdess_filename(source_video)
        if parsed is None:
            continue
        emotion, _ = parsed
        emotion_dir = output_root / emotion
        emotion_dir.mkdir(parents=True, exist_ok=True)
        prepared_video = emotion_dir / source_video.name
        prepared_audio = prepared_video.with_suffix(".wav")

        link_or_copy_video(source_video, prepared_video, copy_video=args.copy_video)
        extract_audio(prepared_video, prepared_audio, overwrite=args.overwrite_audio)
        rows.append(
            {
                "video_path": str(prepared_video),
                "audio_path": str(prepared_audio),
                "label": label_to_index[emotion],
            }
        )

    if not rows:
        raise ValueError(
            f"No audio-video speech .mp4 files found under {raw_root}. "
            "Use the official Video_Speech_Actor_XX.zip files, then extract them first."
        )

    write_manifest(Path(args.manifest), rows)

    random.Random(args.seed).shuffle(rows)
    val_count = max(1, int(len(rows) * args.val_ratio))
    write_manifest(Path("datasets/train_manifest.csv"), rows[val_count:])
    write_manifest(Path("datasets/val_manifest.csv"), rows[:val_count])

    print(f"Prepared {len(rows)} RAVDESS samples in {output_root}")
    print(f"Wrote full manifest to {args.manifest}")
    print("Wrote train split to datasets/train_manifest.csv")
    print("Wrote validation split to datasets/val_manifest.csv")


if __name__ == "__main__":
    main()
