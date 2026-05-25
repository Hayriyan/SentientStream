from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a SentientStream manifest from paired files.")
    parser.add_argument("--root", required=True, help="Dataset root containing per-emotion folders.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--video-ext", default=".mp4")
    parser.add_argument("--audio-ext", default=".wav")
    args = parser.parse_args()

    root = Path(args.root)
    labels = sorted(path.name for path in root.iterdir() if path.is_dir())
    label_to_index = {label: index for index, label in enumerate(labels)}
    rows = []
    for label in labels:
        for video_path in sorted((root / label).glob(f"*{args.video_ext}")):
            audio_path = video_path.with_suffix(args.audio_ext)
            if audio_path.exists():
                rows.append(
                    {
                        "video_path": str(video_path),
                        "audio_path": str(audio_path),
                        "label": label_to_index[label],
                    }
                )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["video_path", "audio_path", "label"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {output}")


if __name__ == "__main__":
    main()
