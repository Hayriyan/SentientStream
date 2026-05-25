from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["video_path", "audio_path", "label"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Split a SentientStream manifest into train/val CSVs.")
    parser.add_argument("--input", required=True, help="Input manifest CSV.")
    parser.add_argument("--output-dir", default="datasets", help="Directory for split manifests.")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = read_rows(Path(args.input))
    if not rows:
        raise ValueError(f"No rows found in {args.input}")

    random.Random(args.seed).shuffle(rows)
    val_count = max(1, int(len(rows) * args.val_ratio))
    val_rows = rows[:val_count]
    train_rows = rows[val_count:]

    output_dir = Path(args.output_dir)
    train_path = output_dir / "train_manifest.csv"
    val_path = output_dir / "val_manifest.csv"
    write_rows(train_path, train_rows)
    write_rows(val_path, val_rows)
    print(f"Wrote {len(train_rows)} training rows to {train_path}")
    print(f"Wrote {len(val_rows)} validation rows to {val_path}")


if __name__ == "__main__":
    main()
