from __future__ import annotations

import argparse
from pathlib import Path

import torch

from models.fusion_net import MultimodalFusionNet


def main() -> None:
    parser = argparse.ArgumentParser(description="Export SentientStream model to ONNX.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="deployment/sentient_stream.onnx")
    parser.add_argument("--num-classes", type=int, default=8)
    args = parser.parse_args()

    model = MultimodalFusionNet(num_classes=args.num_classes)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint["model"])
    model.eval()

    frames = torch.randn(1, 16, 3, 112, 112)
    mel = torch.randn(1, 1, 80, 251)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (frames, mel),
        output_path,
        input_names=["frames", "mel_spectrogram"],
        output_names=["emotion_logits"],
        dynamic_axes={
            "frames": {0: "batch"},
            "mel_spectrogram": {0: "batch", 3: "audio_time"},
            "emotion_logits": {0: "batch"},
        },
        opset_version=17,
    )
    print(f"Exported {output_path}")


if __name__ == "__main__":
    main()
