from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class VisionEmotionNet(nn.Module):
    """Frame encoder + Transformer temporal model for cropped facial video.

    Expected input shape is ``[batch, frames, 3, height, width]``.
    Returns visual tokens with shape ``[batch, frames, embed_dim]``.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        transformer_layers: int = 2,
        attention_heads: int = 8,
        dropout: float = 0.15,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        self.frame_encoder = nn.Sequential(*list(backbone.children())[:-1])
        self.frame_projection = nn.Sequential(
            nn.Flatten(),
            nn.LayerNorm(backbone.fc.in_features),
            nn.Linear(backbone.fc.in_features, embed_dim),
            nn.GELU(),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=attention_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(encoder_layer, num_layers=transformer_layers)
        self.temporal_position = nn.Parameter(torch.randn(1, 64, embed_dim) * 0.02)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        batch_size, frame_count, channels, height, width = frames.shape
        flat_frames = frames.reshape(batch_size * frame_count, channels, height, width)
        encoded = self.frame_encoder(flat_frames)
        encoded = self.frame_projection(encoded)
        tokens = encoded.reshape(batch_size, frame_count, -1)
        if frame_count > self.temporal_position.size(1):
            raise ValueError(
                f"VisionEmotionNet supports up to {self.temporal_position.size(1)} frames, "
                f"received {frame_count}."
            )
        tokens = tokens + self.temporal_position[:, :frame_count]
        return self.temporal_encoder(tokens)
