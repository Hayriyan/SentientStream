from __future__ import annotations

import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=(2, 2)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AudioEmotionNet(nn.Module):
    """CNN + BiGRU encoder for Mel-spectrogram emotion cues.

    Expected input shape is ``[batch, 1, n_mels, time]``.
    Returns a sequence embedding ``[batch, audio_tokens, embed_dim]``.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        channels: tuple[int, int, int] = (32, 64, 128),
        gru_hidden: int = 128,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        in_channels = 1
        for out_channels in channels:
            blocks.append(ConvBlock(in_channels, out_channels))
            in_channels = out_channels

        self.cnn = nn.Sequential(*blocks)
        self.frequency_pool = nn.AdaptiveAvgPool2d((1, None))
        self.temporal_model = nn.GRU(
            input_size=channels[-1],
            hidden_size=gru_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.projection = nn.Sequential(
            nn.LayerNorm(gru_hidden * 2),
            nn.Linear(gru_hidden * 2, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, mel_spectrogram: torch.Tensor) -> torch.Tensor:
        features = self.cnn(mel_spectrogram)
        features = self.frequency_pool(features).squeeze(2)
        features = features.transpose(1, 2)
        sequence, _ = self.temporal_model(features)
        return self.projection(sequence)
