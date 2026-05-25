from __future__ import annotations

import torch
from torch import nn

from .audio_net import AudioEmotionNet
from .vision_net import VisionEmotionNet


class CrossAttentionFusion(nn.Module):
    """Bidirectional cross-attention between visual and audio emotion tokens."""

    def __init__(self, embed_dim: int = 256, heads: int = 8, dropout: float = 0.15) -> None:
        super().__init__()
        self.visual_queries_audio = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=heads,
            dropout=dropout,
            batch_first=True,
        )
        self.audio_queries_visual = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=heads,
            dropout=dropout,
            batch_first=True,
        )
        self.visual_norm = nn.LayerNorm(embed_dim)
        self.audio_norm = nn.LayerNorm(embed_dim)
        self.fusion = nn.Sequential(
            nn.Linear(embed_dim * 4, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.GELU(),
        )

    def forward(self, visual_tokens: torch.Tensor, audio_tokens: torch.Tensor) -> torch.Tensor:
        visual_context, _ = self.visual_queries_audio(
            query=visual_tokens,
            key=audio_tokens,
            value=audio_tokens,
            need_weights=False,
        )
        audio_context, _ = self.audio_queries_visual(
            query=audio_tokens,
            key=visual_tokens,
            value=visual_tokens,
            need_weights=False,
        )
        visual_tokens = self.visual_norm(visual_tokens + visual_context)
        audio_tokens = self.audio_norm(audio_tokens + audio_context)
        visual_pooled = visual_tokens.mean(dim=1)
        audio_pooled = audio_tokens.mean(dim=1)
        fused = torch.cat(
            [
                visual_pooled,
                audio_pooled,
                torch.abs(visual_pooled - audio_pooled),
                visual_pooled * audio_pooled,
            ],
            dim=-1,
        )
        return self.fusion(fused)


class MultimodalFusionNet(nn.Module):
    def __init__(
        self,
        num_classes: int,
        embed_dim: int = 256,
        attention_heads: int = 8,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.audio = AudioEmotionNet(embed_dim=embed_dim, dropout=dropout)
        self.vision = VisionEmotionNet(embed_dim=embed_dim, dropout=dropout)
        self.fusion = CrossAttentionFusion(embed_dim=embed_dim, heads=attention_heads, dropout=dropout)
        self.classifier = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, num_classes),
        )

    def forward(self, frames: torch.Tensor, mel_spectrogram: torch.Tensor) -> torch.Tensor:
        visual_tokens = self.vision(frames)
        audio_tokens = self.audio(mel_spectrogram)
        fused = self.fusion(visual_tokens, audio_tokens)
        return self.classifier(fused)


class EmotionLabeler:
    def __init__(self, labels: list[str]) -> None:
        self.labels = labels

    def summarize(self, logits: torch.Tensor) -> list[dict[str, object]]:
        probabilities = logits.softmax(dim=-1)
        confidence, indices = probabilities.max(dim=-1)
        summaries = []
        for row, label_index, score in zip(probabilities, indices, confidence, strict=True):
            label = self.labels[int(label_index)]
            top_scores = torch.topk(row, k=min(3, len(self.labels)))
            ranked = [
                {"label": self.labels[int(index)], "confidence": float(value)}
                for value, index in zip(top_scores.values, top_scores.indices, strict=True)
            ]
            summaries.append(
                {
                    "emotion": label,
                    "confidence": float(score),
                    "reasoning": self._reasoning(label, float(score), ranked),
                    "top_emotions": ranked,
                }
            )
        return summaries

    @staticmethod
    def _reasoning(label: str, confidence: float, ranked: list[dict[str, object]]) -> str:
        runner_up = ranked[1]["label"] if len(ranked) > 1 else "no strong alternative"
        return (
            f"The fused audio-video embedding is most consistent with {label} "
            f"at {confidence:.1%} confidence. Cross-modal attention aligned facial dynamics "
            f"with speech prosody; the closest competing state is {runner_up}."
        )
