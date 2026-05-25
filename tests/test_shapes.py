import torch

from models.audio_net import AudioEmotionNet
from models.fusion_net import CrossAttentionFusion


def test_audio_encoder_shape() -> None:
    model = AudioEmotionNet(embed_dim=64, channels=(8, 16), gru_hidden=32)
    output = model(torch.randn(2, 1, 80, 128))
    assert output.shape[0] == 2
    assert output.shape[-1] == 64


def test_cross_attention_shape() -> None:
    fusion = CrossAttentionFusion(embed_dim=64, heads=4)
    output = fusion(torch.randn(2, 8, 64), torch.randn(2, 12, 64))
    assert output.shape == (2, 64)
