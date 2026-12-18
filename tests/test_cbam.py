from __future__ import annotations

import pytest
import torch

from cocoa_mcsdr.models.cbam import CBAM, ChannelAttention, SpatialAttention


def _input(batch: int = 2, channels: int = 32, height: int = 7, width: int = 7, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(batch, channels, height, width, generator=generator)


def test_channel_attention_shape_and_range() -> None:
    module = ChannelAttention(channels=32, reduction=16)
    x = _input(channels=32)
    attention = module(x)
    assert attention.shape == (2, 32, 1, 1)
    assert torch.all(attention > 0) and torch.all(attention < 1)
    assert torch.isfinite(attention).all()


def test_spatial_attention_shape_range_and_kernel_validation() -> None:
    module = SpatialAttention(kernel_size=7)
    x = _input(channels=16, height=9, width=5)
    attention = module(x)
    assert attention.shape == (2, 1, 9, 5)
    assert torch.all(attention > 0) and torch.all(attention < 1)
    with pytest.raises(ValueError):
        SpatialAttention(kernel_size=2)
    with pytest.raises(ValueError):
        SpatialAttention(kernel_size=0)


def test_cbam_forward_with_and_without_attention() -> None:
    module = CBAM(channels=24, reduction=8, kernel_size=7)
    x = _input(channels=24, height=8, width=6)
    refined = module(x)
    assert isinstance(refined, torch.Tensor)
    assert refined.shape == x.shape

    out = module(x, return_attention=True)
    assert isinstance(out, tuple) and len(out) == 3
    refined_attn, channel_refined, spatial_attention = out
    assert refined_attn.shape == x.shape
    assert channel_refined.shape == x.shape
    assert spatial_attention.shape == (2, 1, 8, 6)
    assert torch.all(spatial_attention > 0) and torch.all(spatial_attention < 1)
    # When attention maps are not requested, output must equal the refined map.
    assert torch.allclose(refined, refined_attn)


def test_cbam_channel_and_spatial_branches_receive_gradients() -> None:
    torch.manual_seed(0)
    module = CBAM(channels=16, reduction=4)
    x = _input(channels=16, height=6, width=6, seed=3).requires_grad_(True)
    refined, channel_refined, spatial_attention = module(x, return_attention=True)
    loss = refined.square().mean()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name, parameter in module.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert float(parameter.grad.abs().sum()) > 0.0, name
    # Explicitly confirm the two attention branches both received gradient signal.
    assert module.channel_attention.mlp[0].weight.grad is not None
    assert module.channel_attention.mlp[2].weight.grad is not None
    assert module.spatial_attention.conv.weight.grad is not None


def test_cbam_defaults_match_spec() -> None:
    module = CBAM(channels=64)
    assert module.channel_attention.mlp[0].out_features == 4
    assert module.spatial_attention.conv.kernel_size == (7, 7)
    assert module.spatial_attention.conv.padding == (3, 3)
    assert module.spatial_attention.conv.in_channels == 2
    assert module.spatial_attention.conv.out_channels == 1
    # Small channels use a hidden size of at least 1.
    tiny = ChannelAttention(channels=8, reduction=16)
    assert tiny.mlp[0].out_features == 1
