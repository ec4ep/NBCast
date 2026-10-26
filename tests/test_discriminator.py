"""Temporal discriminator and pool regulariser of NowcastNet-FT step 2 (M1-06)."""

import torch
from torch import nn

from nhabe.models.discriminator import TemporalDiscriminator, scale
from nhabe.models.nowcastnet_ft import pool_loss


def test_shapes_and_first_layer_channels():
    d = TemporalDiscriminator()
    assert d.blocks[0].a[1].in_channels == 64 + 4 * 26 + 8 * 10  # 248 = 2D + short 3D + full-horizon 3D
    for size in (64, 128):
        out = d(torch.rand(2, 9, size, size) * 20, torch.rand(2, 20, size, size) * 20)
        assert out.shape == (2, 1, size // 16, size // 16) and torch.isfinite(out).all()


def test_every_convolution_is_spectrally_normalised():
    convs = [m for m in TemporalDiscriminator().modules() if isinstance(m, nn.Conv2d | nn.Conv3d)]
    assert len(convs) == 12 and all(hasattr(m, "parametrizations") for m in convs)


def test_gradient_reaches_generated_frames():
    future = (torch.rand(1, 20, 64, 64) * 10).requires_grad_()
    TemporalDiscriminator()(torch.rand(1, 9, 64, 64), future).sum().backward()
    assert future.grad is not None and future.grad.abs().sum() > 0


def test_input_scale_caps_at_128():
    assert torch.allclose(scale(torch.tensor([0.0, 128.0, 500.0, -1.0])), torch.tensor([0.0, 1.0, 1.0, 0.0]))


def test_pool_loss_zero_for_perfect_members_and_masked_outside():
    y = torch.rand(2, 20, 32, 32) * 30
    mask = torch.ones_like(y, dtype=torch.bool)
    assert pool_loss(y, y.repeat(3, 1, 1, 1), mask, 3).item() < 1e-4  # float32 mean of equal members
    fakes = y.repeat(3, 1, 1, 1)
    fakes[:, :, :8] += 50  # wrong only in rows the mask excludes (pooling window reaches row 11)
    mask[:, :, :12] = False
    assert pool_loss(y, fakes, mask, 3).item() < 1e-4
    assert pool_loss(y, fakes + 1, mask, 3).item() > 1
