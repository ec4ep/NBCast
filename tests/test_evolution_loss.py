"""Evolution loss J_evo (M1-04): zero at a perfect, constant-motion forecast; weights and Sobel as in the paper."""

import pytest
import torch

from nhabe.models.evolution import evolution_loss, rain_weight, sobel


def test_zero_when_forecast_is_truth_and_motion_constant():
    y = torch.rand(2, 20, 16, 16) * 30
    motion = torch.ones(2, 20, 2, 16, 16) * 1.7
    ev = {"bilinear": y.clone(), "nearest": y.clone()}
    assert evolution_loss(y, ev, motion, torch.ones_like(y, dtype=torch.bool)).item() == pytest.approx(0, abs=1e-6)


def test_weight_is_clipped_at_24():
    assert torch.equal(rain_weight(torch.tensor([0.0, 5.0, 23.0, 100.0])), torch.tensor([1.0, 6.0, 24.0, 24.0]))


def test_accumulation_term_value_and_mask():
    y = torch.zeros(1, 2, 4, 4)
    y[0, 0, 0, 0] = 10.0
    ev = {"bilinear": torch.zeros_like(y), "nearest": torch.zeros_like(y)}
    motion = torch.zeros(1, 2, 2, 4, 4)
    mask = torch.ones_like(y, dtype=torch.bool)
    # one pixel off by 10 with w = 11, in both terms, over 32 valid cells
    assert evolution_loss(y, ev, motion, mask).item() == pytest.approx(2 * 10 * 11 / 32)
    mask[0, 0, 0, 0] = False
    assert evolution_loss(y, ev, motion, mask).item() == 0
    with pytest.raises(TypeError):
        evolution_loss(y, ev, motion, mask.to(torch.uint8))


def test_sobel_matches_paper_kernels_on_a_ramp():
    v = torch.arange(25.0).reshape(1, 1, 5, 5)  # +1 per column, +5 per row
    gx, gy = sobel(v)
    # kernels of eq. (7); only squares enter J_motion, so the sign convention (correlation) does not matter
    assert abs(gx[0, 0, 2, 2].item()) == 8.0 and abs(gy[0, 0, 2, 2].item()) == 40.0
    assert gx[0, 0, 0, 0].abs().item() == 4.0  # replicate padding: the corner sees a one-sided difference


def test_motion_term_penalises_rough_motion_weighted_by_rain():
    y = torch.zeros(1, 1, 8, 8)
    ev = {"bilinear": y, "nearest": y}
    mask = torch.ones_like(y, dtype=torch.bool)
    rough = torch.zeros(1, 1, 2, 8, 8)
    rough[..., 4, 4] = 1.0
    dry = evolution_loss(y, ev, rough, mask).item()
    assert dry > 0
    assert evolution_loss(y + 9.0, {"bilinear": y + 9, "nearest": y + 9}, rough, mask).item() == pytest.approx(10 * dry)
    assert evolution_loss(y, ev, rough, mask, lam=0).item() == 0


def test_gradcheck_motion_term():
    y = torch.rand(1, 2, 6, 6, dtype=torch.float64)
    ev = {"bilinear": y, "nearest": y}
    m = torch.rand(1, 2, 2, 6, 6, dtype=torch.float64, requires_grad=True)
    mask = torch.ones_like(y, dtype=torch.bool)
    assert torch.autograd.gradcheck(lambda a: evolution_loss(y, ev, a, mask), (m,))
