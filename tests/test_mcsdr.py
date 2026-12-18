from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from cocoa_mcsdr.losses.mcsdr import (
    LossBreakdown,
    MCSDRLoss,
    MCSDRLossOutput,
    bounded_penalty,
    compute_attention_disagreement,
    compute_class_weights,
    compute_total_loss,
    jsd_divergence,
    normalized_disagreement,
    summarize_disagreement,
)


def test_compute_class_weights_formula_mean_one_and_alpha_behavior() -> None:
    counts = [100, 60, 10]
    alpha = 0.5
    weights = compute_class_weights(counts, alpha=alpha)
    expected = torch.tensor([c ** (-alpha) for c in counts], dtype=torch.float64)
    expected = (expected / expected.mean()).to(torch.float32)
    assert torch.allclose(weights, expected, atol=1e-6)
    assert float(weights.mean()) == pytest.approx(1.0, abs=1e-6)
    # Minority class must get the largest weight; majority class the smallest.
    assert float(weights[2]) > float(weights[1]) > float(weights[0])
    # Higher alpha increases minority emphasis.
    stronger = compute_class_weights(counts, alpha=0.75)
    assert float(stronger[2] / stronger[0]) > float(weights[2] / weights[0])
    # alpha=0 is invalid per validation; counts must be positive.
    with pytest.raises(ValueError):
        compute_class_weights(counts, alpha=0.0)
    with pytest.raises(ValueError):
        compute_class_weights([10, 0, 5], alpha=0.5)
    assert weights.dtype == torch.float32


def test_jsd_and_normalized_disagreement_extremes() -> None:
    identical = torch.tensor([[0.7, 0.2, 0.1], [1 / 3, 1 / 3, 1 / 3]])
    assert torch.allclose(jsd_divergence(identical, identical), torch.zeros(2), atol=1e-6)
    assert torch.allclose(normalized_disagreement(identical, identical), torch.zeros(2), atol=1e-6)

    p = torch.tensor([[1.0, 0.0, 0.0]])
    q = torch.tensor([[0.0, 1.0, 0.0]])
    jsd = jsd_divergence(p, q)
    assert float(jsd) == pytest.approx(math.log(2.0), abs=1e-6)
    divergence = normalized_disagreement(p, q)
    assert float(divergence) == pytest.approx(1.0, abs=1e-6)

    random_p = torch.softmax(torch.randn(100, 3, generator=torch.Generator().manual_seed(0)), dim=-1)
    random_q = torch.softmax(torch.randn(100, 3, generator=torch.Generator().manual_seed(1)), dim=-1)
    d = normalized_disagreement(random_p, random_q)
    assert d.shape == (100,)
    assert torch.all(d >= 0.0) and torch.all(d <= 1.0)
    assert torch.isfinite(d).all()


def test_bounded_penalty_is_zero_inside_and_positive_outside() -> None:
    d = torch.tensor([0.0, 0.049, 0.05, 0.15, 0.25, 0.251, 0.6, 1.0])
    penalty = bounded_penalty(d, delta_min=0.05, delta_max=0.25)
    expected = torch.tensor([0.05**2, 0.001**2, 0.0, 0.0, 0.0, 0.001**2, 0.35**2, 0.75**2])
    assert torch.allclose(penalty, expected, atol=1e-8)
    assert torch.isfinite(penalty).all()


def test_compute_attention_disagreement_matches_manual_formula_and_shapes() -> None:
    torch.manual_seed(0)
    channel_refined = torch.randn(2, 4, 3, 3)
    spatial_attention = torch.rand(2, 1, 3, 3)
    value = compute_attention_disagreement(channel_refined, spatial_attention)
    assert value.shape == (2,)
    assert value.dtype == torch.float32
    a_c = channel_refined.abs().mean(dim=1)
    p_c = torch.softmax(a_c.flatten(1), dim=1)
    p_s = torch.softmax(spatial_attention.flatten(1), dim=1)
    manual = normalized_disagreement(p_c, p_s)
    assert torch.allclose(value, manual, atol=1e-6)

    # Squeezed spatial input (B,H,W) is accepted too.
    squeezed = compute_attention_disagreement(channel_refined, spatial_attention.squeeze(1))
    assert torch.allclose(squeezed, value, atol=1e-6)

    with pytest.raises(ValueError):
        compute_attention_disagreement(channel_refined, torch.rand(2, 2, 3, 3))
    with pytest.raises(ValueError):
        compute_attention_disagreement(channel_refined, torch.rand(2, 1, 4, 3))

    # Zero/constant inputs must remain finite (epsilon guards the log).
    zeros = compute_attention_disagreement(torch.zeros(2, 4, 3, 3), torch.zeros(2, 1, 3, 3))
    assert torch.isfinite(zeros).all()
    assert torch.allclose(zeros, torch.zeros(2), atol=1e-6)
    constant = compute_attention_disagreement(
        torch.ones(2, 4, 3, 3), torch.full((2, 1, 3, 3), 0.5)
    )
    assert torch.isfinite(constant).all()


def test_compute_attention_disagreement_receives_gradients_on_both_branches() -> None:
    channel_refined = torch.randn(2, 5, 4, 4, requires_grad=True)
    spatial_attention = torch.rand(2, 1, 4, 4, requires_grad=True)
    d = compute_attention_disagreement(channel_refined, spatial_attention)
    d.sum().backward()
    assert channel_refined.grad is not None and torch.isfinite(channel_refined.grad).all()
    assert spatial_attention.grad is not None and torch.isfinite(spatial_attention.grad).all()
    assert float(channel_refined.grad.abs().sum()) > 0.0
    assert float(spatial_attention.grad.abs().sum()) > 0.0


def test_compute_attention_disagreement_casts_half_inputs_to_float32() -> None:
    channel_refined = torch.randn(2, 4, 4, 4).half().requires_grad_(True)
    spatial_attention = torch.rand(2, 1, 4, 4).half().requires_grad_(True)
    d = compute_attention_disagreement(channel_refined, spatial_attention)
    assert d.dtype == torch.float32
    assert d.shape == (2,)
    assert torch.isfinite(d).all()


def test_mcsdr_loss_uniform_vs_minority_and_loss_value() -> None:
    class_counts = [100, 60, 10]
    channel_refined = torch.zeros(4, 3, 2, 2)
    channel_refined[0, :, 0, 0] = 5.0  # concentrated spatial energy -> high disagreement vs flat A_s
    channel_refined[1] = torch.ones(3, 2, 2)  # flat energy -> matches flat A_s -> D=0
    channel_refined[2, :, 0, 0] = 5.0  # concentrated on a Monilia sample
    channel_refined[3] = torch.ones(3, 2, 2)
    spatial_attention = torch.full((4, 1, 2, 2), 0.25)
    targets = torch.tensor([0, 0, 2, 0])  # one monilia sample

    minority = MCSDRLoss(
        alpha=0.5,
        delta_min=0.05,
        delta_max=0.25,
        weighting="minority",
        class_counts=class_counts,
    )
    uniform = MCSDRLoss(
        alpha=0.5,
        delta_min=0.05,
        delta_max=0.25,
        weighting="uniform",
        class_counts=class_counts,
    )
    out_minority = minority(channel_refined, spatial_attention, targets)
    out_uniform = uniform(channel_refined, spatial_attention, targets)
    assert isinstance(out_minority, MCSDRLossOutput)
    for tensor in (out_minority.loss, out_minority.disagreement, out_minority.penalty, out_minority.sample_weights):
        assert torch.isfinite(tensor).all()
    assert out_minority.loss.ndim == 0
    assert out_minority.disagreement.shape == (4,)
    assert out_minority.penalty.shape == (4,)
    assert out_minority.sample_weights.shape == (4,)
    assert torch.allclose(out_uniform.sample_weights, torch.ones(4))
    weights = compute_class_weights(class_counts, alpha=0.5)
    assert torch.allclose(out_minority.sample_weights, weights[targets], atol=1e-6)
    expected_loss = (out_minority.sample_weights * out_minority.penalty).mean()
    assert torch.allclose(out_minority.loss, expected_loss, atol=1e-6)
    assert float(out_minority.loss) > float(out_uniform.loss)
    # The monilia sample must have the largest sample weight.
    assert float(out_minority.sample_weights[2]) == float(out_minority.sample_weights.max())
    assert float(out_uniform.penalty[1].detach()) == pytest.approx(0.05**2, abs=1e-6)
    assert float(out_uniform.penalty[3].detach()) == pytest.approx(float(out_uniform.penalty[1].detach()))

    with pytest.raises(ValueError):
        MCSDRLoss(alpha=0.5, delta_min=0.05, delta_max=0.25, weighting="minority")
    with pytest.raises(ValueError):
        MCSDRLoss(alpha=0.5, delta_min=0.3, delta_max=0.25, weighting="uniform")
    with pytest.raises(ValueError):
        MCSDRLoss(alpha=0.5, delta_min=0.05, delta_max=0.25, weighting="inverse", class_counts=class_counts)


def test_mcsdr_loss_no_penalty_inside_bounds_and_gradients() -> None:
    channel_refined = torch.randn(3, 4, 4, 4, requires_grad=True)
    spatial_attention = torch.rand(3, 1, 4, 4, requires_grad=True)
    loss_fn = MCSDRLoss(alpha=0.5, delta_min=0.0, delta_max=1.0, weighting="uniform", class_counts=[1, 2, 3])
    out = loss_fn(channel_refined, spatial_attention, torch.tensor([0, 1, 2]))
    assert float(out.loss.detach()) == 0.0
    assert torch.allclose(out.penalty, torch.zeros(3))
    # Gradient is zero because penalty is flat inside [0, 1], but graph remains usable.
    out.loss.backward()
    assert channel_refined.grad is not None and spatial_attention.grad is not None


def test_mcsdr_loss_gradient_flows_when_penalty_active() -> None:
    # Bounds exclude D=0 so the disagreement penalty is active on the constant case.
    channel_refined = torch.randn(2, 4, 4, 4, requires_grad=True)
    spatial_attention = torch.rand(2, 1, 4, 4, requires_grad=True)
    loss_fn = MCSDRLoss(alpha=0.5, delta_min=0.4, delta_max=0.8, weighting="minority", class_counts=[10, 20, 30])
    out = loss_fn(channel_refined, spatial_attention, torch.tensor([0, 2]))
    assert float(out.loss.detach()) > 0.0
    out.loss.backward()
    assert channel_refined.grad is not None and torch.isfinite(channel_refined.grad).all()
    assert spatial_attention.grad is not None and torch.isfinite(spatial_attention.grad).all()
    assert float(channel_refined.grad.abs().sum()) > 0.0
    assert float(spatial_attention.grad.abs().sum()) > 0.0


def test_mcsdr_loss_accepts_half_inputs_via_float32_cast() -> None:
    channel_refined = torch.randn(2, 4, 4, 4).half()
    spatial_attention = torch.rand(2, 1, 4, 4).half()
    loss_fn = MCSDRLoss(alpha=0.5, delta_min=0.05, delta_max=0.25, weighting="uniform", class_counts=[1, 1, 1])
    out = loss_fn(channel_refined, spatial_attention, torch.tensor([0, 1]))
    assert out.disagreement.dtype == torch.float32
    assert torch.isfinite(out.loss)


def test_compute_total_loss_combines_ce_and_mcsdr() -> None:
    logits = torch.tensor([[2.0, 0.0, -1.0], [0.0, 1.0, 2.0]], requires_grad=True)
    targets = torch.tensor([0, 2])
    channel_refined = torch.randn(2, 4, 3, 3, requires_grad=True)
    spatial = torch.rand(2, 1, 3, 3, requires_grad=True)
    loss_fn = MCSDRLoss(alpha=0.5, delta_min=0.2, delta_max=0.4, weighting="minority", class_counts=[5, 10, 20])
    mcsdr_out = loss_fn(channel_refined, spatial, targets)
    lambda_ = 0.1
    breakdown = compute_total_loss(
        logits,
        targets,
        ce_weight=None,
        mcsdr_loss_fn=loss_fn,
        mcsdr_output=mcsdr_out,
        lambda_=lambda_,
    )
    assert isinstance(breakdown, LossBreakdown)
    expected_ce = F.cross_entropy(logits.float(), targets.long())
    assert float(breakdown.ce.detach()) == pytest.approx(float(expected_ce.detach()), abs=1e-6)
    assert float(breakdown.mcsdr.detach()) == pytest.approx(float(mcsdr_out.loss.detach()), abs=1e-6)
    assert float(breakdown.total.detach()) == pytest.approx(
        float((expected_ce + lambda_ * mcsdr_out.loss).detach()), abs=1e-6
    )
    breakdown.total.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert channel_refined.grad is not None and float(channel_refined.grad.abs().sum()) > 0.0
    assert spatial.grad is not None and float(spatial.grad.abs().sum()) > 0.0

    weighted = compute_total_loss(
        logits.detach().requires_grad_(True),
        targets,
        ce_weight=torch.tensor([1.0, 1.0, 2.5]),
        mcsdr_loss_fn=loss_fn,
        mcsdr_output=mcsdr_out,
        lambda_=0.0,
    )
    expected_weighted = F.cross_entropy(logits.detach().float(), targets.long(), weight=torch.tensor([1.0, 1.0, 2.5]))
    assert float(weighted.ce.detach()) == pytest.approx(float(expected_weighted.detach()), abs=1e-6)
    assert float(weighted.total.detach()) == pytest.approx(float(expected_weighted.detach()), abs=1e-6)

    plain = compute_total_loss(logits, targets)
    assert plain.mcsdr is None
    assert plain.disagreement is None
    assert float(plain.total.detach()) == pytest.approx(float(expected_ce.detach()), abs=1e-6)
    with pytest.raises(ValueError):
        compute_total_loss(logits, targets, mcsdr_loss_fn=loss_fn, mcsdr_output=None, lambda_=0.1)


def test_summarize_disagreement_quantiles_and_outside_fraction() -> None:
    values = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    summary = summarize_disagreement(values, delta_min=0.05, delta_max=0.85)
    assert summary["count"] == len(values)
    assert summary["mean"] == pytest.approx(0.5)
    assert summary["median"] == pytest.approx(0.5)
    expected_q = torch.quantile(torch.tensor(values), torch.tensor([0.10, 0.25, 0.75, 0.90])).tolist()
    assert summary["q10"] == pytest.approx(expected_q[0])
    assert summary["q25"] == pytest.approx(expected_q[1])
    assert summary["q75"] == pytest.approx(expected_q[2])
    assert summary["q90"] == pytest.approx(expected_q[3])
    # 0.0 (< 0.05), 0.9, and 1.0 (> 0.85) are outside bounds.
    assert summary["outside_bounds_frac"] == pytest.approx(3 / len(values))
    empty = summarize_disagreement([], delta_min=0.05, delta_max=0.25)
    assert empty["count"] == 0
    assert math.isnan(empty["mean"])
