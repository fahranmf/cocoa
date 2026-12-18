"""Minority-Aware Channel-Spatial Disagreement Regularization (MCSDR)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class MCSDRLossOutput:
    loss: torch.Tensor
    disagreement: torch.Tensor
    penalty: torch.Tensor
    sample_weights: torch.Tensor


@dataclass
class LossBreakdown:
    total: torch.Tensor
    ce: torch.Tensor
    mcsdr: torch.Tensor | None = None
    disagreement: torch.Tensor | None = None
    penalty: torch.Tensor | None = None


def compute_class_weights(
    class_counts: Sequence[int],
    alpha: float,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Compute normalized minority-aware class weights (mean equals 1)."""
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    counts = torch.as_tensor(list(class_counts), dtype=torch.float64, device=device)
    if counts.numel() == 0 or torch.any(counts <= 0):
        raise ValueError("class_counts must contain positive counts for every class")
    raw = counts.pow(-float(alpha))
    weights = raw / raw.mean()
    return weights.to(dtype=dtype)


def jsd_divergence(
    p: torch.Tensor,
    q: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Jensen-Shannon divergence for probability rows; returns per-row values."""
    p = p.clamp_min(eps)
    q = q.clamp_min(eps)
    m = (0.5 * (p + q)).clamp_min(eps)
    kl_p = torch.sum(p * (torch.log(p) - torch.log(m)), dim=-1)
    kl_q = torch.sum(q * (torch.log(q) - torch.log(m)), dim=-1)
    return 0.5 * (kl_p + kl_q)


def normalized_disagreement(
    p: torch.Tensor,
    q: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """D = JSD(P, Q) / ln(2), clamped to [0, 1]."""
    value = jsd_divergence(p, q, eps=eps) / math.log(2.0)
    return value.clamp(0.0, 1.0)


def bounded_penalty(
    disagreement: torch.Tensor,
    delta_min: float,
    delta_max: float,
) -> torch.Tensor:
    lower = torch.clamp(float(delta_min) - disagreement, min=0.0)
    upper = torch.clamp(disagreement - float(delta_max), min=0.0)
    return lower.pow(2) + upper.pow(2)


def compute_attention_disagreement(
    channel_refined: torch.Tensor,
    spatial_attention: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Return per-sample normalized attention disagreement D in float32.

    ``channel_refined`` is F_c (B,C,H,W); ``spatial_attention`` is A_s (B,1,H,W)
    or already squeezed (B,H,W). Gradients flow to both attention branches.
    """
    channel_refined = channel_refined.float()
    spatial_attention = spatial_attention.float()
    if spatial_attention.dim() == 4:
        if spatial_attention.shape[1] != 1:
            raise ValueError("spatial_attention must have one channel")
        spatial_attention = spatial_attention.squeeze(1)
    if channel_refined.dim() != 4 or spatial_attention.dim() != 3:
        raise ValueError("Expected channel_refined (B,C,H,W) and spatial_attention (B,1,H,W)")

    channel_activation = channel_refined.abs().mean(dim=1)
    if channel_activation.shape != spatial_attention.shape:
        raise ValueError(
            "Channel-induced and spatial attention maps must share spatial shape: "
            f"{tuple(channel_activation.shape)} vs {tuple(spatial_attention.shape)}"
        )
    p_c = torch.softmax(channel_activation.flatten(1), dim=1)
    p_s = torch.softmax(spatial_attention.flatten(1), dim=1)
    return normalized_disagreement(p_c, p_s, eps=eps)


def summarize_disagreement(
    values: Sequence[float] | np.ndarray,
    delta_min: float,
    delta_max: float,
) -> dict[str, float | int]:
    """Summarize per-sample D values for validation/reporting."""
    array = np.asarray(list(values) if not isinstance(values, np.ndarray) else values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return {
            "count": 0,
            "mean": float("nan"),
            "median": float("nan"),
            "q10": float("nan"),
            "q25": float("nan"),
            "q75": float("nan"),
            "q90": float("nan"),
            "outside_bounds_frac": float("nan"),
            "delta_min": float(delta_min),
            "delta_max": float(delta_max),
        }
    q10, q25, median, q75, q90 = np.quantile(array, [0.10, 0.25, 0.50, 0.75, 0.90])
    outside = (array < float(delta_min)) | (array > float(delta_max))
    return {
        "count": int(array.size),
        "mean": float(array.mean()),
        "median": float(median),
        "q10": float(q10),
        "q25": float(q25),
        "q75": float(q75),
        "q90": float(q90),
        "outside_bounds_frac": float(outside.mean()),
        "delta_min": float(delta_min),
        "delta_max": float(delta_max),
    }


class MCSDRLoss(nn.Module):
    def __init__(
        self,
        alpha: float,
        delta_min: float,
        delta_max: float,
        weighting: str = "minority",
        class_counts: Sequence[int] | None = None,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        if weighting not in {"uniform", "minority"}:
            raise ValueError("weighting must be 'uniform' or 'minority'")
        if not (0.0 <= float(delta_min) < float(delta_max) <= 1.0):
            raise ValueError("Require 0 <= delta_min < delta_max <= 1")
        if weighting == "minority" and class_counts is None:
            raise ValueError("class_counts are required for weighting='minority'")
        self.alpha = float(alpha)
        self.delta_min = float(delta_min)
        self.delta_max = float(delta_max)
        self.weighting = weighting
        self.eps = float(eps)
        if class_counts is not None:
            if weighting == "minority":
                weights = compute_class_weights(class_counts, alpha=self.alpha)
            else:
                weights = torch.ones(len(class_counts), dtype=torch.float32)
            self.register_buffer("class_weights", weights)
        else:
            self.register_buffer("class_weights", torch.empty(0, dtype=torch.float32))

    def forward(
        self,
        channel_refined: torch.Tensor,
        spatial_attention: torch.Tensor,
        targets: torch.Tensor,
    ) -> MCSDRLossOutput:
        disagreement = compute_attention_disagreement(
            channel_refined,
            spatial_attention,
            eps=self.eps,
        )
        penalty = bounded_penalty(disagreement, self.delta_min, self.delta_max)
        if self.weighting == "minority":
            weights = self.class_weights.to(device=targets.device, dtype=penalty.dtype)
            sample_weights = weights[targets.long()]
        else:
            sample_weights = torch.ones_like(penalty)
        loss = torch.mean(sample_weights * penalty)
        return MCSDRLossOutput(
            loss=loss,
            disagreement=disagreement.detach(),
            penalty=penalty.detach(),
            sample_weights=sample_weights.detach(),
        )


def compute_total_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ce_weight: torch.Tensor | None = None,
    mcsdr_loss_fn: MCSDRLoss | None = None,
    mcsdr_output: MCSDRLossOutput | None = None,
    lambda_: float = 0.0,
) -> LossBreakdown:
    ce = F.cross_entropy(logits.float(), targets.long(), weight=ce_weight)
    if mcsdr_loss_fn is None:
        return LossBreakdown(total=ce, ce=ce)
    if mcsdr_output is None:
        raise ValueError("mcsdr_output is required when mcsdr_loss_fn is provided")
    mcsdr_term = float(lambda_) * mcsdr_output.loss
    return LossBreakdown(
        total=ce + mcsdr_term,
        ce=ce.detach(),
        mcsdr=mcsdr_output.loss.detach(),
        disagreement=mcsdr_output.disagreement,
        penalty=mcsdr_output.penalty,
    )
