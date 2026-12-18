"""MobileNetV2 classifier with optional CBAM."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from cocoa_mcsdr.models.cbam import CBAM


def build_model_from_config(
    config: dict,
    init_seed: int | None = None,
    pretrained: bool | None = None,
) -> "MobileNetV2Classifier":
    """Build a MobileNetV2Classifier from a resolved config mapping."""
    model_cfg = config["model"]
    use_pretrained = bool(model_cfg["pretrained"]) if pretrained is None else bool(pretrained)
    return MobileNetV2Classifier(
        variant=str(model_cfg["variant"]),
        pretrained=use_pretrained,
        num_classes=len(config["project"]["class_names"]),
        dropout=float(model_cfg["dropout"]),
        cbam_reduction=int(model_cfg["cbam_reduction"]),
        cbam_kernel_size=int(model_cfg["cbam_kernel_size"]),
        init_seed=init_seed,
    )


@dataclass
class ModelOutput:
    logits: torch.Tensor
    channel_refined: torch.Tensor | None = None
    spatial_attention: torch.Tensor | None = None


def _reinitialize_module(module: nn.Module, seed: int) -> None:
    """Reset Linear/Conv2d parameters using an isolated RNG seed."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        for child in module.modules():
            if isinstance(child, (nn.Linear, nn.Conv2d)):
                child.reset_parameters()


def extract_logits(output: torch.Tensor | ModelOutput) -> torch.Tensor:
    return output.logits if isinstance(output, ModelOutput) else output


class MobileNetV2Classifier(nn.Module):
    def __init__(
        self,
        variant: str = "baseline",
        pretrained: bool = True,
        num_classes: int = 3,
        dropout: float = 0.2,
        cbam_reduction: int = 16,
        cbam_kernel_size: int = 7,
        init_seed: int | None = None,
    ) -> None:
        super().__init__()
        if variant not in {"baseline", "cbam"}:
            raise ValueError("variant must be 'baseline' or 'cbam'")
        self.variant = variant
        weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None

        if init_seed is not None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(init_seed))
                backbone = mobilenet_v2(weights=weights)
        else:
            backbone = mobilenet_v2(weights=weights)

        self.features = backbone.features
        channels = int(backbone.last_channel)
        self.cbam = (
            CBAM(channels, reduction=int(cbam_reduction), kernel_size=int(cbam_kernel_size))
            if variant == "cbam"
            else None
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p=float(dropout))
        self.classifier = nn.Linear(channels, int(num_classes))

        if init_seed is not None:
            # Classifier init is identical across variants; CBAM uses a separate stream.
            _reinitialize_module(self.classifier, int(init_seed) + 1)
            if self.cbam is not None:
                _reinitialize_module(self.cbam, int(init_seed) + 2)

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | ModelOutput:
        features = self.features(x)
        if self.cbam is not None:
            if return_attention:
                features, channel_refined, spatial_attention = self.cbam(
                    features, return_attention=True
                )
            else:
                features = self.cbam(features)
                channel_refined = None
                spatial_attention = None
        else:
            if return_attention:
                raise ValueError("return_attention=True requires variant='cbam'")
            channel_refined = None
            spatial_attention = None

        pooled = self.pool(features).flatten(1)
        logits = self.classifier(self.dropout(pooled))
        if return_attention:
            return ModelOutput(
                logits=logits,
                channel_refined=channel_refined,
                spatial_attention=spatial_attention,
            )
        return logits


def count_parameters(model: nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters()))
