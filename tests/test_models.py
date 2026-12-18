from __future__ import annotations

from pathlib import Path

import pytest
import torch

from cocoa_mcsdr.config import load_experiment_config
from cocoa_mcsdr.models.mobilenetv2 import (
    MobileNetV2Classifier,
    ModelOutput,
    build_model_from_config,
    count_parameters,
    extract_logits,
)


def _batch(batch: int = 2, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(batch, 3, 64, 64, generator=generator)


def test_mobilenetv2_baseline_and_cbam_forward_shapes() -> None:
    baseline = MobileNetV2Classifier(variant="baseline", pretrained=False, num_classes=3, dropout=0.2)
    baseline.eval()
    logits = baseline(_batch())
    assert isinstance(logits, torch.Tensor)
    assert logits.shape == (2, 3)
    assert torch.isfinite(logits).all()

    cbam = MobileNetV2Classifier(variant="cbam", pretrained=False, num_classes=3, dropout=0.2)
    cbam.eval()
    cbam_logits = cbam(_batch())
    assert isinstance(cbam_logits, torch.Tensor)
    assert cbam_logits.shape == (2, 3)

    output = cbam(_batch(), return_attention=True)
    assert isinstance(output, ModelOutput)
    assert output.logits.shape == (2, 3)
    # MobileNetV2 reduces 64x64 to 2x2 at the final 1280-channel feature map.
    assert output.channel_refined.shape == (2, 1280, 2, 2)
    assert output.spatial_attention.shape == (2, 1, 2, 2)
    assert torch.all(output.spatial_attention > 0) and torch.all(output.spatial_attention < 1)
    assert torch.equal(output.logits, cbam_logits)
    assert torch.equal(extract_logits(output), output.logits)

    with pytest.raises(ValueError, match="return_attention"):
        baseline(_batch(), return_attention=True)
    with pytest.raises(ValueError, match="variant"):
        MobileNetV2Classifier(variant="resnet", pretrained=False)


def test_parameter_counts_and_attention_module_presence() -> None:
    baseline = MobileNetV2Classifier(variant="baseline", pretrained=False, init_seed=42)
    cbam_a = MobileNetV2Classifier(variant="cbam", pretrained=False, init_seed=42)
    cbam_b = MobileNetV2Classifier(variant="cbam", pretrained=False, init_seed=123)
    assert baseline.cbam is None
    assert cbam_a.cbam is not None
    assert count_parameters(cbam_a) == count_parameters(cbam_b)
    assert count_parameters(cbam_a) == sum(p.numel() for p in cbam_a.parameters())
    extra = count_parameters(cbam_a) - count_parameters(baseline)
    assert extra == sum(p.numel() for p in cbam_a.cbam.parameters())
    assert extra > 0
    assert count_parameters(cbam_a) > 2_000_000


def test_init_seed_reproducibility_and_classifier_shared_across_variants() -> None:
    baseline_a = MobileNetV2Classifier(variant="baseline", pretrained=False, init_seed=42)
    baseline_b = MobileNetV2Classifier(variant="baseline", pretrained=False, init_seed=42)
    cbam_a = MobileNetV2Classifier(variant="cbam", pretrained=False, init_seed=42)
    cbam_b = MobileNetV2Classifier(variant="cbam", pretrained=False, init_seed=42)
    cbam_c = MobileNetV2Classifier(variant="cbam", pretrained=False, init_seed=43)
    for key, value in baseline_a.state_dict().items():
        assert torch.equal(value, baseline_b.state_dict()[key]), key
    for key, value in cbam_a.state_dict().items():
        assert torch.equal(value, cbam_b.state_dict()[key]), key
    # E1 and E2/E3 classifiers must start from identical weights for the same seed.
    for key, value in baseline_a.classifier.state_dict().items():
        assert torch.equal(value, cbam_a.classifier.state_dict()[key]), key
    # Backbone initial weights also match between baseline and cbam for the same seed.
    baseline_backbone = baseline_a.features.state_dict()
    cbam_backbone = cbam_a.features.state_dict()
    for key, value in baseline_backbone.items():
        assert torch.equal(value, cbam_backbone[key]), key
    assert not torch.equal(cbam_a.classifier.weight, cbam_c.classifier.weight)


def test_build_model_from_config_uses_pretrained_override(repo_root: Path) -> None:
    config = load_experiment_config(
        repo_root / "configs/experiments/e3_mobilenetv2_cbam_mcsdr.yaml",
        repo_root=repo_root,
    )
    config["project"]["class_names"] = ["healthy", "black_pod_rot", "monilia"]
    model = build_model_from_config(config, init_seed=7, pretrained=False)
    assert isinstance(model, MobileNetV2Classifier)
    assert model.variant == "cbam"
    assert model.cbam is not None
    assert model.classifier.out_features == 3
    assert model.classifier.in_features == 1280
    assert model.dropout.p == pytest.approx(0.2)
    assert model.cbam.channel_attention.mlp[0].out_features == 1280 // 16
    assert model.cbam.spatial_attention.conv.kernel_size == (7, 7)

    e1_config = load_experiment_config(
        repo_root / "configs/experiments/e1_mobilenetv2.yaml",
        repo_root=repo_root,
    )
    e1 = build_model_from_config(e1_config, init_seed=7, pretrained=False)
    assert e1.variant == "baseline" and e1.cbam is None


def test_gradients_flow_to_backbone_classifier_and_cbam() -> None:
    torch.manual_seed(0)
    model = MobileNetV2Classifier(variant="cbam", pretrained=False, dropout=0.0, init_seed=5)
    model.train()
    output = model(_batch(seed=1), return_attention=True)
    loss = output.logits.square().mean() + 0.1 * output.channel_refined.abs().mean()
    loss.backward()
    assert model.classifier.weight.grad is not None
    assert float(model.classifier.weight.grad.abs().sum()) > 0.0
    assert model.cbam.channel_attention.mlp[0].weight.grad is not None
    assert model.cbam.spatial_attention.conv.weight.grad is not None
    first_param = next(iter(model.features.parameters()))
    assert first_param.grad is not None and float(first_param.grad.abs().sum()) > 0.0


def test_eval_mode_is_deterministic() -> None:
    model = MobileNetV2Classifier(variant="cbam", pretrained=False, dropout=0.5, init_seed=3)
    model.eval()
    x = _batch(seed=4)
    with torch.inference_mode():
        first = model(x)
        second = model(x)
    assert torch.allclose(first, second)
