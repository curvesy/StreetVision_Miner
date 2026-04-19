from __future__ import annotations

import torch
from torch import nn

from roadwork_classifier_v1.config.schema import ModelConfig
from roadwork_classifier_v1.models.cradio.backbone import CradioBackendInfo
from roadwork_classifier_v1.models.cradio.model import CRADIOv4Classifier, build_cradiov4, unfreeze_last_n_blocks


class FakeCradioBackbone(nn.Module):
    def __init__(self, feature_dim: int = 8) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.model = nn.Module()
        self.model.blocks = nn.ModuleList([nn.Linear(2, 2), nn.Linear(2, 2), nn.Linear(2, 2)])
        self.stem = nn.Linear(2, 2)

    def forward(self, pixel_values: torch.Tensor):
        batch = pixel_values.shape[0]
        siglip = torch.ones(batch, self.feature_dim // 2)
        dino = torch.zeros(batch, self.feature_dim // 2)
        return {"siglip2-g": siglip, "dino_v3_7b": dino}


def test_cradio_classifier_dual_forward_with_injected_backbone() -> None:
    config = ModelConfig(feature_mode="dual")
    model = CRADIOv4Classifier(
        config,
        backbone=FakeCradioBackbone(feature_dim=8),
        backend_info=CradioBackendInfo(backend="fake", adaptor_names=["siglip2-g", "dino_v3_7b"]),
        feature_probe=torch.zeros(1, 8),
    )

    out = model(pixel_values=torch.zeros(2, 3, 16, 16))

    assert out.logits.shape == (2, 2)
    assert all(not param.requires_grad for param in model.backbone.parameters())
    assert any(param.requires_grad for param in model.head.parameters())
    assert model.config.use_cache is False
    assert model.roadwork_config.feature_mode == "dual"


def test_unfreeze_last_n_blocks_only_unfreezes_requested_tail() -> None:
    config = ModelConfig(feature_mode="dual")
    model = CRADIOv4Classifier(
        config,
        backbone=FakeCradioBackbone(feature_dim=8),
        feature_probe=torch.zeros(1, 8),
    )

    unfreeze_last_n_blocks(model, 1)

    blocks = list(model.backbone.model.blocks)
    assert not any(param.requires_grad for param in blocks[0].parameters())
    assert any(param.requires_grad for param in blocks[-1].parameters())


def test_build_cradiov4_attaches_default_training_loss(monkeypatch) -> None:
    from roadwork_classifier_v1.models.cradio import model as mod

    backbone = FakeCradioBackbone(feature_dim=8)
    monkeypatch.setattr(
        mod,
        "load_cradio_backbone",
        lambda config: (backbone, CradioBackendInfo(backend="fake", adaptor_names=["siglip2-g", "dino_v3_7b"])),
    )
    monkeypatch.setattr(mod, "nearest_supported_resolution", lambda backbone, h, w: (h, w))
    monkeypatch.setattr(mod, "build_cradio_processor", lambda config, height, width: {"height": height, "width": width})

    _processor, model = build_cradiov4(ModelConfig(feature_mode="dual", input_resolution=16))
    outputs = model(pixel_values=torch.zeros(2, 3, 16, 16), labels=torch.tensor([0, 1]))

    assert model.training_loss_fn is not None
    assert outputs.loss is not None
