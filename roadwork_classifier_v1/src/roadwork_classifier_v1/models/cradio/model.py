"""C-RADIOv4 classifier wrapper."""

from __future__ import annotations

import torch
from torch import nn
from transformers import PretrainedConfig
from transformers.modeling_outputs import SequenceClassifierOutput

from roadwork_classifier_v1.config.schema import ModelConfig
from roadwork_classifier_v1.models.cradio.backbone import (
    CradioBackendInfo,
    build_cradio_processor,
    encoder_layers,
    load_cradio_backbone,
    nearest_supported_resolution,
)
from roadwork_classifier_v1.models.cradio.features import extract_feature
from roadwork_classifier_v1.models.cradio.heads import DualAdaptorHead, SummaryHead


class CRADIOv4Classifier(nn.Module):
    """C-RADIOv4-H backbone plus binary classification head."""

    def __init__(
        self,
        config: ModelConfig,
        backbone: nn.Module | None = None,
        backend_info: CradioBackendInfo | None = None,
        num_labels: int = 2,
        head_dropout: float = 0.15,
        feature_probe: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.roadwork_config = config
        self.config = PretrainedConfig(
            model_type="roadwork_cradiov4",
            num_labels=num_labels,
            finetuning_task="binary_classification",
        )
        self.config.use_cache = False
        self.feature_mode = config.feature_mode
        self.training_loss_fn: nn.Module | None = None

        if backbone is None:
            backbone, backend_info = load_cradio_backbone(config)
        self.backbone = backbone
        self.backend_info = backend_info or CradioBackendInfo(backend="injected", adaptor_names=[])

        for param in self.backbone.parameters():
            param.requires_grad = False

        if feature_probe is None:
            feature_probe = self._probe_feature_dim(config.input_resolution)
        feature_dim = int(feature_probe.shape[-1])
        self.summary_dim = feature_dim

        if self.feature_mode == "dual":
            if feature_dim % 2 != 0:
                raise ValueError(f"Dual C-RADIO feature dim must be even, got {feature_dim}")
            siglip_dim = feature_dim // 2
            dinov3_dim = feature_dim - siglip_dim
            self.head = DualAdaptorHead(siglip_dim, dinov3_dim, num_labels=num_labels, dropout=head_dropout)
        else:
            self.head = SummaryHead(feature_dim, num_labels=num_labels, dropout=head_dropout)

        for param in self.head.parameters():
            param.requires_grad = True

    def _probe_feature_dim(self, image_size: int) -> torch.Tensor:
        was_training = self.backbone.training
        self.backbone.eval()
        with torch.no_grad():
            dummy = torch.zeros(1, 3, image_size, image_size, dtype=torch.float32)
            features = self.extract_features(dummy).float()
        self.backbone.train(was_training)
        return features

    def extract_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        output = self.backbone(pixel_values)
        return extract_feature(output, self.feature_mode)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None) -> None:
        if hasattr(self.backbone, "gradient_checkpointing_enable"):
            self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)
            return
        if hasattr(self.backbone, "set_grad_checkpointing"):
            self.backbone.set_grad_checkpointing(True)

    def gradient_checkpointing_disable(self) -> None:
        if hasattr(self.backbone, "gradient_checkpointing_disable"):
            self.backbone.gradient_checkpointing_disable()
            return
        if hasattr(self.backbone, "set_grad_checkpointing"):
            self.backbone.set_grad_checkpointing(False)

    def forward(
        self,
        pixel_values: torch.Tensor,
        labels: torch.Tensor | None = None,
        **_: object,
    ) -> SequenceClassifierOutput:
        pooled = self.extract_features(pixel_values).float()
        logits = self.head(pooled)

        loss = None
        if labels is not None and self.training_loss_fn is not None:
            loss = self.training_loss_fn(logits, labels)

        return SequenceClassifierOutput(loss=loss, logits=logits)


def build_cradiov4(config: ModelConfig) -> tuple[object, CRADIOv4Classifier]:
    from roadwork_classifier_v1.train.losses import build_loss

    model = CRADIOv4Classifier(config)
    model.training_loss_fn = build_loss("focal")
    height, width = nearest_supported_resolution(model.backbone, config.input_resolution, config.input_resolution)
    processor = build_cradio_processor(config, height=height, width=width)
    return processor, model


def freeze_backbone(model: CRADIOv4Classifier) -> None:
    for param in model.backbone.parameters():
        param.requires_grad = False


def unfreeze_backbone(model: CRADIOv4Classifier) -> None:
    for param in model.backbone.parameters():
        param.requires_grad = True


def unfreeze_last_n_blocks(model: CRADIOv4Classifier, n: int) -> None:
    if n == 0:
        return

    freeze_backbone(model)
    if n < 0:
        unfreeze_backbone(model)
        return

    layers = encoder_layers(model.backbone)
    for layer in layers[-n:]:
        for param in layer.parameters():
            param.requires_grad = True
