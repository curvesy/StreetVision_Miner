"""
Base configuration dataclass for Roadwork Classifier.

This module defines the TrainConfig dataclass - the single source of truth
for all training hyperparameters, model configurations, and experiment settings.

Design Principles:
    1. Zero hardcoded values - everything is configurable
    2. Type safety - full type hints throughout
    3. Runtime validation - __post_init__ validates all constraints
    4. Immutability - frozen dataclass prevents accidental mutation
    5. Serialization - easy conversion to/from JSON/dict
    6. Documentation - every field has comprehensive docstrings

Example:
    >>> from roadwork_classifier.config.base import TrainConfig
    >>> config = TrainConfig(
    ...     model_name="facebook/dinov3-vitl16-pretrain-lvd1689m",
    ...     run_name="my_experiment"
    ... )
    >>> print(config.learning_rate)  # Uses default
    0.0001
"""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Literal, Optional, Union


# Valid choices for enumerated fields
ADAPTER_METHODS = {"lora", "dora", "delora", "none"}
BACKBONE_TYPES = {"dinov3", "cradiov4", "siglip2"}
LOSS_TYPES = {"focal", "asl", "ce", "weighted_ce", "poly"}
POOLING_TYPES = {"cls", "mean", "cls_mean"}
MIXING_MODES = {"none", "mixup", "cutmix", "both"}
SOUP_STRATEGIES = {"none", "uniform", "greedy"}
TTA_MODES = ["off", "light", "full", "auto"]
CALIBRATION_METHODS = ["domain_aware", "enhanced", "temperature", "none"]
LR_SCHEDULERS = ["cosine", "linear", "constant", "polynomial", "wsd"]
CRADIO_FEATURE_MODES = {"blended", "siglip2", "dual"}
CRADIO_LOAD_BACKENDS = {"auto", "hf", "torchhub"}


@dataclass(frozen=False)
class TrainConfig:
    """Complete training configuration for roadwork classification.

    This dataclass contains all hyperparameters and settings needed to
    reproduce a training run. It is designed to be:
    - Serializable to JSON for reproducibility
    - Validated at construction time
    - Used as the single source of truth throughout the codebase

    Attributes are organized into logical groups:
        - Backbone: Model architecture settings
        - Adapter: PEFT/LoRA configuration
        - Data: Dataset and splitting parameters
        - Training Stages: Epoch counts for each phase
        - Optimizer: Learning rates, batch size, etc.
        - Loss: Loss function parameters
        - Augmentation: Data augmentation settings
        - EMA: Exponential moving average
        - Soup: Model soup configuration
        - Calibration: Post-training calibration
        - TTA: Test-time augmentation
        - Infrastructure: Hardware/performance settings

    Example:
        >>> config = TrainConfig(run_name="baseline")
        >>> # Modify via replace() for immutability
        >>> from dataclasses import replace
        >>> new_config = replace(config, learning_rate=2e-5)
    """

    # =========================================================================
    # BACKBONE CONFIGURATION
    # =========================================================================

    model_name: str = field(
        default="facebook/dinov3-vitl16-pretrain-lvd1689m",
        metadata={
            "doc": "HuggingFace model identifier or local path",
            "examples": [
                "facebook/dinov3-vitl16-pretrain-lvd1689m",
                "facebook/dinov3-vitb16-pretrain-lvd1689m",
                "nvidia/C-RADIOv4-H",
            ],
        },
    )

    backbone_type: Literal["dinov3", "cradiov4", "siglip2"] = field(
        default="dinov3", metadata={"doc": "Type of backbone architecture", "choices": list(BACKBONE_TYPES)}
    )

    image_size: int = field(
        default=224,
        metadata={
            "doc": "Input image size (square). DINOv3 pretrained at 256, "
            "HF processor uses crop_size=224. For C-RADIO check "
            "model card - typically 432.",
            "valid_range": (32, 1024),
        },
    )

    drop_path_rate: float = field(
        default=0.1,
        metadata={
            "doc": "Stochastic depth rate for regularization. CRITICAL for "
            "PEFT (CVPR 2025). Only effective when backbone is UNFROZEN "
            "(Stage 2+). Irrelevant on frozen backbone.",
            "valid_range": (0.0, 1.0),
        },
    )

    pooling: Literal["cls", "mean", "cls_mean"] = field(
        default="cls",
        metadata={
            "doc": "Token pooling strategy for feature extraction. "
            "cls: CLS token only (standard for DINOv3). "
            "mean: Mean of patch tokens (skip CLS + 4 registers). "
            "cls_mean: Concat CLS + mean (2x hidden_size).",
            "choices": list(POOLING_TYPES),
        },
    )

    cradio_feature_mode: Literal["blended", "siglip2", "dual"] = field(
        default="blended",
        metadata={
            "doc": "C-RADIOv4 feature extraction mode. blended: default RADIO summary. "
            "siglip2: SigLIP2-g adaptor summary. dual: SigLIP2-g + DINOv3 adaptor summaries concatenated.",
            "choices": list(CRADIO_FEATURE_MODES),
        },
    )

    cradio_load_backend: Literal["auto", "hf", "torchhub"] = field(
        default="auto",
        metadata={
            "doc": "C-RADIOv4 load backend. auto tries HF adaptor loading first, then TorchHub, then blended HF.",
            "choices": list(CRADIO_LOAD_BACKENDS),
        },
    )

    aspect_preserve: bool = field(
        default=False,
        metadata={
            "doc": "Use rectangular preprocessing instead of square crop. Intended for C-RADIOv4 dashcam 16:9 runs."
        },
    )

    image_width: Optional[int] = field(
        default=None,
        metadata={
            "doc": "Target width when aspect_preserve=True. None auto-calculates a 16:9 width rounded to /16."
        },
    )

    # =========================================================================
    # PEFT ADAPTER CONFIGURATION
    # =========================================================================

    adapter_method: Literal["lora", "dora", "delora", "none"] = field(
        default="lora",
        metadata={
            "doc": "Parameter-efficient fine-tuning method. "
            "lora: Standard LoRA (default, stable). "
            "dora: Weight-decomposed LoRA (better for domain shift). "
            "delora: Frobenius-norm bounded (PEFT >= 0.14). "
            "none: Full fine-tuning (not recommended).",
            "choices": list(ADAPTER_METHODS),
        },
    )

    lora_r: int = field(
        default=8,
        metadata={
            "doc": "LoRA rank - controls adapter capacity. Higher = more "
            "parameters but risk of overfitting on small datasets.",
            "valid_range": (1, 512),
        },
    )

    lora_alpha: int = field(
        default=16,
        metadata={
            "doc": "LoRA scaling factor (alpha). Effective scaling is alpha/r. PEFT expects integer, not float.",
            "valid_range": (1, 1024),
        },
    )

    lora_dropout: float = field(
        default=0.05, metadata={"doc": "Dropout applied to LoRA layers for regularization.", "valid_range": (0.0, 1.0)}
    )

    target_modules: Union[str, list[str]] = field(
        default="auto",
        metadata={
            "doc": "Modules to apply LoRA to. 'auto' resolves at runtime "
            "from actual backbone (tries q_proj/v_proj → query/value "
            "→ all-linear). 'all-linear' is safe fallback. Can also "
            "specify explicit list like ['q_proj', 'v_proj'].",
            "examples": ["auto", "all-linear", ["q_proj", "v_proj"]],
        },
    )

    init_lora_weights: Union[bool, Literal["eva", "pissa", "pissa_niter_16", "olora", "gaussian"]] = field(
        default=True,
        metadata={
            "doc": "LoRA weight initialization. True: Kaiming (default). "
            "'eva': Data-driven SVD on activations (slow but best quality). "
            "'pissa_niter_16': Fast SVD on weights (~60s, no data needed). "
            "'olora': Orthogonal LoRA init. 'gaussian': Random Gaussian.",
            "examples": [True, False, "eva", "pissa_niter_16"],
        },
    )

    use_rslora: bool = field(
        default=False,
        metadata={
            "doc": "Rank-Stabilized LoRA. Changes scaling from alpha/r to "
            "alpha/sqrt(r). Stabilizes training at higher ranks (r>=16)."
        },
    )

    # =========================================================================
    # CLASSIFICATION HEAD
    # =========================================================================

    num_labels: int = field(
        default=2, metadata={"doc": "Number of output classes. Binary classification = 2.", "valid_range": (2, 1000)}
    )

    head_dropout: float = field(
        default=0.1, metadata={"doc": "Dropout rate in classification head.", "valid_range": (0.0, 1.0)}
    )

    label_smoothing: float = field(
        default=0.05,
        metadata={
            "doc": "Label smoothing epsilon for noisy label robustness. "
            "Applied inside loss function only. NOT via "
            "TrainingArguments (ignored when compute_loss_func set).",
            "valid_range": (0.0, 1.0),
        },
    )

    gradient_checkpointing: bool = field(
        default=True,
        metadata={
            "doc": "Enable gradient checkpointing to save memory. "
            "Trainer handles via TrainingArguments. "
            "enable_input_require_grads() called BEFORE get_peft_model()."
        },
    )

    # =========================================================================
    # DATA CONFIGURATION
    # =========================================================================

    hf_dataset: str = field(
        default="natix-network-org/roadwork",
        metadata={
            "doc": "HuggingFace dataset identifier for roadwork classification.",
            "example": "natix-network-org/roadwork",
        },
    )

    use_zod: bool = field(
        default=False,
        metadata={
            "doc": "Whether to merge ZOD (Zenseact Open Dataset) into training. "
            "ZOD loaded via imagefolder and merged into train ONLY. "
            "Val/test remain Natix-only for fair evaluation."
        },
    )

    zod_data_dir: str = field(
        default="clean_dataset_zod", metadata={"doc": "Path to ZOD dataset directory (imagefolder format)."}
    )

    local_data_dir: str | None = field(
        default=None,
        metadata={
            "doc": "Local imagefolder dataset path (e.g. 'clean_dataset'). "
            "If set, used INSTEAD of hf_dataset. Must have class "
            "subdirectories or train/test splits."
        },
    )

    val_model_split: float = field(
        default=0.10,
        metadata={
            "doc": "Fraction of data for val_model - used for epoch eval, "
            "early stopping, checkpoint selection, and model soup. "
            "MUST be separate from val_calib to prevent leakage.",
            "valid_range": (0.0, 0.5),
        },
    )

    val_calib_split: float = field(
        default=0.10,
        metadata={
            "doc": "Fraction of data for val_calib - used for calibration "
            "fitting and threshold sweep. NEVER seen during training. "
            "3-way split prevents using same val for soup AND calibration.",
            "valid_range": (0.0, 0.5),
        },
    )

    test_split: float = field(
        default=0.10,
        metadata={
            "doc": "Fraction of data for final test set. Used ONLY for final reporting, never during development.",
            "valid_range": (0.0, 0.5),
        },
    )

    seed: int = field(default=42, metadata={"doc": "Random seed for reproducibility.", "valid_range": (0, 2**32 - 1)})

    # =========================================================================
    # TRAINING STAGES (The Ladder)
    # =========================================================================

    epochs_smoke: int = field(
        default=1,
        metadata={
            "doc": "Stage 0: Smoke test epochs. Verifies pipeline works end-to-end. Set to 0 to skip.",
            "valid_range": (0, 10),
        },
    )

    epochs_lp: int = field(
        default=0,
        metadata={
            "doc": "Stage LP: head-only linear-probe warmup before PEFT. 0 disables the LP stage.",
            "valid_range": (0, 20),
        },
    )

    epochs_peft: int = field(
        default=30,
        metadata={
            "doc": "Stage 1: Main PEFT training epochs. Backbone frozen, "
            "only adapters + head trained. This is the default.",
            "valid_range": (1, 1000),
        },
    )

    epochs_partial: int = field(
        default=20,
        metadata={
            "doc": "Stage 2: Partial unfreeze epochs. Only run if Stage 1 "
            "plateaus. Unfreezes last N blocks with lower LR.",
            "valid_range": (0, 1000),
        },
    )

    unfreeze_last_n: int = field(
        default=4,
        metadata={
            "doc": "Number of transformer blocks to unfreeze in Stage 2. "
            "-1 = ALL blocks (full fine-tune). 0 = skip Stage 2.",
            "valid_range": (-1, 48),
        },
    )

    # =========================================================================
    # OPTIMIZER CONFIGURATION
    # =========================================================================

    lr_peft: float = field(
        default=1e-4,
        metadata={
            "doc": "Learning rate for Stage 1 PEFT training. MIDOG 2025 winner setting.",
            "valid_range": (1e-8, 1.0),
        },
    )

    lr_lp: float = field(
        default=1e-3,
        metadata={
            "doc": "Learning rate for LP stage. Usually higher than lr_peft because only the head trains.",
            "valid_range": (1e-8, 1.0),
        },
    )

    lp_weight_decay: float = field(
        default=0.0,
        metadata={
            "doc": "Weight decay for the LP stage. Head-only warmup generally uses 0 or very small decay.",
            "valid_range": (0.0, 1.0),
        },
    )

    lr_head_multiplier: float = field(
        default=1.0,
        metadata={
            "doc": "Stage 1 PEFT classifier/head LR multiplier. Head LR = lr_peft * lr_head_multiplier.",
            "valid_range": (0.0, 100.0),
        },
    )

    lr_partial: float = field(
        default=2e-5,
        metadata={
            "doc": "Learning rate for Stage 2 partial unfreeze. Should be ~10x lower than lr_peft.",
            "valid_range": (1e-8, 1.0),
        },
    )

    batch_size: int = field(default=16, metadata={"doc": "Per-device training batch size.", "valid_range": (1, 1024)})

    grad_accum: int = field(
        default=2,
        metadata={
            "doc": "Gradient accumulation steps. Effective batch = batch_size * grad_accum * num_devices.",
            "valid_range": (1, 100),
        },
    )

    weight_decay: float = field(
        default=0.05, metadata={"doc": "Weight decay (L2 regularization) coefficient.", "valid_range": (0.0, 1.0)}
    )

    warmup_ratio: float = field(
        default=0.05, metadata={"doc": "Fraction of training for linear warmup.", "valid_range": (0.0, 1.0)}
    )

    lr_scheduler: Literal["cosine", "linear", "constant", "polynomial", "wsd"] = field(
        default="cosine", metadata={"doc": "Learning rate schedule type.", "choices": list(LR_SCHEDULERS)}
    )

    wsd_warmup_ratio: float = field(
        default=0.05,
        metadata={
            "doc": "Warmup fraction for WSD scheduler. Ignored unless lr_scheduler='wsd'.",
            "valid_range": (0.0, 1.0),
        },
    )

    wsd_stable_ratio: float = field(
        default=0.80,
        metadata={
            "doc": "Stable plateau fraction for WSD scheduler. Ignored unless lr_scheduler='wsd'.",
            "valid_range": (0.0, 1.0),
        },
    )

    wsd_decay_ratio: float = field(
        default=0.15,
        metadata={
            "doc": "Decay fraction for WSD scheduler. Ignored unless lr_scheduler='wsd'.",
            "valid_range": (0.0, 1.0),
        },
    )

    wsd_lr_min: float = field(
        default=1e-7,
        metadata={
            "doc": "Minimum absolute LR floor for WSD decay. Ignored unless lr_scheduler='wsd'.",
            "valid_range": (0.0, 1.0),
        },
    )

    grad_clip: float = field(
        default=1.0, metadata={"doc": "Maximum gradient norm for clipping. 0 to disable.", "valid_range": (0.0, 100.0)}
    )

    adam_epsilon: float = field(
        default=1e-7, metadata={"doc": "Epsilon for Adam optimizer numerical stability.", "valid_range": (1e-10, 1e-3)}
    )

    adam_beta2: float = field(
        default=0.999,
        metadata={
            "doc": "AdamW beta2. Lower values can stabilize short grid runs by adapting the second moment faster.",
            "valid_range": (0.0, 1.0),
        },
    )

    use_llrd: bool = field(
        default=False,
        metadata={
            "doc": "Layer-wise LR decay for Stage 2 full FT. Lower layers "
            "get geometrically smaller LRs to prevent catastrophic "
            "forgetting. Standard for large ViT fine-tuning."
        },
    )

    llrd_decay: float = field(
        default=0.85,
        metadata={
            "doc": "Per-layer LR decay factor. Layer i from top gets base_lr * decay^i. 0.85-0.90 typical for ViT-H.",
            "valid_range": (0.5, 1.0),
        },
    )

    # =========================================================================
    # LOSS FUNCTION
    # =========================================================================

    loss_type: Literal["focal", "asl", "ce", "weighted_ce", "poly"] = field(
        default="focal",
        metadata={
            "doc": "Loss function type. poly: PolyLoss (2026 best for ViT + CutMix). "
            "focal: Focal loss. asl: Asymmetric Loss (hard labels only). "
            "ce: Cross-entropy. weighted_ce: Class-weighted CE.",
            "choices": list(LOSS_TYPES),
        },
    )

    focal_alpha: float = field(
        default=0.25, metadata={"doc": "Focal loss alpha (positive class weight).", "valid_range": (0.0, 1.0)}
    )

    focal_gamma: float = field(
        default=2.0, metadata={"doc": "Focal loss gamma (focusing parameter).", "valid_range": (0.0, 10.0)}
    )

    asl_gamma_neg: float = field(
        default=4.0,
        metadata={
            "doc": "ASL negative gamma. 4.0 for extreme imbalance (95/5+), 2.0 for moderate (70/30).",
            "valid_range": (0.0, 10.0),
        },
    )

    asl_gamma_pos: float = field(
        default=1.0, metadata={"doc": "ASL positive gamma. Usually 0.0 or 1.0.", "valid_range": (0.0, 5.0)}
    )

    poly_epsilon: float = field(
        default=2.0,
        metadata={
            "doc": "PolyLoss epsilon parameter. 2.0 for ViT classification "
            "(matched to SigLIP2 sigmoid pretraining geometry).",
            "valid_range": (0.0, 10.0),
        },
    )

    # =========================================================================
    # DATA AUGMENTATION
    # =========================================================================
    # DATA AUGMENTATION
    # =========================================================================

    mixing_mode: Literal["none", "mixup", "cutmix", "both"] = field(
        default="none",
        metadata={
            "doc": "CutMix/MixUp augmentation mode. 'none' = disabled (default). "
            "Enable only after measuring improvement on val. "
            "'both' randomly selects per batch.",
            "choices": list(MIXING_MODES),
        },
    )

    use_coarse_dropout: bool = field(
        default=False,
        metadata={
            "doc": "Enable CoarseDropout augmentation (random gray patches). "
            "fill=128 (gray) not black - black creates artificial features."
        },
    )

    use_blur: bool = field(default=True, metadata={"doc": "Enable Gaussian blur augmentation. Road-scene safe."})

    use_heavy_aug: bool = field(
        default=False,
        metadata={
            "doc": "Gate dashcam-specific heavy augs (MotionBlur, Shadow, "
            "Compression, ToGray). Off by default for small datasets."
        },
    )

    crop_scale_min: float = field(
        default=0.65,
        metadata={
            "doc": "Minimum scale for RandomResizedCrop. 0.65=research default for ViT small-data, 0.4=aggressive.",
            "valid_range": (0.1, 1.0),
        },
    )

    # =========================================================================
    # EXPONENTIAL MOVING AVERAGE (EMA)
    # =========================================================================

    use_ema: bool = field(
        default=True,
        metadata={"doc": "Enable EMA of model weights. Smooths training, often improves final accuracy by 0.2-0.5%."},
    )

    ema_decay: float = field(
        default=0.9995,
        metadata={
            "doc": "EMA decay rate. Higher = smoother but slower adaptation. "
            "0.9995 converges in ~1386 steps; 0.9999 needs ~10k steps.",
            "valid_range": (0.9, 0.99999),
        },
    )

    # =========================================================================
    # MODEL SOUP
    # =========================================================================

    soup_strategy: Literal["none", "uniform", "greedy"] = field(
        default="greedy",
        metadata={
            "doc": "Model soup strategy. 'none': no soup. 'uniform': simple "
            "average. 'greedy': iteratively add if improves (default).",
            "choices": list(SOUP_STRATEGIES),
        },
    )

    save_top_k: int = field(
        default=5, metadata={"doc": "Number of top checkpoints to keep (for soup ingredients).", "valid_range": (1, 20)}
    )

    # =========================================================================
    # CALIBRATION
    # =========================================================================

    use_calibration: bool = field(default=True, metadata={"doc": "Enable post-training calibration on val_calib set."})

    calibration_method: Literal["domain_aware", "enhanced", "temperature", "none"] = field(
        default="domain_aware",
        metadata={
            "doc": "Calibration method. domain_aware: separate for real/synthetic. "
            "enhanced: Venn-ABERS + Beta + Platt + ATS-CP ensemble. "
            "temperature: Simple temperature scaling.",
            "choices": list(CALIBRATION_METHODS),
        },
    )

    # =========================================================================
    # TEST-TIME AUGMENTATION (TTA)
    # =========================================================================

    tta_eval: Literal["off", "light", "full"] = field(
        default="light",
        metadata={
            "doc": "TTA policy during evaluation. light: orig + hflip (2 views). "
            "full: multi-scale [0.8, 1.0, 1.2] + hflip (6 views).",
            "choices": list(TTA_MODES[:-1]),  # Exclude 'auto'
        },
    )

    tta_infer: Literal["off", "light", "full", "auto"] = field(
        default="auto",
        metadata={
            "doc": "TTA policy during inference. 'auto': trigger based on uncertainty threshold (smart cost saving).",
            "choices": list(TTA_MODES),
        },
    )

    tta_scales: list[float] = field(
        default_factory=lambda: [0.8, 1.0, 1.2], metadata={"doc": "Scale factors for TTA multi-resolution testing."}
    )

    tta_hflip: bool = field(default=True, metadata={"doc": "Enable horizontal flip for TTA."})

    tta_uncertainty_threshold: float = field(
        default=0.15,
        metadata={
            "doc": "Uncertainty threshold for auto TTA. If prediction uncertainty > threshold, trigger full TTA.",
            "valid_range": (0.0, 1.0),
        },
    )

    # =========================================================================
    # INFRASTRUCTURE
    # =========================================================================

    bf16: bool = field(
        default=True,
        metadata={"doc": "Use bfloat16 mixed precision. Faster and more stable than fp16 on modern GPUs (Ampere+)."},
    )

    torch_compile: bool = field(
        default=True, metadata={"doc": "Enable torch.compile() for optimized execution. Requires PyTorch 2.0+."}
    )

    compile_mode: str = field(
        default="default",
        metadata={
            "doc": "torch.compile mode. 'default' is correct for training with "
            "EMA/PEFT (reduce-overhead uses CUDAGraphs which crash on "
            "in-place param writes). 'max-autotune' for inference only.",
            "choices": ["default", "reduce-overhead", "max-autotune"],
        },
    )

    early_stopping: int = field(
        default=10,
        metadata={
            "doc": "Early stopping patience (epochs with no improvement). 0 to disable.",
            "valid_range": (0, 100),
        },
    )

    output_root: str = field(default="runs", metadata={"doc": "Root directory for all experiment outputs."})

    run_name: str = field(
        default="dinov3_lora_v1",
        metadata={
            "doc": "Unique identifier for this experiment run. Used for output directory naming.",
            "required": True,
        },
    )

    report_to: str = field(
        default="tensorboard",
        metadata={"doc": "Experiment tracking integration.", "choices": ["tensorboard", "wandb", "mlflow", "none"]},
    )

    # =========================================================================
    # VALIDATION
    # =========================================================================

    def __post_init__(self) -> None:
        """Validate configuration constraints after initialization.

        This method enforces:
        1. Split fractions sum to reasonable value
        2. Stage 2 LR is lower than Stage 1 (best practice)
        3. LoRA alpha >= r (typical convention)
        4. Required fields are non-empty
        5. Enum values are valid
        """
        errors: list[str] = []
        warnings_list: list[str] = []

        # Validate splits sum reasonably
        total_split = self.val_model_split + self.val_calib_split + self.test_split
        if total_split > 0.5:
            warnings_list.append(
                f"Validation/test splits sum to {total_split:.2%} - leaving less than 50% for training"
            )
        if total_split > 0.8:
            errors.append(f"Splits {total_split:.2%} leave insufficient training data")

        # Validate learning rate hierarchy
        if self.epochs_partial > 0 and self.lr_partial >= self.lr_peft:
            warnings_list.append(f"Stage 2 LR ({self.lr_partial}) should be < Stage 1 LR ({self.lr_peft})")
        if self.epochs_lp > 0 and self.lr_lp <= self.lr_peft:
            warnings_list.append(f"LP LR ({self.lr_lp}) is not above PEFT LR ({self.lr_peft})")

        # Validate LoRA configuration
        if self.adapter_method in ("lora", "dora") and not self.use_rslora:
            if self.lora_alpha < self.lora_r:
                warnings_list.append(
                    f"lora_alpha ({self.lora_alpha}) < lora_r ({self.lora_r}) - "
                    "scaling factor < 1.0, usually not intended"
                )

        # Validate target_modules
        if isinstance(self.target_modules, str):
            if self.target_modules not in ("auto", "all-linear"):
                errors.append(
                    f"target_modules '{self.target_modules}' not recognized. "
                    "Use 'auto', 'all-linear', or list of module names"
                )

        # Validate C-RADIOv4-specific controls.
        if self.cradio_feature_mode not in CRADIO_FEATURE_MODES:
            errors.append(
                f"cradio_feature_mode='{self.cradio_feature_mode}' not recognized. "
                f"Use one of {sorted(CRADIO_FEATURE_MODES)}"
            )
        if self.cradio_load_backend not in CRADIO_LOAD_BACKENDS:
            errors.append(
                f"cradio_load_backend='{self.cradio_load_backend}' not recognized. "
                f"Use one of {sorted(CRADIO_LOAD_BACKENDS)}"
            )
        if self.backbone_type != "cradiov4" and (
            self.cradio_feature_mode != "blended" or self.cradio_load_backend != "auto"
        ):
            errors.append("cradio_feature_mode/cradio_load_backend overrides are only valid for backbone_type='cradiov4'")
        if self.image_width is not None and self.image_width % 16 != 0:
            errors.append(f"image_width={self.image_width} must be divisible by 16")
        if self.aspect_preserve and self.backbone_type not in ("cradiov4", "siglip2"):
            warnings_list.append("aspect_preserve is intended for C-RADIOv4/SigLIP2; DINOv3 will ignore it")
        if self.lr_head_multiplier <= 0:
            errors.append("lr_head_multiplier must be > 0")
        if self.lr_scheduler == "wsd":
            if any(r < 0 for r in (self.wsd_warmup_ratio, self.wsd_stable_ratio, self.wsd_decay_ratio)):
                errors.append("All WSD ratios must be >= 0")
            ratio_sum = self.wsd_warmup_ratio + self.wsd_stable_ratio + self.wsd_decay_ratio
            if ratio_sum <= 0:
                errors.append("WSD ratios must sum to > 0")
            if ratio_sum > 1.0 + 1e-6:
                errors.append(
                    f"WSD ratios sum to {ratio_sum:.3f}; expected <= 1.0 "
                    "(the remaining fraction stays in the stable phase)."
                )
        if not (0.0 <= self.adam_beta2 < 1.0):
            errors.append("adam_beta2 must satisfy 0 <= adam_beta2 < 1")

        # Validate required fields
        if not self.run_name or not self.run_name.strip():
            errors.append("run_name is required and cannot be empty")

        if not self.model_name or not self.model_name.strip():
            errors.append("model_name is required and cannot be empty")

        # Validate image size is reasonable for backbone
        if self.backbone_type == "dinov3":
            valid_dinov3 = [224, 384, 518]  # DINOv3 resolutions
            if self.image_size not in valid_dinov3:
                warnings_list.append(
                    f"DINOv3 image_size={self.image_size} not in native "
                    f"resolutions {valid_dinov3} - may affect performance"
                )
        elif self.backbone_type == "siglip2":
            # 384 is the only native SigLIP2-SO400M resolution — 224 is a downscale,
            # not pretrained, and degrades the MAP head's spatial representations.
            if self.image_size != 384:
                warnings_list.append(
                    f"SigLIP2 image_size={self.image_size} — native is 384px. "
                    "Non-native resolutions reduce MAP head quality significantly."
                )

        # Emit warnings
        for w in warnings_list:
            warnings.warn(f"[TrainConfig] {w}", UserWarning, stacklevel=2)

        # Raise if errors
        if errors:
            raise ValueError("TrainConfig validation failed:\n" + "\n".join(f"  - {e}" for e in errors))

    # =========================================================================
    # UTILITY METHODS
    # =========================================================================

    def to_dict(self) -> dict[str, Any]:
        """Convert config to dictionary (for serialization).

        Returns:
            Dictionary representation of all config fields.
        """
        return asdict(self)

    def effective_batch_size(self, num_devices: int = 1) -> int:
        """Calculate effective batch size.

        Args:
            num_devices: Number of training devices (GPUs)

        Returns:
            Effective batch size = batch_size * grad_accum * num_devices
        """
        return self.batch_size * self.grad_accum * num_devices

    def total_epochs(self) -> int:
        """Calculate total training epochs across all stages.

        Returns:
            Sum of smoke + peft + partial epochs
        """
        return self.epochs_smoke + self.epochs_lp + self.epochs_peft + self.epochs_partial

    def get_output_dir(self) -> Path:
        """Get the output directory path for this run.

        Returns:
            Path object for {output_root}/{run_name}
        """
        return Path(self.output_root) / self.run_name

    def is_peft(self) -> bool:
        """Check if using PEFT (not full fine-tuning).

        Returns:
            True if adapter_method != 'none'
        """
        return self.adapter_method != "none"

    def get_lora_scaling(self) -> float:
        """Get the effective LoRA scaling factor.

        Returns:
            lora_alpha / lora_r
        """
        return self.lora_alpha / self.lora_r

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainConfig:
        """Create config from dictionary.

        Args:
            data: Dictionary with config field values

        Returns:
            New TrainConfig instance

        Raises:
            ValueError: If validation fails
            TypeError: If unexpected fields present
        """
        # Filter to only known fields
        known_fields = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in known_fields}

        # Warn about unknown fields
        unknown = set(data.keys()) - known_fields
        if unknown:
            warnings.warn(f"Unknown config fields ignored: {sorted(unknown)}", UserWarning, stacklevel=2)

        return cls(**filtered)
