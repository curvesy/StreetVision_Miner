"""
Train C-RADIOv4-H for Roadwork Detection — 2026 LP-FT + APLA + GMixout + NATIXRewardLoss

C-RADIOv4-H (NVIDIA, Jan 2026): Agglomerative distillation of DINOv3-7B + SigLIP2-g + SAM3.
3-phase training:
    Phase 1: Linear Probe (frozen backbone, converge heads)          — 10 epochs
    Phase 2: APLA Fine-Tune (progressive backbone unfreezing)        — 50 epochs
    Phase 3: Reward-Aware Fine-Tune (NATIXRewardLoss curriculum)     — 5 epochs

Usage:
    # Defaults
    python -m training.classifiers.train_cradiov4 --data.root /data/natix

    # Load YAML preset
    python -m training.classifiers.train_cradiov4 \\
        --config_path configs/training/phase2_apla.yaml

    # YAML + override
    python -m training.classifiers.train_cradiov4 \\
        --config_path configs/training/phase2_apla.yaml \\
        --phase2.base_lr 5e-5 \\
        --log.wandb_project my-project

    # Distributed (torchrun)
    torchrun --nproc_per_node=2 -m training.classifiers.train_cradiov4 \\
        --data.root /data/natix --opt.use_bf16 true
"""

from __future__ import annotations

import dataclasses
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import torch
torch.set_float32_matmul_precision('high')  # recover 20-30% Tensor Core throughput on Ampere

from torch.optim import AdamW
from sklearn.metrics import matthews_corrcoef
from loguru import logger

from src.utils.reproducibility.seed import set_seed
from models_2026.classifiers.cradiov4_classifier import CRADIOv4Classifier
from training.config import TrainConfig, as_dict
from training.mcc_loss import HybridMCCBCELoss, MCCLossConfig
from training.classifiers.natix_reward_loss import NATIXRewardLoss, GMixout
from training.classifiers.dataset import create_dataloaders
from training.checkpoint_manager import CheckpointManager
from training.classifiers.apla import apply_apla
from training.patches import (
    validate_with_tta,
    log_batch,
    log_epoch,
    finish_logging,
    create_warm_restarts_scheduler,
)


# ─────────────────────────────────────────────────────────────────────────────
# Shared context passed between setup → phase functions
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class _Ctx:
    model: Any
    train_loader: Any
    val_loader: Any
    device: torch.device
    save_dir: Path
    ckpt_mgr: CheckpointManager
    tracker: Any
    dtype: torch.dtype
    scaler: Any
    ema: Any
    swa_helper: Any
    tta: Any
    warm_restarts_config: Any
    model_soup: Any
    gpu_aug: Any
    is_distributed: bool
    local_rank: int


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _raw(m: Any) -> Any:
    """Unwrap DDP and torch.compile wrappers to access raw model attributes."""
    if hasattr(m, 'module'):
        m = m.module
    if hasattr(m, '_orig_mod'):
        m = m._orig_mod
    return m


def _save_heads(model: Any, ckpt_mgr: CheckpointManager, phase: int, epoch: int,
                best_mcc: float, tag: str, use_dora: bool = False,
                optimal_threshold: float = 0.5) -> None:
    """Save head modules + APLA/DoRA backbone weights to safetensors."""
    _m = _raw(model)
    flat: dict = {}

    head_modules = [
        ('global_head',    _m.global_head),
        ('spatial_reduce', _m.spatial_reduce),
        ('classifier',     _m.classifier),
    ]
    if hasattr(_m, 'spatial_proj'):
        head_modules.append(('spatial_proj', _m.spatial_proj))

    for prefix, mod in head_modules:
        for k, v in mod.state_dict().items():
            flat[f'{prefix}.{k}'] = v

    if not use_dora:
        for bname, bparam in _m.backbone.named_parameters():
            if bparam.requires_grad:
                flat[f'backbone.{bname}'] = bparam.data

    ckpt_mgr.save_safetensors(
        flat,
        {'epoch': str(epoch), 'mcc': str(best_mcc), 'phase': str(phase),
         'optimal_threshold': str(optimal_threshold)},
        tag=tag,
    )


def _build_llrd_param_groups(model: Any, base_lr: float, head_lr: float,
                              lr_decay: float = 0.85, use_dora: bool = False) -> list:
    """Build Layer-wise LR Decay (LLRD) param groups for ViT-H backbone + heads."""
    groups = []
    for name, param in _raw(model).backbone.named_parameters():
        if not param.requires_grad:
            continue
        if use_dora and any(k in name for k in ('lora_A', 'lora_B', 'lora_magnitude_vector')):
            groups.append({'params': [param], 'lr': head_lr})
            continue
        layer_idx = 0
        if 'blocks.' in name:
            try:
                layer_idx = int(name.split('blocks.')[1].split('.')[0]) + 1
            except ValueError:
                pass
        lr_scale = lr_decay ** (32 - layer_idx)
        groups.append({'params': [param], 'lr': base_lr * lr_scale})

    _m = _raw(model)
    head_mods = [_m.global_head, _m.spatial_reduce, _m.classifier]
    if hasattr(_m, 'spatial_proj'):
        head_mods.append(_m.spatial_proj)
    for mod in head_mods:
        groups.append({'params': list(mod.parameters()), 'lr': head_lr})
    return groups


def _wrap_sam_lookahead(optimizer: Any, model: Any, cfg: TrainConfig) -> Any:
    """Wrap optimizer with SAM and/or Lookahead. No-op for AdamWScheduleFree."""
    if optimizer.__class__.__name__ == 'AdamWScheduleFree':
        return optimizer
    if cfg.opt.use_sam:
        try:
            from training.optimizations_2026.sam import SAM
            allowed = {'lr', 'weight_decay', 'eps', 'betas', 'amsgrad', 'momentum'}
            defaults = {k: v for k, v in optimizer.defaults.items() if k in allowed}
            optimizer = SAM(model.parameters(), base_optimizer=type(optimizer),
                            rho=0.05, adaptive=True, **defaults)
            logger.info("SAM optimizer applied (rho=0.05, adaptive=True)")
        except Exception as e:
            logger.warning(f"SAM wrapping failed: {e}")
    if cfg.opt.use_lookahead:
        try:
            from training.optimizations_2026.lookahead import Lookahead
            optimizer = Lookahead(optimizer, k=5, alpha=0.5)
            logger.info("Lookahead optimizer applied (k=5, alpha=0.5)")
        except Exception as e:
            logger.warning(f"Lookahead wrapping failed: {e}")
    return optimizer


# ─────────────────────────────────────────────────────────────────────────────
# Training loop (unchanged from previous session — all bug fixes preserved)
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, device, gmixout=None, ema=None,
                    swa_helper=None, epoch=None, dtype=torch.float32, scaler=None,
                    warm_restarts=None, tracker=None, phase="train", gpu_aug=None,
                    global_step_offset=0):
    """Train one epoch with BF16, SAM, GMixout, EMA, SWA support."""
    from torch.amp import autocast
    from training.optimizations_2026.sam import SAM

    model.train()
    total_loss = 0
    all_preds, all_labels = [], []
    global_step = global_step_offset + (epoch * len(loader) if epoch is not None else 0)
    is_sam = isinstance(optimizer, SAM)

    for batch_idx, batch in enumerate(loader):
        if isinstance(batch, (tuple, list)):
            images, labels = batch[0].to(device), batch[1].to(device)
        else:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)

        if gpu_aug is not None:
            with torch.no_grad():
                images = gpu_aug(images)

        if is_sam:
            _logits_ref = [None]

            def closure():
                optimizer.zero_grad()
                with autocast('cuda', dtype=dtype, enabled=(dtype != torch.float32)):
                    _logits = model(images)
                    _loss_labels = labels.float()
                    _loss = criterion(_logits, _loss_labels)
                _logits_ref[0] = _logits.detach()
                if scaler:
                    scaler.scale(_loss).backward()
                    scaler.unscale_(optimizer)
                else:
                    _loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                return _loss

            loss = optimizer.step(closure)
            logits = _logits_ref[0]
            if scaler:
                scaler.update()
        else:
            optimizer.zero_grad()
            torch.compiler.cudagraph_mark_step_begin()
            with autocast('cuda', dtype=dtype, enabled=(dtype != torch.float32)):
                logits = model(images).clone()

            loss_labels = labels.float()
            loss = criterion(logits.float(), loss_labels)

            if torch.isnan(loss) or torch.isinf(loss):
                logger.warning(f"NaN/Inf loss at batch {batch_idx}, skipping")
                optimizer.zero_grad()
                continue

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

        if gmixout is not None:
            gmixout.step(model)
        if ema is not None:
            ema.update(model)
        if warm_restarts is not None and epoch is not None:
            warm_restarts.step(epoch, batch_idx)

        if logits.dim() == 2 and logits.shape[1] > 1:
            preds = logits.argmax(dim=-1)
        else:
            preds = (torch.sigmoid(logits) > 0.5).int()

        total_loss += loss.item()
        all_preds.extend(preds.cpu().numpy())
        label_indices = labels.argmax(dim=-1) if labels.dim() > 1 else labels
        all_labels.extend(label_indices.cpu().numpy())

        if tracker and batch_idx % 10 == 0:
            log_batch(tracker, {
                f'{phase}/loss': loss.item(),
                f'{phase}/lr': optimizer.param_groups[0]['lr'],
            }, step=global_step + batch_idx)

    return total_loss / len(loader), matthews_corrcoef(all_labels, all_preds)


# ─────────────────────────────────────────────────────────────────────────────
# Setup
# ─────────────────────────────────────────────────────────────────────────────

def setup(cfg: TrainConfig) -> _Ctx:
    """One-time initialisation: seed, device, model, dataloaders, optimizations, tracking."""
    set_seed(cfg.seed)

    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_distributed = world_size > 1

    if is_distributed:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    save_dir = Path(cfg.log.save_dir)
    if not is_distributed or local_rank == 0:
        save_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"C-RADIOv4 training | device={device} | save_dir={save_dir} | distributed={is_distributed}")
        logger.info(f"BF16={cfg.opt.use_bf16} compile={cfg.opt.use_compile} EMA={cfg.opt.use_ema} "
                    f"SWA={cfg.opt.use_swa} TTA={cfg.opt.use_tta}")

    # Model — create and DDP-wrap before dataloaders so DistributedSampler sees correct flag
    model = CRADIOv4Classifier(num_classes=2, pretrained=True).to(device)
    if is_distributed:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    # FP8 (Ada Lovelace / Hopper only — A6000 is SM 8.6, skipped silently)
    _cc = torch.cuda.get_device_capability(0)
    if _cc[0] > 8 or (_cc[0] == 8 and _cc[1] >= 9):
        try:
            import torchao
            torchao.float8.convert_to_float8_training(
                model.module if is_distributed else model,
                module_filter_fn=lambda mod, fqn: (
                    isinstance(mod, torch.nn.Linear)
                    and "vision" not in fqn
                    and mod.in_features % 16 == 0
                    and mod.out_features % 16 == 0
                )
            )
            logger.info(f"FP8 enabled via torchao (SM {_cc[0]}.{_cc[1]})")
        except ImportError:
            pass
    else:
        logger.info(f"FP8 skipped: SM {_cc[0]}.{_cc[1]} < 8.9 (requires RTX 4090 / H100)")

    # torch.compile
    if cfg.opt.use_compile and hasattr(torch, 'compile'):
        try:
            model = torch.compile(model, mode='default')
            logger.info("torch.compile enabled")
        except Exception as e:
            logger.warning(f"torch.compile failed: {e}")

    # Resume from checkpoint
    if cfg.resume:
        try:
            from safetensors.torch import load_file
            ck = load_file(cfg.resume)
        except ImportError:
            ck = torch.load(cfg.resume, map_location="cpu", weights_only=True)
        _raw(model).load_state_dict(ck, strict=False)
        logger.info(f"Resumed from {cfg.resume} (strict=False)")

    # Dataloaders (Phase 1: hard labels, no MixUp/CutMix)
    train_loader, val_loader = create_dataloaders(
        data_root=cfg.data.root,
        batch_size=cfg.data.batch_size,
        img_size=cfg.data.img_size,
        num_workers=cfg.data.num_workers,
        use_synthetic=cfg.data.use_synthetic,
        validator_matched=cfg.data.validator_matched,
        use_gps_sampling=cfg.data.use_gps_sampling,
        use_heavy_aug=cfg.data.use_heavy_aug,
        use_mixup_cutmix=False,
        use_cradiov4=True,
        is_distributed=is_distributed,
    )

    # GPU batch augmentation (Kornia)
    gpu_aug = None
    if cfg.data.use_heavy_aug:
        from data.augmentation.heavy_aug_kornia import GPUBatchAugmentation
        gpu_aug = GPUBatchAugmentation(img_size=cfg.data.img_size, p=0.5, normalize=False).to(device)
        gpu_aug.train()
        logger.info(f"GPUBatchAugmentation enabled on {device}")

    # BF16
    dtype = torch.bfloat16 if cfg.opt.use_bf16 else torch.float32
    scaler = None  # BF16 uses autocast only (FP16 needs GradScaler, BF16 does not)

    # EMA
    ema = None
    if cfg.opt.use_ema:
        try:
            from training.optimizations_2026.ema import EMA
            ema = EMA(model, decay=0.9999)
            logger.info("EMA enabled (decay=0.9999)")
        except ImportError:
            logger.warning("EMA requested but module not found")

    # SWA
    swa_helper = None
    if cfg.opt.use_swa:
        try:
            from training.optimizations_2026.swa import SWAHelper, SWAConfig
            swa_start = cfg.opt.swa_start_epoch or max(10, cfg.phase2.epochs // 3)
            swa_helper = SWAHelper(
                model,
                cfg=SWAConfig(start_epoch=swa_start, anneal_epochs=5, swa_lr=None)
            )
            logger.info(f"SWA enabled (starts at epoch {swa_start})")
        except ImportError as e:
            logger.warning(f"SWA module not found: {e}")

    # Warm Restarts config (actual scheduler created per-phase)
    warm_restarts_config = None
    if cfg.opt.use_warm_restarts:
        try:
            from training.optimizations_2026.warm_restarts import WarmRestartsConfig
            warm_restarts_config = WarmRestartsConfig(T_0=10, T_mult=2, eta_min=1e-6)
            logger.info("Warm Restarts config ready (T_0=10, T_mult=2)")
        except ImportError as e:
            logger.warning(f"Warm Restarts module not found: {e}")

    # TTA
    tta = None
    if cfg.opt.use_tta:
        try:
            from training.optimizations_2026.tta import ClassificationTTA, TTAConfig
            tta = ClassificationTTA(cfg=TTAConfig(scales=[1.0], hflip=True, reduction="mean"), device=device)
            logger.info("TTA enabled (scales=[1.0], hflip=True, reduction=mean)")
        except ImportError as e:
            logger.warning(f"TTA module not found: {e}")

    # Model Soup
    model_soup = None
    if cfg.opt.use_model_soup:
        try:
            from training.optimizations_2026.model_soup import ModelSoup, ModelSoupConfig
            model_soup = ModelSoup(cfg=ModelSoupConfig(strategy='greedy', recalibrate_bn=True))
            logger.info("Model Soup enabled (greedy)")
        except ImportError as e:
            logger.warning(f"Model Soup module not found: {e}")

    # Gradient Checkpointing
    if cfg.opt.use_gradient_checkpointing:
        try:
            from training.optimizations_2026 import enable_gradient_checkpointing
            model = enable_gradient_checkpointing(model)
            logger.info("Gradient checkpointing enabled")
        except Exception as e:
            logger.warning(f"Gradient checkpointing failed: {e}")

    # W&B + MLflow tracking
    tracker = None
    try:
        from training.optimizations_2026.tracking import WandBMLflowLogger
        run_name = cfg.log.wandb_name or f"CRADIOv4-H-{cfg.data.img_size}px"
        tracker = WandBMLflowLogger(
            project=cfg.log.wandb_project,
            experiment_name="natix-classifiers",
            run_name=run_name,
            config=as_dict(cfg),
            tags=["2026", "CRADIOv4"],
            wandb_entity=cfg.log.wandb_entity,
            mlflow_uri=cfg.log.mlflow_uri,
            enabled=cfg.log.wandb_project is not None,
        )
        logger.info(f"W&B + MLflow tracking enabled (project={cfg.log.wandb_project})")
    except Exception as e:
        logger.warning(f"Tracking setup failed: {e}")

    # CheckpointManager
    ckpt_mgr = CheckpointManager(
        save_dir=str(save_dir),
        model_name="cradiov4",
        hf_repo=cfg.log.hf_repo,
        hf_token=os.environ.get('HF_TOKEN'),
    )

    return _Ctx(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        save_dir=save_dir,
        ckpt_mgr=ckpt_mgr,
        tracker=tracker,
        dtype=dtype,
        scaler=scaler,
        ema=ema,
        swa_helper=swa_helper,
        tta=tta,
        warm_restarts_config=warm_restarts_config,
        model_soup=model_soup,
        gpu_aug=gpu_aug,
        is_distributed=is_distributed,
        local_rank=local_rank,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Phase 1: Linear Probe
# ─────────────────────────────────────────────────────────────────────────────

def run_phase1(cfg: TrainConfig, ctx: _Ctx) -> tuple[float, float]:
    """Freeze backbone, train heads only. Returns (best_val_mcc, optimal_threshold)."""
    logger.info(f"=== Phase 1: Linear Probe ({cfg.phase1.epochs} epochs, lr={cfg.phase1.lr}) ===")

    for param in ctx.model.parameters():
        param.requires_grad = False

    _m = _raw(ctx.model)
    head_mods = [_m.global_head, _m.spatial_reduce, _m.classifier]
    if hasattr(_m, 'spatial_proj'):
        head_mods.append(_m.spatial_proj)
    p1_params = []
    for mod in head_mods:
        for param in mod.parameters():
            param.requires_grad = True
            p1_params.append(param)

    criterion = HybridMCCBCELoss(MCCLossConfig(pos_rate=0.15))
    optimizer = AdamW(p1_params, lr=cfg.phase1.lr, weight_decay=cfg.phase1.weight_decay)
    optimizer = _wrap_sam_lookahead(optimizer, ctx.model, cfg)
    warm_restarts = create_warm_restarts_scheduler(
        optimizer, ctx.warm_restarts_config, len(ctx.train_loader)
    )

    best_mcc = -1.0
    best_thresh = 0.5
    patience_counter = 0

    for epoch in range(cfg.phase1.epochs):
        criterion.set_epoch(epoch)
        loss, train_mcc = train_one_epoch(
            ctx.model, ctx.train_loader, criterion, optimizer, ctx.device,
            gmixout=None, ema=ctx.ema, swa_helper=None, epoch=epoch,
            dtype=ctx.dtype, scaler=None,   # frozen backbone: no backward through backbone
            warm_restarts=warm_restarts, tracker=ctx.tracker, phase="phase1",
            gpu_aug=ctx.gpu_aug,
        )

        val_results = validate_with_tta(ctx.model, ctx.val_loader, ctx.device,
                                        tta=ctx.tta if cfg.opt.use_tta else None,
                                        ema=ctx.ema, swa_helper=None)
        val_mcc, val_acc = val_results['mcc'], val_results['accuracy']
        opt_thresh = val_results.get('optimal_threshold', 0.5)

        logger.info(f"[P1] Epoch {epoch+1}/{cfg.phase1.epochs} — "
                    f"loss={loss:.4f} train_mcc={train_mcc:.4f} "
                    f"val_mcc={val_mcc:.4f} val_acc={val_acc:.4f}")

        log_epoch(ctx.tracker, {
            'phase1/train_loss': loss, 'phase1/train_mcc': train_mcc,
            'phase1/val_mcc': val_mcc, 'phase1/val_acc': val_acc,
        }, step=epoch)

        if val_mcc > best_mcc:
            best_mcc = val_mcc
            best_thresh = opt_thresh
            patience_counter = 0
            if not ctx.is_distributed or ctx.local_rank == 0:
                _save_heads(ctx.model, ctx.ckpt_mgr, phase=1, epoch=epoch,
                            best_mcc=best_mcc, tag=f"phase1_ep{epoch:03d}_mcc{best_mcc:.4f}",
                            optimal_threshold=opt_thresh)
            logger.info(f"  ✅ New best MCC: {best_mcc:.4f} (saved + uploading to W&B/HF)")
        else:
            patience_counter += 1
            if patience_counter >= cfg.phase1.early_stopping_patience:
                logger.info(f"  Early stopping at epoch {epoch+1}")
                break

    return best_mcc, best_thresh


# ─────────────────────────────────────────────────────────────────────────────
# Phase 2: APLA Fine-Tune
# ─────────────────────────────────────────────────────────────────────────────

def run_phase2(cfg: TrainConfig, ctx: _Ctx, incoming_best_mcc: float) -> tuple[float, float]:
    """Progressive APLA fine-tune with Schedule-Free AdamW. Returns (best_val_mcc, optimal_threshold)."""
    use_dora = cfg.phase2.use_dora
    method = "DoRA" if use_dora else "APLA"
    logger.info(f"=== Phase 2: {method} Fine-Tune ({cfg.phase2.epochs} epochs) ===")

    # LP-FT: reload best Phase 1 checkpoint — not last in-memory epoch
    # Skip if --resume already points to a Phase 2 checkpoint (resuming mid-Phase 2)
    _resuming_p2 = cfg.resume and 'phase2' in Path(cfg.resume).name
    if _resuming_p2:
        logger.info(f"  Resuming from Phase 2 checkpoint ({Path(cfg.resume).name}) — skipping P1 reload")
    else:
        _p1_ckpts = sorted(
            ctx.save_dir.glob("cradiov4_phase1_ep*.safetensors"),
            key=lambda p: int(re.search(r'_ep(\d+)', p.stem).group(1))  # numeric, not lexicographic
        )
        if _p1_ckpts:
            _best_p1 = _p1_ckpts[-1]
            try:
                from safetensors.torch import load_file as _lf
                _st = _lf(_best_p1)
            except ImportError:
                _st = torch.load(_best_p1, map_location="cpu", weights_only=True)
            miss, unexpected = _raw(ctx.model).load_state_dict(_st, strict=False)
            logger.info(f"  Reloaded best P1 ckpt: {_best_p1.name} "
                        f"(missing={len(miss)}, unexpected={len(unexpected)})")
        else:
            logger.warning("  No Phase 1 checkpoints found — using last in-memory weights")

    # Recreate train_loader with MixUp/CutMix if requested
    train_loader = ctx.train_loader
    if cfg.data.use_mixup_cutmix:
        train_loader, _ = create_dataloaders(
            data_root=cfg.data.root, batch_size=cfg.data.batch_size,
            img_size=cfg.data.img_size, num_workers=cfg.data.num_workers,
            use_synthetic=cfg.data.use_synthetic, validator_matched=cfg.data.validator_matched,
            use_gps_sampling=cfg.data.use_gps_sampling, use_heavy_aug=cfg.data.use_heavy_aug,
            use_mixup_cutmix=True, use_cradiov4=True, is_distributed=ctx.is_distributed,
        )
        logger.info("  MixUp/CutMix enabled for Phase 2")

    base_lr = cfg.phase2.base_lr
    head_lr = cfg.phase2.head_lr
    lr_decay = cfg.phase2.lr_decay

    if use_dora:
        for param in ctx.model.parameters():
            param.requires_grad = True
        try:
            from peft import LoraConfig, get_peft_model
            dora_cfg = LoraConfig(
                use_dora=True, use_rslora=True, r=8, lora_alpha=16,
                target_modules=["qkv", "proj", "fc1", "fc2"], lora_dropout=0.05,
                bias="none", layers_to_transform=list(range(24, 32)),
            )
            _raw(ctx.model).backbone = get_peft_model(_raw(ctx.model).backbone, dora_cfg)
            if not ctx.is_distributed or ctx.local_rank == 0:
                _raw(ctx.model).backbone.print_trainable_parameters()
            logger.info("  DoRA applied to backbone blocks 24-31")
        except Exception as e:
            logger.warning(f"  DoRA failed ({e}) — falling back to full fine-tune")
    else:
        # Freeze all, unfreeze heads + APLA blocks 30-31 (progressive start)
        for param in ctx.model.parameters():
            param.requires_grad = False
        _m = _raw(ctx.model)
        for mod in ([_m.global_head, _m.spatial_reduce, _m.classifier] +
                    ([_m.spatial_proj] if hasattr(_m, 'spatial_proj') else [])):
            for param in mod.parameters():
                param.requires_grad = True
        apply_apla(_raw(ctx.model).backbone, block_range=range(30, 32))
        logger.info("  APLA: epoch 0 → blocks 30-31")

    # GMixout anchors to backbone params only (Phase 1 freezes backbone → values = pretrained)
    # Use ctx.model.named_parameters() namespace so keys match GMixout.step() iteration exactly.
    # Filter to "backbone." names only — heads are excluded so head training signal is unobstructed.
    pretrained_weights = {n: p.data.clone() for n, p in ctx.model.named_parameters()
                          if "backbone." in n and p.requires_grad}
    _gmixout_overlap = len(pretrained_weights)
    assert _gmixout_overlap > 0, (
        "GMixout anchor is empty — no backbone params found in ctx.model.named_parameters(). "
        "Check that _raw(ctx.model) has a .backbone attribute."
    )
    logger.info(f"GMixout anchor: {_gmixout_overlap} backbone params")
    gmixout = GMixout(ctx.model, pretrained_weights, masking_rate=0.15, ema_decay=0.999, k=38)

    from schedulefree import AdamWScheduleFree
    param_groups = _build_llrd_param_groups(ctx.model, base_lr, head_lr, lr_decay, use_dora)
    optimizer = AdamWScheduleFree(
        param_groups,
        warmup_steps=len(train_loader) * cfg.phase2.warmup_epochs,
        weight_decay=cfg.phase2.weight_decay,
    )

    criterion = HybridMCCBCELoss(MCCLossConfig(pos_rate=0.15))

    # Progressive APLA expansion schedule (additive — does NOT re-freeze earlier blocks)
    _apla_stages = [
        (int(cfg.phase2.epochs * 0.20), range(28, 30)),  # e.g. epoch 10: add blocks 28-29
        (int(cfg.phase2.epochs * 0.50), range(24, 28)),  # e.g. epoch 25: add blocks 24-27
    ]
    _apla_pat = re.compile(r'blocks\.(\d+)\.attn\.proj\.(weight|bias)')

    best_mcc = incoming_best_mcc
    best_thresh = 0.5
    patience_counter = 0

    for epoch in range(cfg.phase2.epochs):
        # Additive APLA expansion at scheduled thresholds
        if not use_dora:
            for _thresh, _new_blocks in _apla_stages:
                if epoch == _thresh:
                    _newly_unfrozen = 0
                    for _bname, _bparam in _raw(ctx.model).backbone.named_parameters():
                        _mm = _apla_pat.search(_bname)
                        if _mm and int(_mm.group(1)) in _new_blocks:
                            _bparam.requires_grad_(True)
                            _bidx = int(_bname.split('blocks.')[1].split('.')[0]) + 1
                            _lrs = lr_decay ** (32 - _bidx)
                            _pg = {'params': [_bparam], 'lr': base_lr * _lrs}
                            # If SWALR already started, new param groups need 'swa_lr' or SWALR.step() crashes
                            if (ctx.swa_helper is not None and ctx.swa_helper._started
                                    and len(optimizer.param_groups) > 0):
                                _pg['swa_lr'] = optimizer.param_groups[0].get('swa_lr', base_lr * _lrs)
                            optimizer.add_param_group(_pg)
                            _newly_unfrozen += _bparam.numel()
                    logger.info(f"  APLA: epoch {epoch} → added blocks "
                                f"{_new_blocks.start}-{_new_blocks.stop-1} "
                                f"(+{_newly_unfrozen:,} params)")
                    break

        criterion.set_epoch(epoch)
        optimizer.train()
        loss, train_mcc = train_one_epoch(
            ctx.model, train_loader, criterion, optimizer, ctx.device,
            gmixout=gmixout, ema=ctx.ema, swa_helper=ctx.swa_helper, epoch=epoch,
            dtype=ctx.dtype, scaler=ctx.scaler, warm_restarts=None,
            tracker=ctx.tracker, phase="phase2", gpu_aug=ctx.gpu_aug,
            global_step_offset=cfg.phase1.epochs * len(train_loader),
        )

        # optimizer.eval() MUST come before SWA snapshot: SF-AdamW copies primal x into
        # model.parameters() on .eval() — without this, update_parameters() snapshots z (momentum).
        optimizer.eval()
        if ctx.swa_helper is not None:
            ctx.swa_helper.update_on_epoch_end(ctx.model, optimizer, epoch)
        if ctx.swa_helper is not None and ctx.swa_helper.is_active(epoch):
            from torch.optim.swa_utils import update_bn
            update_bn(train_loader, ctx.swa_helper.swa_model, device=ctx.device)

        val_results = validate_with_tta(ctx.model, ctx.val_loader, ctx.device,
                                        tta=ctx.tta if cfg.opt.use_tta else None,
                                        ema=None,  # SF provides eval weights via optimizer.eval()
                                        swa_helper=ctx.swa_helper)
        val_mcc, val_acc = val_results['mcc'], val_results['accuracy']
        opt_thresh = val_results.get('optimal_threshold', 0.5)

        logger.info(f"[P2] Epoch {epoch+1}/{cfg.phase2.epochs} — "
                    f"loss={loss:.4f} train_mcc={train_mcc:.4f} "
                    f"val_mcc={val_mcc:.4f} val_acc={val_acc:.4f}")

        log_epoch(ctx.tracker, {
            'phase2/train_loss': loss, 'phase2/train_mcc': train_mcc,
            'phase2/val_mcc': val_mcc, 'phase2/val_acc': val_acc,
        }, step=cfg.phase1.epochs + epoch)

        if val_mcc > best_mcc:
            best_mcc = val_mcc
            best_thresh = opt_thresh
            patience_counter = 0
            if not ctx.is_distributed or ctx.local_rank == 0:
                if use_dora and hasattr(_raw(ctx.model), 'backbone') and \
                        hasattr(_raw(ctx.model).backbone, 'save_pretrained'):
                    _raw(ctx.model).backbone.save_pretrained(
                        ctx.save_dir / f"dora_adapter_phase2_ep{epoch}")
                _save_heads(ctx.model, ctx.ckpt_mgr, phase=2, epoch=epoch,
                            best_mcc=best_mcc, tag=f"phase2_ep{epoch:03d}_mcc{best_mcc:.4f}", use_dora=use_dora,
                            optimal_threshold=opt_thresh)
            logger.info(f"  ✅ New best MCC: {best_mcc:.4f} (saved + uploading to W&B/HF)")
        else:
            patience_counter += 1
            logger.info(f"  No improvement {patience_counter}/{cfg.phase2.early_stopping_patience}")
            if patience_counter >= cfg.phase2.early_stopping_patience:
                logger.info(f"  Early stopping at epoch {epoch+1}")
                break

    return best_mcc, best_thresh


# ─────────────────────────────────────────────────────────────────────────────
# Phase 3: Reward-Aware Fine-Tune
# ─────────────────────────────────────────────────────────────────────────────

def run_phase3(cfg: TrainConfig, ctx: _Ctx, incoming_best_mcc: float) -> tuple[float, float]:
    """Reward-aware fine-tune with NATIXRewardLoss curriculum. Returns (best_val_mcc, optimal_threshold)."""
    # Conformal Prediction Calibration after Phase 2
    logger.info("=== Conformal Prediction Calibration ===")
    try:
        from src.calibration.torchcp_calibrator import TorchCPCalibrator
        calibrator = TorchCPCalibrator(ctx.model, ctx.val_loader, alpha=0.10)
        calibrator.fit()
        logger.info("  Conformal calibration complete (90% certified coverage)")
    except Exception as e:
        logger.warning(f"  Calibration skipped ({type(e).__name__}): {e}")

    logger.info(f"=== Phase 3: Reward-Aware ({cfg.phase3.epochs} epochs, lr={cfg.phase3.lr}) ===")

    criterion = NATIXRewardLoss(mcc_weight=0.50, snra_weight=0.35,
                                calibration_weight=0.15, pos_rate=0.15)
    optimizer = AdamW(
        [p for p in ctx.model.parameters() if p.requires_grad],
        lr=cfg.phase3.lr, weight_decay=cfg.phase3.weight_decay,
    )
    optimizer = _wrap_sam_lookahead(optimizer, ctx.model, cfg)

    best_mcc = incoming_best_mcc
    best_thresh = 0.5
    patience_counter = 0

    for epoch in range(cfg.phase3.epochs):
        criterion.set_curriculum(epoch, cfg.phase3.epochs)
        loss, train_mcc = train_one_epoch(
            ctx.model, ctx.train_loader, criterion, optimizer, ctx.device,
            gmixout=None, ema=ctx.ema, swa_helper=None, epoch=epoch,
            dtype=ctx.dtype, scaler=ctx.scaler, warm_restarts=None,
            tracker=ctx.tracker, phase="phase3", gpu_aug=ctx.gpu_aug,
            global_step_offset=(cfg.phase1.epochs + cfg.phase2.epochs) * len(ctx.train_loader),
        )

        val_results = validate_with_tta(ctx.model, ctx.val_loader, ctx.device,
                                        tta=ctx.tta if cfg.opt.use_tta else None,
                                        ema=ctx.ema, swa_helper=None)
        val_mcc, val_acc = val_results['mcc'], val_results['accuracy']
        opt_thresh = val_results.get('optimal_threshold', 0.5)

        logger.info(f"[P3] Epoch {epoch+1}/{cfg.phase3.epochs} — "
                    f"loss={loss:.4f} train_mcc={train_mcc:.4f} "
                    f"val_mcc={val_mcc:.4f} val_acc={val_acc:.4f}")

        log_epoch(ctx.tracker, {
            'phase3/train_loss': loss, 'phase3/train_mcc': train_mcc,
            'phase3/val_mcc': val_mcc, 'phase3/val_acc': val_acc,
        }, step=cfg.phase1.epochs + cfg.phase2.epochs + epoch)

        if val_mcc > best_mcc:
            best_mcc = val_mcc
            best_thresh = opt_thresh
            patience_counter = 0
            if not ctx.is_distributed or ctx.local_rank == 0:
                _save_heads(ctx.model, ctx.ckpt_mgr, phase=3, epoch=epoch,
                            best_mcc=best_mcc, tag=f"phase3_ep{epoch:03d}_mcc{best_mcc:.4f}",
                            use_dora=cfg.phase2.use_dora,
                            optimal_threshold=opt_thresh)
            logger.info(f"  ✅ New best MCC: {best_mcc:.4f} (saved + uploading to W&B/HF)")
        else:
            patience_counter += 1
            if patience_counter >= cfg.phase3.early_stopping_patience:
                logger.info(f"  Early stopping at epoch {epoch+1}")
                break

    return best_mcc, best_thresh


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(cfg: TrainConfig) -> None:
    ctx = setup(cfg)

    best_mcc, best_thresh = run_phase1(cfg, ctx)
    p2_mcc, p2_thresh = run_phase2(cfg, ctx, best_mcc)
    if p2_mcc > best_mcc:
        best_mcc, best_thresh = p2_mcc, p2_thresh
    p3_mcc, p3_thresh = run_phase3(cfg, ctx, best_mcc)
    if p3_mcc > best_mcc:
        best_mcc, best_thresh = p3_mcc, p3_thresh

    # Final save
    if not ctx.is_distributed or ctx.local_rank == 0:
        _save_heads(ctx.model, ctx.ckpt_mgr, phase=0, epoch=0,
                    best_mcc=best_mcc, tag='final', use_dora=cfg.phase2.use_dora,
                    optimal_threshold=best_thresh)
        logger.info(f"Final checkpoint saved → {ctx.save_dir}")

    # Model Soup (greedy weight-average of Phase 2 + Phase 3 best checkpoints)
    if cfg.opt.use_model_soup and ctx.model_soup and (not ctx.is_distributed or ctx.local_rank == 0):
        logger.info("Creating Greedy Model Soup from best checkpoints...")
        try:
            from safetensors.torch import load_file
            soup_paths = (
                sorted(ctx.save_dir.glob("cradiov4_phase2_ep*.safetensors")) +
                sorted(ctx.save_dir.glob("cradiov4_phase3_ep*.safetensors"))
            )
            if len(soup_paths) >= 2:
                ckpt_states = [load_file(p) for p in soup_paths]

                # Use full val set for greedy soup (not DistributedSampler's 50%)
                from torch.utils.data import DataLoader
                _soup_val = DataLoader(
                    ctx.val_loader.dataset,
                    batch_size=cfg.data.batch_size * 2,
                    shuffle=False, num_workers=cfg.data.num_workers,
                )

                def _val_fn(model):
                    return validate_with_tta(model, _soup_val, ctx.device)['mcc']

                included = ctx.model_soup.greedy_soup(
                    _raw(ctx.model), ckpt_states, _val_fn,
                )
                soup_state = _raw(ctx.model).state_dict()
                ctx.ckpt_mgr.save_safetensors(
                    {k: v for k, v in soup_state.items() if any(
                        k.startswith(p) for p in ('global_head.', 'spatial_reduce.',
                                                   'classifier.', 'spatial_proj.', 'backbone.'))},
                    {'epoch': 'soup', 'mcc': str(best_mcc)}, tag='soup',
                )
                logger.info(f"Greedy Model Soup: kept {len(included)}/{len(ckpt_states)} checkpoints")
            else:
                logger.warning("Not enough checkpoints for Model Soup (<2), skipping")
        except Exception as e:
            logger.error(f"Model Soup failed: {e}")

    # Wait for async HF Hub uploads
    if not ctx.is_distributed or ctx.local_rank == 0:
        if ctx.ckpt_mgr.hf_repo:
            ctx.ckpt_mgr.wait_for_uploads(timeout=120.0)
            logger.info(f"All uploads done → https://huggingface.co/{ctx.ckpt_mgr.hf_repo}")

    finish_logging(ctx.tracker)
    logger.info(f"Training complete. Best MCC: {best_mcc:.4f} | Checkpoints: {ctx.save_dir}")


if __name__ == "__main__":
    import argparse
    import simple_parsing
    import yaml as _yaml
    from training.config import (
        DataConfig, Phase1Config, Phase2Config, Phase3Config, OptConfig, LogConfig,
    )

    # ── Step 1: pull --config_path out before simple_parsing sees argv ────────
    # simple_parsing does not natively support --config_path, so we pre-parse it
    # with a lightweight argparse parser and hand the remaining args to the main
    # parser (remaining args act as CLI overrides on top of YAML defaults).
    _pre = argparse.ArgumentParser(add_help=False)
    _pre.add_argument("--config_path", type=str, default=None)
    _pre_args, _remaining = _pre.parse_known_args()

    # ── Step 2: YAML → flat CLI args (prepended; CLI args override on top) ──────
    # Compatible with any simple_parsing version — no default= parameter needed.
    # Priority: dataclass defaults < YAML values < CLI overrides (last arg wins).
    _yaml_args: list = []
    if _pre_args.config_path:
        with open(_pre_args.config_path) as _f:
            _d = _yaml.safe_load(_f) or {}
        _SECTIONS = ("data", "phase1", "phase2", "phase3", "opt", "log")
        for _sec, _vals in _d.items():
            if isinstance(_vals, dict) and _sec in _SECTIONS:
                for _k, _v in _vals.items():
                    if _v is not None:
                        # bool → 'true'/'false' so simple_parsing accepts it
                        _sv = str(_v).lower() if isinstance(_v, bool) else str(_v)
                        _yaml_args.extend([f"--{_sec}.{_k}", _sv])
            elif _sec in ("seed", "resume") and _vals is not None:
                _yaml_args.extend([f"--{_sec}", str(_vals)])

    # ── Step 3: build parser with explicit dotted prefixes ────────────────────
    # prefix="data."   → --data.root, --data.batch_size  (consistent, no conflicts)
    # prefix="phase1." → --phase1.epochs, --phase1.lr
    # prefix="log."    → --log.save_dir, --log.wandb_project, --log.hf_repo
    _parser = simple_parsing.ArgumentParser(description="CRADIOv4-H Training 2026")
    _parser.add_argument("--seed",   type=int, default=42)
    _parser.add_argument("--resume", type=str, default=None)
    _parser.add_arguments(DataConfig,   dest="data",   prefix="data.")
    _parser.add_arguments(Phase1Config, dest="phase1", prefix="phase1.")
    _parser.add_arguments(Phase2Config, dest="phase2", prefix="phase2.")
    _parser.add_arguments(Phase3Config, dest="phase3", prefix="phase3.")
    _parser.add_arguments(OptConfig,    dest="opt",    prefix="opt.")
    _parser.add_arguments(LogConfig,    dest="log",    prefix="log.")

    # YAML args first (base), CLI args last (override)
    _args = _parser.parse_args(_yaml_args + _remaining)
    _cfg = TrainConfig(
        data=_args.data,
        phase1=_args.phase1,
        phase2=_args.phase2,
        phase3=_args.phase3,
        opt=_args.opt,
        log=_args.log,
        seed=_args.seed,
        resume=_args.resume,
    )
    main(_cfg)
