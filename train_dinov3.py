"""
Train DINOv3-ViT-L for Roadwork Detection — LP-FT + GMixout + NATIXRewardLoss

3-Phase training:
    Phase 1: Linear Probe (freeze backbone, converge head) — 10 epochs, LR=1e-3
    Phase 2: Full Fine-Tune + GMixout — 20 epochs, LR=1e-5, cosine annealing
    Phase 3: Reward-Aware Fine-Tune — 5 epochs, LR=1e-6, NATIXRewardLoss

Usage:
    python -m training.classifiers.train_dinov3 \
        --data-root data/natix/ \
        --save-dir runs/dinov3/ \
        --batch-size 32 \
        --img-size 384
"""

import argparse
import os
import time
from pathlib import Path

import torch
torch.set_float32_matmul_precision('high')  # R-C3: Recover 20-30% Tensor Core throughput

import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import matthews_corrcoef
from loguru import logger

from src.utils.reproducibility.seed import set_seed  # [NM2]
from models_2026.classifiers.dinov3_classifier import DINOv3Classifier
from training.mcc_loss import HybridMCCBCELoss, MCCLossConfig, AnyLossMCC
from training.classifiers.natix_reward_loss import NATIXRewardLoss, GMixout
from training.classifiers.dataset import create_dataloaders
from training.patches import (
    add_2026_args,
    setup_2026_training,
    wrap_optimizer_with_sam_lookahead,
    create_warm_restarts_scheduler,
    validate_with_tta,
    log_batch,
    log_epoch,
    log_summary,
    finish_logging
)


def train_one_epoch(model, loader, criterion, optimizer, device, gmixout=None, ema=None,
                   swa_helper=None, epoch=None, dtype=torch.float32, scaler=None,
                   warm_restarts=None, tracker=None, phase="train", gpu_aug=None):
    """Train for one epoch with 2026 optimizations including SAM support."""
    from torch.amp import autocast
    from training.optimizations_2026.sam import SAM

    model.train()
    total_loss = 0
    all_preds, all_labels = [], []
    global_step = epoch * len(loader) if epoch is not None else 0

    # Check if optimizer is SAM (requires closure) — unwrap Lookahead if present
    def _is_sam(opt):
        if isinstance(opt, SAM):
            return True
        if hasattr(opt, 'base_optimizer'):
            return _is_sam(opt.base_optimizer)
        return False
    is_sam = _is_sam(optimizer)

    for batch_idx, batch in enumerate(loader):
        # Handle dict batch (standard) or tuple batch (MixUp/CutMix collate returns tuple)
        if isinstance(batch, (tuple, list)):
            images, labels = batch[0].to(device), batch[1].to(device)
        else:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)

        # GPU batch augmentation: Kornia weather/color augs + ImageNet normalize.
        # DataLoader delivers raw [0,1] float32; gpu_aug handles aug + normalize on GPU.
        if gpu_aug is not None:
            with torch.no_grad():
                images = gpu_aug(images)

        if is_sam:
            # Unwrap Lookahead to get SAM directly (Lookahead wraps SAM)
            sam_opt = optimizer.base_optimizer if hasattr(optimizer, 'base_optimizer') else optimizer

            # BUG-12 FIX: Clean manual SAM — first_step / second_step only, no closure API
            # Step 1: forward-backward at current weights → perturb
            optimizer.zero_grad()
            with autocast('cuda', dtype=dtype, enabled=(dtype != torch.float32)):
                logits = model(images)
                if logits.dim() > 1 and logits.shape[-1] == 1:
                    logits = logits.squeeze(-1)
                loss = criterion(logits, labels)
            loss.backward()
            sam_opt.first_step(zero_grad=True)

            # Step 2: forward-backward at perturbed weights → restore + update
            with autocast('cuda', dtype=dtype, enabled=(dtype != torch.float32)):
                loss2 = criterion(model(images), labels)
            loss2.backward()
            sam_opt.second_step(zero_grad=True)

            # Trigger Lookahead slow-weight update if present
            if hasattr(optimizer, '_step_counter'):
                optimizer._step_counter += 1
                if optimizer._step_counter >= optimizer.k:
                    optimizer._update_slow_weights()
                    optimizer._step_counter = 0

            total_loss += loss.item()  # BUG-11 FIX: accumulate in SAM branch
        else:
            optimizer.zero_grad()
            with autocast('cuda', dtype=dtype, enabled=(dtype != torch.float32)):
                logits = model(images)
                loss = criterion(logits, labels)
            
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # GAP-C1
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # GAP-C1
                optimizer.step()

        # GMixout step
        if gmixout is not None:
            gmixout.step(model)

        # EMA update
        if ema is not None:
            ema.update(model)

        # Warm Restarts per-batch stepping
        if warm_restarts is not None and epoch is not None:
            warm_restarts.step(epoch, batch_idx)

        # BUG-11 FIX: accumulate loss in non-SAM branch
        if not is_sam:
            total_loss += loss.item()

        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).int()

        all_preds.extend(preds.cpu().numpy())
        # MixUp/CutMix returns soft one-hot labels [B, C]; convert to class indices for MCC
        label_indices = labels.argmax(dim=-1) if labels.dim() > 1 else labels
        all_labels.extend(label_indices.cpu().numpy())

        # Log batch metrics
        if batch_idx % 10 == 0:
            lr = optimizer.param_groups[0]['lr']
            logger.info(
                f"[{phase}] epoch={epoch} step={batch_idx+1}/{len(loader)} "
                f"loss={loss.item():.4f} lr={lr:.2e}"
            )
            if tracker:
                log_batch(tracker, {
                    f'{phase}/loss': loss.item(),
                    f'{phase}/lr': lr
                }, step=global_step + batch_idx)

    # Calculate MCC properly: (y_true, y_pred)
    train_mcc = matthews_corrcoef(all_labels, all_preds)
    avg_loss = total_loss / len(loader)
    return avg_loss, train_mcc


@torch.no_grad()
def validate(model, loader, device):
    """Validate and compute MCC with optimal threshold sweep.

    B5 FIX: Was using hardcoded 0.5 threshold. With 15% positive rate the optimal
    MCC threshold is typically 0.10-0.25. Now sweeps 91 thresholds like validate_with_tta.
    """
    import numpy as np
    model.eval()
    all_labels, all_probs = [], []

    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)

        logits = model(images)
        if logits.dim() > 1 and logits.shape[-1] > 1:
            probs = torch.softmax(logits, dim=-1)[:, 1]
        else:
            probs = torch.sigmoid(logits.view(-1))

        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    y_true = np.array(all_labels)
    y_prob = np.array(all_probs)

    best_mcc, best_t = -1.0, 0.5
    for t in np.linspace(0.05, 0.95, 91):
        mcc_t = matthews_corrcoef(y_true, (y_prob > t).astype(int))
        if mcc_t > best_mcc:
            best_mcc, best_t = mcc_t, t

    final_preds = (y_prob > best_t).astype(int)
    acc = float(np.mean(final_preds == y_true))
    return best_mcc, acc, all_probs, all_labels


def main(args):
    # [NM2] Set seed for reproducibility
    set_seed(42)

    # B6 FIX: DDP was imported but model was never wrapped. Add proper DDP init + wrap.
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_distributed = local_rank != -1

    if is_distributed:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    save_dir = Path(args.save_dir)
    if not is_distributed or local_rank == 0:
        save_dir.mkdir(parents=True, exist_ok=True)

    if not is_distributed or local_rank == 0:
        logger.info(f"🚀 Starting DINOv3 training with 2026 optimizations")
        logger.info(f"Device: {device}, Save dir: {save_dir}, Distributed: {is_distributed}")
        logger.info(f"Optimizations: BF16={args.use_bf16}, Compile={args.use_compile}, "
                    f"EMA={args.use_ema}, SWA={args.use_swa}, Lookahead={args.use_lookahead}, "
                    f"WarmRestarts={args.use_warm_restarts}, TTA={args.use_tta}")

    # Data
    train_loader, val_loader = create_dataloaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        img_size=args.img_size,
        num_workers=args.num_workers,
        use_synthetic=args.use_synthetic,
        validator_matched=args.validator_matched,
        use_gps_sampling=getattr(args, 'use_gps_sampling', False),
        use_heavy_aug=getattr(args, 'use_heavy_aug', False),
        use_mixup_cutmix=getattr(args, 'use_mixup_cutmix', False),
        is_distributed=is_distributed,
    )

    # Model — create BEFORE dataloaders so DDP wrap is done before DistributedSampler
    model = DINOv3Classifier(num_classes=2, pretrained=True).to(device)
    pretrained_weights = {k: v.clone() for k, v in model.state_dict().items()}

    # B6 FIX: Wrap with DDP after model.to(device), before setup_2026_training
    if is_distributed:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    # Setup 2026 optimizations (before creating optimizer)
    optimizer_placeholder = AdamW(model.parameters(), lr=1e-3)
    model, _, extras = setup_2026_training(model, args, optimizer_placeholder, device, ft_epochs=args.ft_epochs)

    # [FP8] Training via torchao (boosts throughput)
    try:
        import torchao
        torchao.float8.convert_to_float8_training(
            model,
            module_filter_fn=lambda mod, fqn: isinstance(mod, torch.nn.Linear) and "vision" not in fqn
        )
        logger.info("✓ FP8 training enabled via torchao.float8")
    except ImportError:
        pass

    # [NS3] Load checkpoint if resuming
    if getattr(args, 'resume', None):
        try:
            from safetensors.torch import load_file
            ck = load_file(args.resume)
        except ImportError:
            ck = torch.load(args.resume, map_location="cpu", weights_only=True)
        model.load_state_dict(ck)
        logger.info(f"✓ Resumed model weights from {args.resume}")

    # Extract optimization components
    dtype = extras.get('dtype', torch.float32)
    scaler = extras.get('scaler')
    ema = extras.get('ema')
    swa_helper = extras.get('swa_helper')
    tta = extras.get('tta')
    tracker = extras.get('logger')
    warm_restarts_config = extras.get('warm_restarts_config')

    # GPU batch augmentation (Kornia on GPU: aug + ImageNet normalize)
    # Created here, used inside train_one_epoch after images.to(device).
    gpu_aug = None
    if getattr(args, 'use_heavy_aug', False):
        from data.augmentation.heavy_aug_kornia import GPUBatchAugmentation
        gpu_aug = GPUBatchAugmentation(img_size=args.img_size, p=0.5).to(device)
        gpu_aug.train()
        logger.info(f"✓ GPUBatchAugmentation enabled (Kornia on {device})")

    best_mcc = -1.0
    # Global step counters — monotonically increasing across all phases for W&B batch logs
    p1_step_offset = 0
    p2_step_offset = args.lp_epochs * len(train_loader)
    p3_step_offset = p2_step_offset + args.ft_epochs * len(train_loader)

    # ─── Phase 1: Linear Probe (freeze backbone, converge head) ───
    logger.info("=== Phase 1: Linear Probe (10 epochs, LR=1e-3) ===")
    for param in model.parameters():
        param.requires_grad = False
    for param in model.classifier.parameters():
        param.requires_grad = True

    criterion = HybridMCCBCELoss(MCCLossConfig(pos_rate=0.15))
    optimizer = AdamW(model.classifier.parameters(), lr=1e-3, weight_decay=0.01)
    # ✅ CRITICAL: Apply SAM/Lookahead to REAL optimizer
    optimizer = wrap_optimizer_with_sam_lookahead(optimizer, model, args)

    # Create Warm Restarts scheduler for Phase 1 (with real optimizer)
    warm_restarts = create_warm_restarts_scheduler(optimizer, warm_restarts_config, len(train_loader))

    for epoch in range(args.lp_epochs):
        loss, train_mcc = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            gmixout=None, ema=ema, swa_helper=None, epoch=epoch,
            dtype=dtype, scaler=scaler, warm_restarts=None, tracker=tracker, phase="phase1",
            gpu_aug=gpu_aug,
        )

        # Validate with optional TTA
        val_results = validate_with_tta(model, val_loader, device, tta=tta if args.use_tta else None,
                                        ema=ema, swa_helper=None)
        val_mcc, val_acc = val_results['mcc'], val_results['accuracy']

        lr = optimizer.param_groups[0]['lr']
        logger.info(f"[LP] Epoch {epoch+1}/{args.lp_epochs} — loss={loss:.4f} train_mcc={train_mcc:.4f} "
                   f"val_mcc={val_mcc:.4f} val_acc={val_acc:.4f} lr={lr:.2e}")

        log_epoch(tracker, {
            'phase1/train_loss': loss,
            'phase1/train_mcc': train_mcc,
            'phase1/val_mcc': val_mcc,
            'phase1/val_acc': val_acc,
            'phase1/lr': lr,
        }, step=p1_step_offset // max(len(train_loader), 1) + epoch)

        if val_mcc > best_mcc:
            best_mcc = val_mcc
            # B11 FIX: Save head only during Phase 1 (not full 307M model)
            from safetensors.torch import save_file as _sf_lp
            _flat_lp: dict = {f'classifier.{k}': v for k, v in model.classifier.state_dict().items()}
            _sf_lp(_flat_lp, save_dir / f"dinov3_lp_ep{epoch}.safetensors")
            logger.info(f"✅ Phase 1 best MCC: {best_mcc:.4f} (saved classifier head)")
    
    # ─── Phase 2: Full Fine-Tune + AnyLossMCC + Schedule-Free AdamW ───
    logger.info(f"=== Phase 2: Full Fine-Tune + AnyLossMCC + Schedule-Free ({args.ft_epochs} epochs, early_stopping={args.early_stopping_patience}) ===")
    for param in model.parameters():
        param.requires_grad = True

    # 1. Apply DoRAN (stable DoRA for ViT) to backbone
    try:
        from peft import get_peft_model, LoraConfig
        
        # [NS4] Extract _orig_mod if torch.compile was used
        if hasattr(model, '_orig_mod'):
            model = model._orig_mod
            
        dora_cfg = LoraConfig(
            use_dora=True, 
            r=16, 
            lora_alpha=32,
            target_modules=["qkv", "proj", "fc1", "fc2"],
            task_type="FEATURE_EXTRACTION",
            layers_to_transform=list(range(16, 24)),  # last 8 of 24 blocks only
        )
        model = get_peft_model(model, dora_cfg)
        logger.info("✅ DoRAN applied to backbone")
    except ImportError:
        logger.info("PeFT not installed, skipping DoRAN")

    # AnyLoss MCC: maximise MCC directly in Phase 2
    criterion = AnyLossMCC()
    optimizer = AdamW(model.parameters(), lr=1e-5, weight_decay=0.05)
    # ✅ CRITICAL: Apply SAM/Lookahead to REAL optimizer
    optimizer = wrap_optimizer_with_sam_lookahead(optimizer, model, args)

    # Create Warm Restarts scheduler for Phase 2 (with real optimizer)
    warm_restarts = create_warm_restarts_scheduler(optimizer, warm_restarts_config, len(train_loader))

    # Use cosine annealing if Warm Restarts not enabled
    if not args.use_warm_restarts:
        scheduler = CosineAnnealingLR(optimizer, T_max=args.ft_epochs)
    else:
        scheduler = None  # Warm Restarts handles LR per-batch

    # [NC4] Initialize GMixout AFTER DoRA so it captures the LoRA parameter names
    gmixout = GMixout(model, pretrained_weights, masking_rate=0.5, ema_decay=0.999)

    # Schedule-Free AdamW — no LR scheduler needed; warmup is built-in
    from schedulefree import AdamWScheduleFree
    
    # [LLRD] Layer-wise LR Decay (0.85/layer) for backbone
    base_lr = 1e-5
    lr_decay = 0.85
    param_groups = []
    
    # DINOv3-L has 24 blocks
    for name, param in model.backbone.named_parameters():
        if not param.requires_grad:
            continue

        # BUG-16 FIX: DoRA lora_A/lora_B/lora_magnitude_vector must train at head LR
        if any(k in name for k in ('lora_A', 'lora_B', 'lora_magnitude_vector', 'lora_embedding')):
            param_groups.append({'params': [param], 'lr': 1e-4})
            continue
        
        # Determine layer index
        layer_idx = 0
        if 'blocks.' in name:
            try:
                layer_idx = int(name.split('blocks.')[1].split('.')[0]) + 1
            except ValueError:
                pass
                
        # LLRD: 0.85 per layer from top (24) to bottom (1)
        lr_scale = lr_decay ** (24 - layer_idx)
        param_groups.append({"params": [param], "lr": base_lr * lr_scale})
        
    # Add head
    param_groups.append({'params': model.classifier.parameters(), 'lr': 1e-4})
    
    optimizer = AdamWScheduleFree(
        param_groups,
        warmup_steps=len(train_loader) * 2,
        weight_decay=0.05,
    )
    
    # MINOR-1 FIX: AdamWScheduleFree is incompatible with SAM/Lookahead — skip wrapping
    # wrap_optimizer_with_sam_lookahead has a guard for this, but we skip the call entirely
    # to avoid any risk of corrupting the Schedule-Free internal EMA state.

    # No scheduler — Schedule-Free AdamW handles its own warmup/annealing
    warm_restarts = None
    scheduler = None

    patience_counter = 0
    for epoch in range(args.ft_epochs):
        optimizer.train()   # ← Required: puts Schedule-Free AdamW into train mode
        loss, train_mcc = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            gmixout=gmixout, ema=ema, swa_helper=swa_helper, epoch=epoch,
            dtype=dtype, scaler=scaler, warm_restarts=warm_restarts, tracker=tracker, phase="phase2",
            gpu_aug=gpu_aug,
        )

        # Update SWA (starts at epoch 30)
        if swa_helper is not None:
            swa_helper.update_on_epoch_end(model, optimizer, epoch)

        # Validate with EMA/SWA and optional TTA
        optimizer.eval()    # ← Required: puts Schedule-Free AdamW into eval mode before val
        
        # [MISS-4] Update BatchNorm statistics before SWA validation
        if swa_helper is not None and swa_helper.is_active(epoch):
            from torch.optim.swa_utils import update_bn
            update_bn(train_loader, swa_helper.averaged_model, device=device)
            
        val_results = validate_with_tta(model, val_loader, device, tta=tta if args.use_tta else None,
                                        ema=ema, swa_helper=swa_helper)
        val_mcc, val_acc = val_results['mcc'], val_results['accuracy']

        lr = optimizer.param_groups[0]['lr']
        logger.info(f"[FT] Epoch {epoch+1}/{args.ft_epochs} — loss={loss:.4f} train_mcc={train_mcc:.4f} "
                   f"val_mcc={val_mcc:.4f} val_acc={val_acc:.4f} lr={lr:.2e}")

        # Global step continues from Phase 1
        global_step = (args.lp_epochs + epoch) * len(train_loader)
        log_epoch(tracker, {
            'phase2/train_loss': loss,
            'phase2/train_mcc': train_mcc,
            'phase2/val_mcc': val_mcc,
            'phase2/val_acc': val_acc,
            'phase2/lr': lr,
        }, step=global_step)

        if val_mcc > best_mcc:
            best_mcc = val_mcc
            patience_counter = 0
            # Save DoRA adapter (PEFT) separately
            if hasattr(model, 'backbone') and hasattr(model.backbone, 'save_pretrained'):
                model.backbone.save_pretrained(save_dir / f"dora_adapter_phase2_ep{epoch}")
            # Save flat classifier head as safetensors
            from safetensors.torch import save_file as _sf_ft
            _flat_ft: dict = {f'classifier.{k}': v for k, v in model.classifier.state_dict().items()}
            _sf_ft(_flat_ft, save_dir / "dinov3_ft_best.safetensors")
            # B4 FIX: Also save full model as .pth so Model Soup can average Phase 2 + Phase 3
            torch.save({'model': model.state_dict(), 'mcc': best_mcc}, save_dir / "dinov3_ft_best.pth")
            logger.info(f"✅ New best MCC: {best_mcc:.4f} (saved to dinov3_ft_best.safetensors + .pth)")
        else:
            patience_counter += 1
            logger.info(f"⚠️  No improvement for {patience_counter} epochs (patience={args.early_stopping_patience})")

        if patience_counter >= args.early_stopping_patience:
            logger.info(f"🛑 Early stopping triggered at epoch {epoch+1}")
            break
    
    # ─── Phase 3: Reward-Aware Fine-Tune ───
    logger.info("=== Phase 3: Reward-Aware (5 epochs, LR=1e-6, NATIXRewardLoss) ===")
    criterion = NATIXRewardLoss(mcc_weight=0.50, snra_weight=0.35, calibration_weight=0.15, pos_rate=0.15)
    optimizer = AdamW(model.parameters(), lr=1e-6, weight_decay=0.05)
    # ✅ CRITICAL: Apply SAM/Lookahead to REAL optimizer
    optimizer = wrap_optimizer_with_sam_lookahead(optimizer, model, args)

    # Phase 3: No Warm Restarts (short phase, fixed LR)
    warm_restarts = None

    for epoch in range(args.reward_epochs):
        criterion.set_curriculum(epoch, args.reward_epochs)
        loss, train_mcc = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            gmixout=None, ema=ema, swa_helper=None, epoch=epoch,
            dtype=dtype, scaler=scaler, warm_restarts=None, tracker=tracker, phase="phase3",
            gpu_aug=gpu_aug,
        )

        # Validate with EMA and optional TTA
        val_results = validate_with_tta(model, val_loader, device, tta=tta if args.use_tta else None,
                                        ema=ema, swa_helper=None)
        val_mcc, val_acc = val_results['mcc'], val_results['accuracy']

        logger.info(f"[RW] Epoch {epoch+1}/{args.reward_epochs} — loss={loss:.4f} train_mcc={train_mcc:.4f} "
                   f"val_mcc={val_mcc:.4f} val_acc={val_acc:.4f}")

        lr = optimizer.param_groups[0]['lr']
        # Global step continues from Phase 1 + Phase 2
        global_step = (args.lp_epochs + args.ft_epochs + epoch) * len(train_loader)
        log_epoch(tracker, {
            'phase3/train_loss': loss,
            'phase3/train_mcc': train_mcc,
            'phase3/val_mcc': val_mcc,
            'phase3/val_acc': val_acc,
            'phase3/lr': lr,
        }, step=global_step)

        if val_mcc > best_mcc:
            best_mcc = val_mcc
            checkpoint = {
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'epoch': epoch,
                'mcc': best_mcc
            }
            if ema: checkpoint['ema'] = ema.state_dict()
            torch.save(checkpoint, save_dir / "dinov3_reward_best.pth")

    # Save final model
    final_checkpoint = {
        'model': model.state_dict(),
        'best_mcc': best_mcc
    }
    if ema: final_checkpoint['ema'] = ema.state_dict()
    if swa_helper: final_checkpoint['swa'] = swa_helper.state_dict()
    torch.save(final_checkpoint, save_dir / "dinov3_final.pth")

    # ✅ FIX: Apply Model Soup if enabled
    model_soup = extras.get('model_soup')
    if args.use_model_soup and model_soup:
        logger.info("🍲 Creating Model Soup from best checkpoints...")
        try:
            # BUG-15 FIX: Only soup Phase 2 + Phase 3 full-model checkpoints (.pth).
            # Phase 1 saves only the classifier head (incompatible schema with Phase 2/3
            # which save the full model state_dict including DoRA adapter layers).
            soup_checkpoints = []
            for ckpt_name in ["dinov3_ft_best.pth", "dinov3_reward_best.pth"]:
                ckpt_path = save_dir / ckpt_name
                if ckpt_path.exists():
                    ckpt = torch.load(ckpt_path, map_location='cpu')
                    # Use EMA weights if available, otherwise model weights
                    state_dict = ckpt.get('ema', ckpt.get('model', ckpt))
                    soup_checkpoints.append(state_dict)

            if len(soup_checkpoints) >= 2:
                # Verify key schemas match before averaging
                keys_0 = set(soup_checkpoints[0].keys())
                keys_1 = set(soup_checkpoints[1].keys())
                if keys_0 != keys_1:
                    logger.warning(f"Model Soup: key mismatch between checkpoints ({len(keys_0)} vs {len(keys_1)} keys). Skipping soup.")
                else:
                    soup_state = {}
                    for key in keys_0:
                        soup_state[key] = sum(ckpt[key] for ckpt in soup_checkpoints) / len(soup_checkpoints)

                    soup_checkpoint = {
                        'model': soup_state,
                        'method': 'uniform_soup',
                        'num_models': len(soup_checkpoints),
                        'best_mcc': best_mcc
                    }
                    torch.save(soup_checkpoint, save_dir / "dinov3_soup.pth")
                    logger.info(f"✅ Model Soup created from {len(soup_checkpoints)} checkpoints")
            else:
                logger.warning("Model Soup needs at least 2 Phase 2/3 checkpoints, skipping")
        except Exception as e:
            logger.error(f"Model Soup failed: {e}")

    log_summary(tracker, {'best_mcc': best_mcc, 'model': 'DINOv3'})
    finish_logging(tracker)

    logger.info(f"✅ Training complete. Best MCC: {best_mcc:.4f}")
    logger.info(f"📁 Checkpoints saved in: {save_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DINOv3 for roadwork detection (2026 SOTA)")
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--save-dir", type=str, default="runs/dinov3")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--img-size", type=int, default=384)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lp-epochs", type=int, default=10)
    parser.add_argument("--ft-epochs", type=int, default=50, help="Full FT epochs (default 50 for competitive performance)")
    parser.add_argument("--reward-epochs", type=int, default=5)
    parser.add_argument("--early-stopping-patience", type=int, default=10, help="Early stopping patience for FT phase")
    parser.add_argument("--use-synthetic", action="store_true", default=True)
    parser.add_argument("--validator-matched", action="store_true", default=False)

    # Add 2026 optimization arguments
    parser = add_2026_args(parser)

    args = parser.parse_args()
    main(args)
