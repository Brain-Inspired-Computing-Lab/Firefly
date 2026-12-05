#!/usr/bin/env python3
"""Unified training script for Firefly on biomedical time-series benchmarks.

Supports PTB (2-class ECG), ADFTD (3-class EEG), and PTB-XL (5-class ECG) under
subject-independent splits. Best checkpoints and early stopping are driven strictly
by validation metrics; the test split is evaluated once using the selected best
validation checkpoint.

Examples:
    python train.py --dataset ptb --size tiny
    python train.py --dataset adftd --size tiny --class_weight 0.90,1.41,0.69
    python train.py --dataset ptbxl --size tiny --V_th 1.25
    python train.py --dataset ptb --size tiny --neuron scan --seed 42
"""

import argparse
import os
import random
import time
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from data.loaders import DATASET_DEFAULTS, get_dataloaders
from firefly import (
    MODEL_CONFIGS,
    Firefly,
    freeze_apot,
    print_banner,
    verify_ac_invariant,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: str,
    lambda_rate: float,
) -> tuple:
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    rate_sum, num_batches = 0.0, 0

    for data, target in loader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        logits, rate = model(data, return_rate=True)
        loss = criterion(logits, target) + lambda_rate * rate
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        correct += logits.argmax(dim=1).eq(target).sum().item()
        total += target.size(0)
        rate_sum += float(rate.detach())
        num_batches += 1

    return (
        total_loss / max(1, len(loader)),
        100.0 * correct / max(1, total),
        rate_sum / max(1, num_batches),
    )


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: str,
    num_classes: int,
) -> Dict:
    model.eval()
    total_loss = 0.0
    preds, targets, probs = [], [], []
    rate_sum, num_batches = 0.0, 0

    for data, target in loader:
        data, target = data.to(device), target.to(device)
        logits, rate = model(data, return_rate=True)
        total_loss += criterion(logits, target).item()
        p = torch.softmax(logits, dim=1)
        preds.extend(logits.argmax(dim=1).cpu().numpy())
        targets.extend(target.cpu().numpy())
        probs.append(p.cpu().numpy())
        rate_sum += float(rate)
        num_batches += 1

    preds_arr = np.asarray(preds)
    targets_arr = np.asarray(targets)
    probs_arr = np.concatenate(probs, axis=0)
    labels = list(range(num_classes))

    acc = 100.0 * float((preds_arr == targets_arr).mean())
    try:
        if num_classes == 2:
            auc = roc_auc_score(targets_arr, probs_arr[:, 1]) * 100.0
        else:
            auc = (
                roc_auc_score(
                    targets_arr,
                    probs_arr,
                    multi_class="ovr",
                    average="macro",
                    labels=labels,
                )
                * 100.0
            )
    except ValueError:
        auc = 50.0

    macro_prec = (
        precision_score(
            targets_arr, preds_arr, labels=labels, average="macro", zero_division=0
        )
        * 100.0
    )
    macro_rec = (
        recall_score(
            targets_arr, preds_arr, labels=labels, average="macro", zero_division=0
        )
        * 100.0
    )
    macro_f1 = (
        f1_score(
            targets_arr, preds_arr, labels=labels, average="macro", zero_division=0
        )
        * 100.0
    )
    bal_acc = balanced_accuracy_score(targets_arr, preds_arr) * 100.0
    per_class = (
        recall_score(
            targets_arr, preds_arr, labels=labels, average=None, zero_division=0
        )
        * 100.0
    )

    return {
        "loss": total_loss / max(1, len(loader)),
        "acc": acc,
        "auc": auc,
        "macro_prec": macro_prec,
        "macro_rec": macro_rec,
        "macro_f1": macro_f1,
        "bal_acc": bal_acc,
        "per_class": per_class,
        "rate": rate_sum / max(1, num_batches),
    }


def _selection_score(metrics: Dict, select_by: str) -> float:
    if select_by == "val_acc":
        return metrics["acc"]
    if select_by == "val_auc":
        return metrics["auc"]
    if select_by == "val_f1":
        return metrics["macro_f1"]
    if select_by == "val_loss":
        return -metrics["loss"]
    raise ValueError(f"Unsupported select_by criterion: {select_by!r}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Train Firefly (Multiplier-Free Spiking State-Space Model)"
    )
    ap.add_argument(
        "--dataset",
        type=str,
        default="ptb",
        choices=list(DATASET_DEFAULTS),
        help="Benchmark dataset (default: ptb)",
    )
    ap.add_argument(
        "--data_path",
        type=str,
        default=None,
        help="Path to dataset root containing Feature/ and Label/label.npy "
        "(defaults to ./data/<DATASET>)",
    )
    ap.add_argument(
        "--size",
        type=str,
        default="tiny",
        choices=list(MODEL_CONFIGS),
        help="Model size preset: tiny (4L-64D), medium (4L-256D), large (8L-512D)",
    )
    ap.add_argument(
        "--neuron",
        type=str,
        default="sj",
        choices=["sj", "scan"],
        help="Activation LIF neuron: 'sj' (SpikingJelly) or 'scan' (pure-PyTorch parallel scan)",
    )
    ap.add_argument(
        "--norm",
        type=str,
        default="bn",
        choices=["bn", "tdbn"],
        help="Pre-spike normalization: 'bn' or 'tdbn' (threshold-dependent BN)",
    )
    ap.add_argument("--tdbn_alpha", type=float, default=1.0)
    ap.add_argument(
        "--reset_mode",
        type=str,
        default="soft",
        choices=["soft", "hard"],
        help="Reset mode for the gated SSM scan (and ScanLIF)",
    )
    ap.add_argument("--alpha_init", type=float, default=0.9)
    ap.add_argument("--reset_iters", type=int, default=2, help="Fixed-point reset passes K")
    ap.add_argument(
        "--V_th",
        type=float,
        default=None,
        help="LIF firing threshold (defaults to 1.0 for PTB/ADFTD, 1.25 for PTB-XL)",
    )
    ap.add_argument(
        "--lambda_rate",
        type=float,
        default=1e-3,
        help="Firing-rate regularization weight",
    )
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument(
        "--class_weight",
        type=str,
        default=None,
        help="Optional comma-separated CrossEntropy class weights (e.g., 0.90,1.41,0.69 for ADFTD)",
    )
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument(
        "--select_by",
        type=str,
        default="val_acc",
        choices=["val_acc", "val_auc", "val_f1", "val_loss"],
        help="Validation metric used for best-checkpoint saving and early stopping (default: val_acc)",
    )
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--save_dir", type=str, default="./checkpoints")
    ap.add_argument("--seed", type=int, default=None, help="Random seed")
    ap.add_argument(
        "--eval_apot",
        action="store_true",
        help="After training, also evaluate training-free 2-term APoT Mul-Free Firefly on test set",
    )
    ap.add_argument(
        "--no_banner",
        action="store_true",
        help="Suppress the Firefly ASCII CLI banner",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    if not args.no_banner:
        print_banner()

    if args.epochs < 1:
        raise ValueError(f"--epochs must be >= 1, got {args.epochs}")

    if args.seed is not None:
        set_seed(args.seed)

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available; falling back to CPU.")
        device = "cpu"

    meta = DATASET_DEFAULTS[args.dataset]
    data_path = args.data_path or meta["default_path"]
    v_th = args.V_th if args.V_th is not None else meta["default_V_th"]

    cfg = MODEL_CONFIGS[args.size]
    d_model, d_inner, n_layers = cfg["d_model"], cfg["d_inner"], cfg["n_layers"]

    print(
        f"{'=' * 70}\n"
        f" Firefly | dataset={args.dataset.upper()} | size={args.size} "
        f"({n_layers}L-{d_model}D-{d_inner}inner)\n"
        f" neuron={args.neuron} | norm={args.norm} | reset={args.reset_mode} "
        f"| K={args.reset_iters} | V_th={v_th} | select_by={args.select_by}\n"
        f"{'=' * 70}"
    )
    print(f"Device: {device} | Data: {data_path}")

    train_loader, val_loader, test_loader, info = get_dataloaders(
        args.dataset,
        root_path=data_path,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    num_classes = info["num_classes"]
    class_names = info["class_names"]
    print(
        f"Dataset: {info['num_channels']}ch, L={info['seq_len']}, {num_classes} classes | "
        f"Train/Val/Test: {info['train_size']}/{info['val_size']}/{info['test_size']}"
    )

    model = Firefly(
        input_dim=info["num_channels"],
        num_classes=num_classes,
        d_model=d_model,
        d_inner=d_inner,
        n_layers=n_layers,
        V_th=v_th,
        reset_iters=args.reset_iters,
        neuron_type=args.neuron,
        norm_type=args.norm,
        tdbn_alpha=args.tdbn_alpha,
        reset_mode=args.reset_mode,
        alpha_init=args.alpha_init,
        dropout=args.dropout,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_params:,}")

    sample_x, _ = next(iter(val_loader))
    ac_ok, viol = verify_ac_invariant(model, sample_x.to(device))
    if not ac_ok:
        raise RuntimeError(f"AC-invariant violation detected: {viol[:5]}")
    print(
        f"[AC-invariant] Verified: all {n_layers * 3} heavy weight layers consume binary {{0, 1}}."
    )

    cw: Optional[torch.Tensor] = None
    if args.class_weight:
        weights = [float(x) for x in args.class_weight.split(",")]
        if len(weights) != num_classes:
            raise ValueError(
                f"--class_weight expects {num_classes} values for {args.dataset}, got {len(weights)}"
            )
        cw = torch.tensor(weights, device=device)
    criterion = nn.CrossEntropyLoss(weight=cw)
    optimizer = optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    os.makedirs(args.save_dir, exist_ok=True)
    seed_tag = f"_seed{args.seed}" if args.seed is not None else ""
    save_path = os.path.join(
        args.save_dir,
        f"firefly_{args.dataset}_{args.size}_{args.neuron}_{args.reset_mode}_{args.norm}{seed_tag}_best.pt",
    )

    best_score = -float("inf")
    best_epoch = 0
    best_val: Optional[Dict] = None
    no_improve = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc, tr_rate = train_epoch(
            model, train_loader, criterion, optimizer, device, args.lambda_rate
        )
        vm = evaluate(model, val_loader, criterion, device, num_classes)
        dt = time.time() - t0

        score = _selection_score(vm, args.select_by)
        improved = score > best_score
        if improved:
            best_score = score
            best_epoch = epoch
            best_val = vm
            no_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "dataset": args.dataset,
                    "select_by": args.select_by,
                    "model_state_dict": model.state_dict(),
                    "val_metrics": {
                        k: v.tolist() if isinstance(v, np.ndarray) else v
                        for k, v in vm.items()
                    },
                    "config": {
                        "input_dim": info["num_channels"],
                        "num_classes": num_classes,
                        "d_model": d_model,
                        "d_inner": d_inner,
                        "n_layers": n_layers,
                        "V_th": v_th,
                        "reset_iters": args.reset_iters,
                        "neuron_type": args.neuron,
                        "norm_type": args.norm,
                        "tdbn_alpha": args.tdbn_alpha,
                        "reset_mode": args.reset_mode,
                        "alpha_init": args.alpha_init,
                        "dropout": args.dropout,
                    },
                },
                save_path,
            )
        else:
            no_improve += 1

        print(
            f"Epoch {epoch:3d}/{args.epochs} ({dt:.1f}s) | "
            f"train: loss={tr_loss:.4f} acc={tr_acc:.2f}% rate={tr_rate:.3f} | "
            f"val: loss={vm['loss']:.4f} acc={vm['acc']:.2f}% auc={vm['auc']:.2f}% "
            f"f1={vm['macro_f1']:.2f}% rate={vm['rate']:.3f}"
            f"{'  <- best(val)' if improved else ''}"
        )

        if no_improve >= args.patience:
            print(
                f"Early stopping at epoch {epoch} "
                f"(no {args.select_by} improvement for {args.patience} epochs; "
                f"best @ epoch {best_epoch})."
            )
            break
        scheduler.step()

    # Load best validation checkpoint and evaluate once on the held-out test set
    ckpt = torch.load(save_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    tm = evaluate(model, test_loader, criterion, device, num_classes)

    # Measure per-group firing-rate breakdown on test set
    model.eval()
    fb_sum: Dict[str, float] = {}
    num_batches = 0
    with torch.no_grad():
        for bi, (data, _) in enumerate(test_loader):
            fb = model.firing_breakdown(data.to(device))
            for k, v in fb.items():
                fb_sum[k] = fb_sum.get(k, 0.0) + v
            num_batches += 1
            if bi >= 9:
                break
    fb_mean = {k: v / max(1, num_batches) for k, v in fb_sum.items()}
    overall_rate = sum(fb_mean.values()) / max(1, len(fb_mean))

    pc = tm["per_class"]
    pc_str = "  ".join(
        f"{class_names[i] if i < len(class_names) else i}={pc[i]:.1f}%"
        for i in range(num_classes)
    )

    print(f"\n{'=' * 70}")
    print(f" FIREFLY TEST RESULT ({args.dataset.upper()} | best val @ epoch {best_epoch})")
    print(
        f"   Val  : acc={best_val['acc']:.2f}%  auc={best_val['auc']:.2f}%  "
        f"f1={best_val['macro_f1']:.2f}%  loss={best_val['loss']:.4f}"
    )
    print(
        f"   Test : acc={tm['acc']:.2f}%  prec={tm['macro_prec']:.2f}%  "
        f"rec={tm['macro_rec']:.2f}%  f1={tm['macro_f1']:.2f}%  "
        f"auc={tm['auc']:.2f}%  bal={tm['bal_acc']:.2f}%"
    )
    print(f"   Per-class recall: {pc_str}")
    print(f"   Mean AC firing rate: {overall_rate:.3f}")
    for k, v in fb_mean.items():
        print(f"       {k:<10} {v:.3f}")

    if args.eval_apot:
        mf_model = freeze_apot(model, inplace=False).to(device)
        mf_tm = evaluate(mf_model, test_loader, criterion, device, num_classes)
        print(
            f"   Mul-Free (2-term APoT, training-free): "
            f"acc={mf_tm['acc']:.2f}%  f1={mf_tm['macro_f1']:.2f}%  "
            f"auc={mf_tm['auc']:.2f}%  (delta acc={mf_tm['acc'] - tm['acc']:+.2f} pp)"
        )

    print(f"   Checkpoint saved: {save_path}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
