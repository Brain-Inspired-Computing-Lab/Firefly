#!/usr/bin/env python3
"""Evaluation and verification script for trained Firefly checkpoints.

Reports test classification metrics, verifies the binary AC invariant across all
heavy layers, logs per-layer firing rates and IP-Gate open rates, and optionally:
  - Applies training-free 2-term APoT freezing (--freeze_apot) for Mul-Free Firefly
  - Checks schedule invariance (--check_schedule_invariance) between O(log L) parallel
    scan and K+1 sequential causal sweeps

Examples:
    python eval.py --checkpoint ./checkpoints/firefly_ptb_tiny_sj_soft_bn_best.pt --dataset ptb
    python eval.py --checkpoint ./checkpoints/firefly_ptb_tiny_sj_soft_bn_best.pt --dataset ptb --freeze_apot --check_schedule_invariance
"""

import argparse
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from data.loaders import DATASET_DEFAULTS, get_dataloaders
from firefly import Firefly, freeze_apot, print_banner, verify_ac_invariant


def load_firefly_from_checkpoint(ckpt_path: str, device: str) -> tuple:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = Firefly(**cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def run_eval(
    model: Firefly,
    loader,
    device: str,
    num_classes: int,
    schedule: str = "parallel",
) -> Dict:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    preds, targets, probs = [], [], []
    logits_all = []
    rate_sum, num_batches = 0.0, 0

    for data, target in loader:
        data, target = data.to(device), target.to(device)
        logits, rate = model(data, return_rate=True, schedule=schedule)
        total_loss += criterion(logits, target).item()
        p = torch.softmax(logits, dim=1)
        preds.extend(logits.argmax(dim=1).cpu().numpy())
        targets.extend(target.cpu().numpy())
        probs.append(p.cpu().numpy())
        logits_all.append(logits.cpu())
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

    return {
        "loss": total_loss / max(1, len(loader)),
        "acc": acc,
        "auc": auc,
        "macro_prec": precision_score(
            targets_arr, preds_arr, labels=labels, average="macro", zero_division=0
        )
        * 100.0,
        "macro_rec": recall_score(
            targets_arr, preds_arr, labels=labels, average="macro", zero_division=0
        )
        * 100.0,
        "macro_f1": f1_score(
            targets_arr, preds_arr, labels=labels, average="macro", zero_division=0
        )
        * 100.0,
        "bal_acc": balanced_accuracy_score(targets_arr, preds_arr) * 100.0,
        "per_class": recall_score(
            targets_arr, preds_arr, labels=labels, average=None, zero_division=0
        )
        * 100.0,
        "rate": rate_sum / max(1, num_batches),
        "preds": preds_arr,
        "logits": torch.cat(logits_all, dim=0),
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Evaluate a trained Firefly checkpoint")
    ap.add_argument("--checkpoint", type=str, required=True, help="Path to .pt checkpoint")
    ap.add_argument(
        "--dataset",
        type=str,
        default=None,
        choices=list(DATASET_DEFAULTS),
        help="Dataset name (inferred from checkpoint if omitted)",
    )
    ap.add_argument("--data_path", type=str, default=None)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument(
        "--freeze_apot",
        action="store_true",
        help="Also evaluate training-free 2-term APoT Mul-Free Firefly",
    )
    ap.add_argument(
        "--check_schedule_invariance",
        action="store_true",
        help="Compare O(log L) parallel scan against (K+1)-sweep sequential scan",
    )
    ap.add_argument("--no_banner", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if not args.no_banner:
        print_banner("Evaluation & Verification · AAAI 2027")

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    model, ckpt = load_firefly_from_checkpoint(args.checkpoint, device)
    dataset = args.dataset or ckpt.get("dataset", "ptb")
    meta = DATASET_DEFAULTS[dataset]
    data_path = args.data_path or meta["default_path"]

    _, _, test_loader, info = get_dataloaders(
        dataset,
        root_path=data_path,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    sample_x, _ = next(iter(test_loader))
    ac_ok, viol = verify_ac_invariant(model, sample_x.to(device))
    print(f"Checkpoint: {args.checkpoint} (epoch {ckpt.get('epoch', '?')})")
    print(f"AC-invariant: {'PASS' if ac_ok else f'FAIL ({viol[:3]})'}")

    res = run_eval(model, test_loader, device, info["num_classes"], schedule="parallel")
    print(
        f"[FP32 Parallel] acc={res['acc']:.2f}%  prec={res['macro_prec']:.2f}%  "
        f"rec={res['macro_rec']:.2f}%  f1={res['macro_f1']:.2f}%  "
        f"auc={res['auc']:.2f}%  rate={res['rate']:.3f}"
    )

    # Firing & gate breakdown
    fb_sum: Dict[str, float] = {}
    gb_sum: Dict[str, float] = {}
    nb = 0
    with torch.no_grad():
        for data, _ in test_loader:
            x = data.to(device)
            for k, v in model.firing_breakdown(x).items():
                fb_sum[k] = fb_sum.get(k, 0.0) + v
            for k, v in model.gate_open_rates(x).items():
                gb_sum[k] = gb_sum.get(k, 0.0) + v
            nb += 1
    denom = max(1, nb)
    print("Per-layer firing rates:", {k: round(v / denom, 4) for k, v in fb_sum.items()})
    print("Per-block IP-Gate open:", {k: round(v / denom, 4) for k, v in gb_sum.items()})

    if args.check_schedule_invariance:
        seq_res = run_eval(
            model, test_loader, device, info["num_classes"], schedule="sequential"
        )
        same_labels = int((res["preds"] == seq_res["preds"]).sum())
        total = len(res["preds"])
        max_logit_diff = float((res["logits"] - seq_res["logits"]).abs().max())
        print(
            f"[Schedule Invariance] sequential acc={seq_res['acc']:.2f}% | "
            f"label match={same_labels}/{total} ({100.0 * same_labels / total:.2f}%) | "
            f"max |delta logit|={max_logit_diff:.2e}"
        )

    if args.freeze_apot:
        mf_model = freeze_apot(model, inplace=False).to(device)
        mf_res = run_eval(
            mf_model, test_loader, device, info["num_classes"], schedule="parallel"
        )
        print(
            f"[Mul-Free 2-term APoT] acc={mf_res['acc']:.2f}%  "
            f"f1={mf_res['macro_f1']:.2f}%  auc={mf_res['auc']:.2f}%  "
            f"(delta acc={mf_res['acc'] - res['acc']:+.2f} pp)"
        )


if __name__ == "__main__":
    main()
