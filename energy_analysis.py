#!/usr/bin/env python3
"""45 nm CMOS theoretical op-count energy analysis for Firefly and Mul-Free Firefly.

Follows the spike-vs-ANN accounting methodology of Spike-Driven Transformer
(Yao et al., NeurIPS 2024 / ICLR 2024) using 45 nm 32-bit energy constants from
Horowitz (IEEE ISSCC 2014):
    E_MAC = 4.6 pJ   (multiply-and-accumulate)
    E_AC  = 0.9 pJ   (accumulate / addition)

Operation classification in Firefly:
  - Heavy backbone layers (enc_lin, causal dwconv W_in, out_lin):
      Consume strictly binary spikes -> sparse AC ops weighted by firing rate R.
      Account for ~98.6% of total weight operations.
  - Scalar sites (in_proj, IP-Gate linear, SSM leak alpha * v, rate readout head):
      * Base Firefly: MAC ops (E_MAC per multiply-add)
      * Mul-Free Firefly (2-term APoT, Eq. 12): 2-term shift-and-add (zero MACs;
        2 additions per constant-data product -> 2 * E_AC)

Usage:
    # Analytical estimate without dataset/checkpoint (quick verification):
    python energy_analysis.py --dataset ptb --size tiny --synthetic

    # Measured firing/gate rates from a trained checkpoint and test dataset:
    python energy_analysis.py --dataset ptb --checkpoint ./checkpoints/firefly_ptb_tiny_sj_soft_bn_best.pt
"""

import argparse
from typing import Dict, Optional

import torch

from data.loaders import DATASET_DEFAULTS, get_dataloaders
from firefly import MODEL_CONFIGS, Firefly, print_banner

# 45 nm CMOS 32-bit energy constants (Horowitz, ISSCC 2014)
E_MAC_PJ = 4.6
E_AC_PJ = 0.9

# Default sequence dimensions for synthetic/analytical runs
SYNTHETIC_SHAPES = {
    "ptb":   {"num_channels": 15, "seq_len": 300,  "num_classes": 2},
    "adftd": {"num_channels": 19, "seq_len": 256,  "num_classes": 3},
    "ptbxl": {"num_channels": 12, "seq_len": 1000, "num_classes": 5},
}


def compute_firefly_energy(
    input_dim: int,
    seq_len: int,
    num_classes: int,
    d_model: int,
    d_inner: int,
    n_layers: int,
    k: int = 4,
    reset_iters: int = 2,
    firing_rates: Optional[Dict[str, float]] = None,
    gate_rates: Optional[Dict[str, float]] = None,
    default_rate: float = 0.35,
    default_gate: float = 0.85,
) -> Dict[str, float]:
    """Compute theoretical 45 nm energy (uJ / sample) for base & Mul-Free Firefly."""
    fr = firing_rates or {}
    gr = gate_rates or {}

    # 1. Heavy AC backbone layers (binary inputs -> sparse accumulations)
    ac_ops_total = 0.0
    ac_ops_weighted = 0.0
    prev_rate = fr.get("in_sn", default_rate)

    for i in range(n_layers):
        r_in = prev_rate
        r_z = fr.get(f"b{i}.z_s", default_rate)
        r_s = fr.get(f"b{i}.s", default_rate)
        g_i = gr.get(f"b{i}.gate", default_gate)

        ops_enc = seq_len * d_model * d_inner
        ops_dw = seq_len * d_inner * k
        ops_out = seq_len * d_inner * d_model

        ac_ops_total += ops_enc + ops_dw + ops_out
        ac_ops_weighted += (
            r_in * ops_enc + (r_z * g_i) * ops_dw + r_s * ops_out
        )
        prev_rate = fr.get(f"b{i}.s_out", default_rate)

    # 2. Scalar multiply sites (in_proj, IP-Gate, SSM leak, head)
    ops_in_proj = seq_len * input_dim * d_model
    ops_gate = n_layers * seq_len * (2 * d_inner)
    ops_head = d_model * num_classes
    # SSM leak alpha * v across (K + 1) affine passes per active timestep
    ops_leak = 0.0
    for i in range(n_layers):
        g_i = gr.get(f"b{i}.gate", default_gate)
        ops_leak += g_i * (reset_iters + 1) * seq_len * d_inner

    scalar_ops = ops_in_proj + ops_gate + ops_leak + ops_head
    # Share of feature weight-layer ops (enc_lin, W_in, out_lin vs. in_proj, head)
    total_weight_ops = ac_ops_total + ops_in_proj + ops_head

    # Base Firefly: heavy layers = AC, scalar sites = MAC
    base_energy_pj = ac_ops_weighted * E_AC_PJ + scalar_ops * E_MAC_PJ
    # Mul-Free Firefly: 2-term APoT turns each scalar multiply into 2 shift-and-adds (0 MACs)
    mulfree_energy_pj = (ac_ops_weighted + 2.0 * scalar_ops) * E_AC_PJ
    # Equivalent dense FP32 ANN baseline (every op is a dense MAC)
    dense_ann_energy_pj = (ac_ops_total + scalar_ops) * E_MAC_PJ

    return {
        "ac_weight_share_pct": 100.0 * ac_ops_total / max(1.0, total_weight_ops),
        "ac_ops_weighted": ac_ops_weighted,
        "scalar_ops": scalar_ops,
        "base_energy_uj": base_energy_pj * 1e-6,
        "mulfree_energy_uj": mulfree_energy_pj * 1e-6,
        "dense_ann_energy_uj": dense_ann_energy_pj * 1e-6,
        "savings_vs_ann_base": dense_ann_energy_pj / max(1e-9, base_energy_pj),
        "savings_vs_ann_mulfree": dense_ann_energy_pj / max(1e-9, mulfree_energy_pj),
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="45 nm theoretical energy analysis for Firefly"
    )
    ap.add_argument("--dataset", type=str, default="ptb", choices=list(DATASET_DEFAULTS))
    ap.add_argument("--size", type=str, default="tiny", choices=list(MODEL_CONFIGS))
    ap.add_argument("--checkpoint", type=str, default=None)
    ap.add_argument("--data_path", type=str, default=None)
    ap.add_argument(
        "--synthetic",
        action="store_true",
        help="Run analytical estimate without loading a dataset or checkpoint",
    )
    ap.add_argument("--default_rate", type=float, default=0.35)
    ap.add_argument("--default_gate", type=float, default=0.85)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--no_banner", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if not args.no_banner:
        print_banner("45 nm CMOS Op-Count Energy Analysis · AAAI 2027")

    if args.synthetic or args.checkpoint is None:
        shape = SYNTHETIC_SHAPES[args.dataset]
        cfg = MODEL_CONFIGS[args.size]
        res = compute_firefly_energy(
            input_dim=shape["num_channels"],
            seq_len=shape["seq_len"],
            num_classes=shape["num_classes"],
            d_model=cfg["d_model"],
            d_inner=cfg["d_inner"],
            n_layers=cfg["n_layers"],
            default_rate=args.default_rate,
            default_gate=args.default_gate,
        )
        mode = f"analytical (R={args.default_rate:.2f}, g={args.default_gate:.2f})"
    else:
        device = args.device
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        cfg = ckpt["config"]
        model = Firefly(**cfg).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        meta = DATASET_DEFAULTS[args.dataset]
        _, _, test_loader, info = get_dataloaders(
            args.dataset, root_path=args.data_path or meta["default_path"]
        )
        fb_sum: Dict[str, float] = {}
        gb_sum: Dict[str, float] = {}
        nb = 0
        with torch.no_grad():
            for data, _ in test_loader:
                x = data.to(device)
                for k_name, v in model.firing_breakdown(x).items():
                    fb_sum[k_name] = fb_sum.get(k_name, 0.0) + v
                for k_name, v in model.gate_open_rates(x).items():
                    gb_sum[k_name] = gb_sum.get(k_name, 0.0) + v
                nb += 1
        denom = max(1, nb)
        fr = {k_name: v / denom for k_name, v in fb_sum.items()}
        gr = {k_name: v / denom for k_name, v in gb_sum.items()}

        res = compute_firefly_energy(
            input_dim=cfg["input_dim"],
            seq_len=info["seq_len"],
            num_classes=cfg["num_classes"],
            d_model=cfg["d_model"],
            d_inner=cfg["d_inner"],
            n_layers=cfg["n_layers"],
            k=cfg.get("k", 4),
            reset_iters=cfg.get("reset_iters", 2),
            firing_rates=fr,
            gate_rates=gr,
        )
        mode = f"measured from {args.checkpoint}"

    print(f"Dataset: {args.dataset.upper()} | Mode: {mode}")
    print(f"  AC-only share of weight ops : {res['ac_weight_share_pct']:.2f}%")
    print(f"  Dense ANN equivalent        : {res['dense_ann_energy_uj']:.2f} uJ / sample")
    print(
        f"  Firefly (base)              : {res['base_energy_uj']:.2f} uJ / sample "
        f"({res['savings_vs_ann_base']:.1f}x vs dense ANN)"
    )
    print(
        f"  Firefly (Mul-Free APoT)     : {res['mulfree_energy_uj']:.2f} uJ / sample "
        f"({res['savings_vs_ann_mulfree']:.1f}x vs dense ANN)"
    )


if __name__ == "__main__":
    main()
