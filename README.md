```text
      \   /        ███████╗ ██╗ ██████╗  ███████╗ ███████╗ ██╗      ██╗   ██╗
   .--'(o)'--.     ██╔════╝ ██║ ██╔══██╗ ██╔════╝ ██╔════╝ ██║      ╚██╗ ██╔╝
  /   / | \   \    █████╗   ██║ ██████╔╝ █████╗   █████╗   ██║       ╚████╔╝
  '._/  |  \_.'    ██╔══╝   ██║ ██╔══██╗ ██╔══╝   ██╔══╝   ██║        ╚██╔╝
     \:::::/       ██║      ██║ ██║  ██║ ███████╗ ██║      ███████╗    ██║
   .  '***'  .     ╚═╝      ╚═╝ ╚═╝  ╚═╝ ╚══════╝ ╚═╝      ╚══════╝    ╚═╝
    ' * . * '      Multiplier-Free Spiking State-Space Model · AAAI 2027
```

# Firefly

**Firefly: Multiplier-Free Spiking State-Space Models for Bit-Exact Parallel On-Device Deployment**

**AAAI 2027** (Main Technical Track)

[![Project Page](https://img.shields.io/badge/Project%20Page-Firefly-0E6B53?style=flat-square)](https://brain-inspired-computing-lab.github.io/Firefly/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.36394-b31b1b?style=flat-square)](https://arxiv.org/abs/2612.36394)
[![AAAI 2027](https://img.shields.io/badge/AAAI-2027-1F3666?style=flat-square)](https://arxiv.org/abs/2612.36394)

---

Firefly is a multiplier-free spiking state-space model (SSM) designed for biomedical sequence modeling and bit-exact parallel inference. Building on [SpikeMamba](https://github.com/Brain-Inspired-Computing-Lab/SpikeMamba), Firefly removes the sequential bottleneck and real-valued operands of prior spiking SSMs:

- **Accumulate-only (AC) backbone (Eqs. 1–5):** Membrane-shortcut residual blocks and folded pre-spike BatchNorm keep every heavy linear/convolution operand strictly binary in `{0, 1}` (`98.6%` of weight operations).
- **Parallel Input-Projected Gate (Eq. 6):** Replaces the sequential state-dependent gate with a fixed-window causal event gate of `O(1)` temporal depth, enabling channel-parallel execution.
- **Schedule-invariant `K=2` LIF-SSM (Eqs. 7–9):** Solves the gated soft-reset LIF recurrence via `K=2` associative affine prefix passes, evaluating the same recurrence in `O(log L)` parallel depth during training and `K+1` causal sweeps at inference.
- **Training-free Multiplier-Free APoT freezing (Eq. 12):** Snaps the four remaining scalar multiply sites (`alpha`, `in_proj`, `IP-Gate`, `head`) onto 2-term signed powers of two so every operation becomes shift-and-add with zero multipliers and no retraining.

> **Note:** This repository provides the clean PyTorch model implementation, training/evaluation pipelines, software-side 2-term APoT freezing, theoretical 45 nm energy analysis, and unit tests. Hardware deployment firmware, dataset files, and pretrained weights are not distributed here.

---

## Paper

**Firefly: Multiplier-Free Spiking State-Space Models for Bit-Exact Parallel On-Device Deployment**

Si Yong Lee, Hawon Park, Ryangjin Lee, and Yoon Seok Yang.

*Proceedings of the 41st Annual AAAI Conference on Artificial Intelligence (AAAI)*, 2027.

- **Paper (arXiv):** [arXiv:2612.36394](https://arxiv.org/abs/2612.36394) ([PDF](https://arxiv.org/pdf/2612.36394))
- **Project Page:** [https://brain-inspired-computing-lab.github.io/Firefly/](https://brain-inspired-computing-lab.github.io/Firefly/)

---

## Installation

```bash
pip install -e .

# Optional: SpikingJelly backend for --neuron sj (default)
pip install -e ".[spikingjelly]"

# Optional: pytest for running unit tests
pip install -e ".[dev]"
```

If you prefer zero external spiking dependencies, pass `--neuron scan` to use the pure-PyTorch `O(log L)` parallel-scan LIF neuron.

---

## Datasets

We do **not** distribute dataset files. Download the raw datasets from their original sources and follow the subject-independent preprocessing protocol of [Medformer](https://github.com/DL4mHealth/Medformer):

| Dataset | Task | Classes | Split (Train/Val/Test) | Source |
|---------|------|---------|------------------------|--------|
| PTB | ECG classification | 2 (Healthy / MI) | 55% / 15% / 30% (subject-wise) | [PhysioNet PTB](https://physionet.org/content/ptbdb/1.0.0/) |
| ADFTD | EEG classification | 3 (CN / FTD / AD) | 60% / 20% / 20% (subject-wise) | [OpenNeuro ADFTD](https://openneuro.org/datasets/ds004504) |
| PTB-XL | ECG classification | 5 (Normal / MI / STTC / CD / HYP) | 60% / 20% / 20% (subject-wise) | [PhysioNet PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) |

Place each preprocessed dataset under `./data/<DATASET>/` with `Feature/*.npy` and `Label/label.npy`:

```text
data/
├── PTB/
│   ├── Feature/
│   └── Label/label.npy
├── ADFTD/
│   ├── Feature/
│   └── Label/label.npy
└── PTB-XL/
    ├── Feature/
    └── Label/label.npy
```

---

## Repository Structure

```text
firefly/
├── firefly/
│   ├── __init__.py       # Public exports
│   ├── banner.py         # Firefly CLI ASCII banner
│   ├── ops.py            # IP-Gate, LeakCoefficient, parallel & sequential affine spike scans
│   ├── model.py          # Firefly & FireflyBlock (AC-only MS-ResNet backbone, SJLIF / ScanLIF, BN / tdBN)
│   └── apot.py           # 2-term APoT shift-and-add freezing (Eq. 12) & AC-invariant verifier
├── data/
│   ├── __init__.py
│   └── loaders.py        # Subject-independent loaders for PTB, ADFTD, and PTB-XL
├── tests/
│   └── test_firefly.py   # Unit tests (AC-invariant, causality, schedule invariance, APoT, loaders)
├── train.py              # Unified training script (validation-based checkpoint selection)
├── eval.py               # Evaluation, AC check, Mul-Free APoT freezing & schedule-invariance check
├── energy_analysis.py    # 45 nm CMOS theoretical op-count energy analysis
├── pyproject.toml
├── setup.py
└── LICENSE
```

---

## Training

Best checkpoints and early stopping are selected strictly on the **validation split** (`--select_by val_acc`, or `val_auc` / `val_f1` / `val_loss`); the held-out test set is evaluated once using the best validation checkpoint.

```bash
# PTB (2-class ECG) — default Tiny (4L-64D-128inner, ~73K params)
python train.py --dataset ptb --size tiny --seed 42

# ADFTD (3-class EEG) — standard & class-weighted CrossEntropy
python train.py --dataset adftd --size tiny --seed 42
python train.py --dataset adftd --size tiny --class_weight 0.90,1.41,0.69 --seed 42

# PTB-XL (5-class ECG) — V_th=1.25 (automatic default for ptbxl)
python train.py --dataset ptbxl --size tiny --seed 42

# Pure-PyTorch parallel-scan LIF (no SpikingJelly dependency) + training-free Mul-Free eval
python train.py --dataset ptb --size tiny --neuron scan --eval_apot
```

Key arguments:

- `--dataset`: `ptb` / `adftd` / `ptbxl`
- `--size`: `tiny` (4L-64D) / `medium` (4L-256D) / `large` (8L-512D)
- `--neuron`: `sj` (SpikingJelly LIF) / `scan` (pure-PyTorch `O(log L)` parallel scan)
- `--select_by`: `val_acc` (default) / `val_auc` / `val_f1` / `val_loss`
- `--eval_apot`: additionally report training-free 2-term APoT Mul-Free Firefly test metrics

---

## Evaluation & Verification

```bash
# Standard test evaluation + AC-invariant check + firing/gate breakdown
python eval.py --checkpoint ./checkpoints/firefly_ptb_tiny_sj_soft_bn_best.pt --dataset ptb

# Also verify schedule invariance (parallel vs. sequential scan) and 2-term APoT Mul-Free accuracy
python eval.py --checkpoint ./checkpoints/firefly_ptb_tiny_sj_soft_bn_best.pt \
    --dataset ptb --freeze_apot --check_schedule_invariance
```

---

## Energy Analysis

```bash
# Quick analytical 45 nm op-count estimate (no dataset/checkpoint required)
python energy_analysis.py --dataset ptb --size tiny --synthetic

# Using measured firing & gate rates from a trained checkpoint
python energy_analysis.py --dataset ptb --checkpoint ./checkpoints/firefly_ptb_tiny_sj_soft_bn_best.pt
```

---

## Tests

```bash
pytest tests/test_firefly.py -v
```

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).

---

## Acknowledgments

This project builds on our prior work **[SpikeMamba](https://github.com/Brain-Inspired-Computing-Lab/SpikeMamba)** (MICCAI 2026) and uses the subject-independent evaluation protocol of **[Medformer](https://github.com/DL4mHealth/Medformer)** and the LIF activation module of **[SpikingJelly](https://github.com/fangwei123456/spikingjelly)**. Theoretical 45 nm energy accounting follows **Spike-Driven Transformer** (Yao et al., NeurIPS 2024 / ICLR 2024) with energy constants from **Horowitz** (IEEE ISSCC 2014).

This work was supported by the Technology Innovation Program (RS-2026-25615326) funded by the Ministry of Trade, Industry and Resources (MOTIR, Korea), and by the National Research Foundation of Korea (NRF) grants funded by the Korean government (MSIT) (RS-2026-25600356 and RS-2024-00358054).

---

## Citation

If you use Firefly in your research, please cite our AAAI 2027 paper:

```bibtex
@inproceedings{lee2027firefly,
  title         = {Firefly: Multiplier-Free Spiking State-Space Models for Bit-Exact Parallel On-Device Deployment},
  author        = {Lee, Si Yong and Park, Hawon and Lee, Ryangjin and Yang, Yoon Seok},
  booktitle     = {Proceedings of the 41st Annual AAAI Conference on Artificial Intelligence (AAAI)},
  year          = {2027},
  eprint        = {2612.36394},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.36394}
}
```
