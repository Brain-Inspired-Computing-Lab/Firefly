"""Firefly: Multiplier-Free Spiking State-Space Models for Bit-Exact Parallel On-Device Deployment."""

from firefly.apot import (
    alpha_decompose,
    apot_summary,
    apot_weight_grid,
    freeze_apot,
    pow2_round,
    verify_ac_invariant,
)
from firefly.banner import FIREFLY_LOGO, print_banner, render_banner
from firefly.model import (
    MODEL_CONFIGS,
    BatchNorm1dBLC,
    Firefly,
    FireflyBlock,
    SJLIF,
    ScanLIF,
    TdBN1d,
    make_neuron,
    make_norm,
)
from firefly.ops import (
    InputProjectedGate,
    LeakCoefficient,
    SurrogateSpike,
    affine_prefix_scan,
    create_gate,
    parallel_spike_scan,
    sequential_affine_scan,
    sequential_spike_scan,
)

__all__ = [
    "FIREFLY_LOGO",
    "MODEL_CONFIGS",
    "BatchNorm1dBLC",
    "Firefly",
    "FireflyBlock",
    "InputProjectedGate",
    "LeakCoefficient",
    "SJLIF",
    "ScanLIF",
    "SurrogateSpike",
    "TdBN1d",
    "affine_prefix_scan",
    "alpha_decompose",
    "apot_summary",
    "apot_weight_grid",
    "create_gate",
    "freeze_apot",
    "make_neuron",
    "make_norm",
    "parallel_spike_scan",
    "pow2_round",
    "print_banner",
    "render_banner",
    "sequential_affine_scan",
    "sequential_spike_scan",
    "verify_ac_invariant",
]
