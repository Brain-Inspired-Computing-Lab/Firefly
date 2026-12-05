"""Firefly: Multiplier-Free Spiking State-Space Model architecture.

Every heavy weight layer (enc_lin, causal depthwise conv W_in, out_lin) receives strictly
binary spikes in {0, 1}, turning dense matrix-vector multiplies into sparse column
accumulations (AC-only, Eq. 1). Residual connections use a membrane shortcut (Eq. 5) so
the inter-block stream remains binary throughout the network.

Block dataflow (Eqs. 2–5):
    s_in -> enc_lin -> enc_bn -> enc_sn                     (binary z)
         -> IPGate(z) -> GatedSSM(z; g, W_in, alpha)        (binary s)
         -> out_lin -> out_bn -> out_sn(y + s_in)           (binary s_out)
"""

from typing import Dict, Literal, Tuple, Union

import torch
import torch.nn as nn
from torch import Tensor

from firefly.ops import (
    InputProjectedGate,
    LeakCoefficient,
    parallel_spike_scan,
    sequential_spike_scan,
)

try:
    from spikingjelly.activation_based import (
        neuron as _sj_neuron,
        surrogate as _sj_surrogate,
    )

    _HAS_SPIKINGJELLY = True
except Exception:
    _HAS_SPIKINGJELLY = False


MODEL_CONFIGS: Dict[str, Dict[str, int]] = {
    "tiny":   {"d_model": 64,  "d_inner": 128,  "n_layers": 4},
    "medium": {"d_model": 256, "d_inner": 512,  "n_layers": 4},
    "large":  {"d_model": 512, "d_inner": 1024, "n_layers": 8},
}


def _identity(z: Tensor) -> Tensor:
    return z


# =============================================================================
# Activation LIF neurons (binary spike emission)
# =============================================================================


class SJLIF(nn.Module):
    """Parameter-free multi-step LIF neuron via SpikingJelly (hard reset to 0)."""

    def __init__(
        self,
        d_inner: int = None,
        V_th: float = 1.0,
        reset_iters: int = 2,
        reset_mode: str = "soft",
        alpha_init: float = 0.9,
    ):
        super().__init__()
        if not _HAS_SPIKINGJELLY:
            raise ImportError(
                "neuron_type='sj' requires spikingjelly "
                "(pip install spikingjelly), or pass --neuron scan."
            )
        self.sn = _sj_neuron.LIFNode(
            surrogate_function=_sj_surrogate.ATan(),
            v_threshold=V_th,
            detach_reset=True,
            step_mode="m",
        )

    def forward(self, x: Tensor) -> Tensor:
        """Map continuous currents (B, L, D) to binary spikes (B, L, D)."""
        self.sn.reset()
        y = self.sn(x.transpose(0, 1).contiguous())
        return y.transpose(0, 1).contiguous()


class ScanLIF(nn.Module):
    """Pure-PyTorch O(log L) ungated LIF neuron via the K-pass affine prefix scan.

    Requires no SpikingJelly dependency and supports both parallel and sequential
    schedule evaluation.
    """

    def __init__(
        self,
        d_inner: int,
        V_th: float = 1.0,
        reset_iters: int = 2,
        reset_mode: Literal["soft", "hard"] = "soft",
        alpha_init: float = 0.9,
    ):
        super().__init__()
        self.alpha = LeakCoefficient(d_inner, init_value=alpha_init)
        self.V_th = V_th
        self.reset_iters = reset_iters
        self.reset_mode = reset_mode

    def forward(
        self, x: Tensor, schedule: Literal["parallel", "sequential"] = "parallel"
    ) -> Tensor:
        """Map continuous currents (B, L, D) to binary spikes (B, L, D)."""
        gate = torch.ones(x.shape[0], x.shape[1], device=x.device, dtype=x.dtype)
        scan = parallel_spike_scan if schedule == "parallel" else sequential_spike_scan
        _, s = scan(
            x,
            self.alpha.alpha,
            gate,
            _identity,
            V_th=self.V_th,
            reset_iters=self.reset_iters,
            reset_mode=self.reset_mode,
        )
        return s


def make_neuron(
    neuron_type: Literal["sj", "scan"],
    d_inner: int,
    V_th: float = 1.0,
    reset_iters: int = 2,
    reset_mode: Literal["soft", "hard"] = "soft",
    alpha_init: float = 0.9,
) -> nn.Module:
    """Create an activation LIF neuron ('sj' or 'scan')."""
    if neuron_type == "sj":
        return SJLIF(d_inner, V_th=V_th, reset_iters=reset_iters)
    if neuron_type == "scan":
        return ScanLIF(
            d_inner,
            V_th=V_th,
            reset_iters=reset_iters,
            reset_mode=reset_mode,
            alpha_init=alpha_init,
        )
    raise ValueError(f"neuron_type must be 'sj' or 'scan' (got {neuron_type!r})")


# =============================================================================
# Pre-spike normalization (folds into preceding linear weights at inference)
# =============================================================================


class BatchNorm1dBLC(nn.BatchNorm1d):
    """BatchNorm1d over (B, L) per channel for (B, L, C) sequence tensors."""

    def forward(self, x: Tensor) -> Tensor:
        return super().forward(x.transpose(1, 2)).transpose(1, 2)


class TdBN1d(nn.Module):
    """Threshold-dependent BatchNorm (Zheng et al., AAAI 2021) for (B, L, C) tensors.

    Computes ``y = gamma * (alpha * V_th * x_hat) + beta`` over (B, L) per channel.
    Folds cleanly into the preceding linear weights and bias at inference.
    """

    def __init__(
        self,
        num_features: int,
        V_th: float = 1.0,
        alpha: float = 1.0,
        eps: float = 1e-5,
        momentum: float = 0.1,
    ):
        super().__init__()
        self.V_th = V_th
        self.alpha = alpha
        self.norm = nn.BatchNorm1d(
            num_features, eps=eps, momentum=momentum, affine=False
        )
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x: Tensor) -> Tensor:
        x_hat = self.norm(x.transpose(1, 2)).transpose(1, 2)
        return self.weight * (self.alpha * self.V_th * x_hat) + self.bias


def make_norm(
    norm_type: Literal["bn", "tdbn"],
    num_features: int,
    V_th: float = 1.0,
    tdbn_alpha: float = 1.0,
) -> nn.Module:
    """Create a pre-spike normalization layer ('bn' or 'tdbn')."""
    if norm_type == "bn":
        return BatchNorm1dBLC(num_features)
    if norm_type == "tdbn":
        return TdBN1d(num_features, V_th=V_th, alpha=tdbn_alpha)
    raise ValueError(f"norm_type must be 'bn' or 'tdbn' (got {norm_type!r})")


# =============================================================================
# Firefly Block & Full Network
# =============================================================================


class FireflyBlock(nn.Module):
    """Membrane-shortcut Firefly block with accumulate-only heavy layers (Eqs. 2–5).

    All three heavy maps (``enc_lin``, ``W_in`` causal depthwise conv, ``out_lin``)
    consume binary spikes in ``{0, 1}``.
    """

    def __init__(
        self,
        d_model: int,
        d_inner: int,
        k: int = 4,
        V_th: float = 1.0,
        window: int = 5,
        tau: float = 0.5,
        reset_iters: int = 2,
        neuron_type: Literal["sj", "scan"] = "sj",
        norm_type: Literal["bn", "tdbn"] = "bn",
        tdbn_alpha: float = 1.0,
        reset_mode: Literal["soft", "hard"] = "soft",
        alpha_init: float = 0.9,
        dropout: float = 0.0,
    ):
        super().__init__()
        # Dropout acts only on continuous pre-spike currents so binary inputs stay exact.
        self.drop = nn.Dropout(dropout)
        self.enc_lin = nn.Linear(d_model, d_inner)
        self.enc_bn = make_norm(norm_type, d_inner, V_th=V_th, tdbn_alpha=tdbn_alpha)
        self.enc_sn = make_neuron(
            neuron_type, d_inner, V_th, reset_iters, reset_mode, alpha_init
        )
        self.gate = InputProjectedGate(d_inner, window=window, tau=tau)
        self.W_in = nn.Conv1d(
            d_inner, d_inner, k, groups=d_inner, padding=k - 1
        )
        self.alpha = LeakCoefficient(d_inner, init_value=alpha_init)
        self.out_lin = nn.Linear(d_inner, d_model)
        self.out_bn = make_norm(norm_type, d_model, V_th=V_th, tdbn_alpha=tdbn_alpha)
        self.out_sn = make_neuron(
            neuron_type, d_model, V_th, reset_iters, reset_mode, alpha_init
        )
        self.V_th = V_th
        self.reset_iters = reset_iters
        self.reset_mode = reset_mode

    def _dwconv(self, z: Tensor) -> Tensor:
        """Causal depthwise 1D convolution on binary spikes z of shape (B, L, D)."""
        return self.W_in(z.transpose(1, 2))[..., : z.size(1)].transpose(1, 2)

    def _run_neuron(
        self, neuron: nn.Module, current: Tensor, schedule: str
    ) -> Tensor:
        if isinstance(neuron, ScanLIF):
            return neuron(current, schedule=schedule)
        return neuron(current)

    def forward(
        self,
        s_in: Tensor,
        return_rates: bool = False,
        schedule: Literal["parallel", "sequential"] = "parallel",
    ) -> Union[Tensor, Tuple[Tensor, list]]:
        z_s = self._run_neuron(self.enc_sn, self.enc_bn(self.enc_lin(s_in)), schedule)
        gate = self.gate(z_s)
        scan = parallel_spike_scan if schedule == "parallel" else sequential_spike_scan
        _, s = scan(
            z_s,
            self.alpha.alpha,
            gate,
            self._dwconv,
            V_th=self.V_th,
            reset_iters=self.reset_iters,
            reset_mode=self.reset_mode,
        )
        y = self.drop(self.out_bn(self.out_lin(s)))
        s_out = self._run_neuron(self.out_sn, y + s_in, schedule)
        if return_rates:
            return s_out, [z_s.mean(), s.mean(), s_out.mean()]
        return s_out


class Firefly(nn.Module):
    """Firefly spiking state-space classifier for multivariate time series.

    Maps continuous input sequences ``(B, L, C_in)`` through an initial spike encoder,
    ``n_layers`` accumulate-only ``FireflyBlock`` layers over a binary residual stream,
    and a rate-decoded linear classification head.
    """

    def __init__(
        self,
        input_dim: int = 15,
        num_classes: int = 2,
        d_model: int = 64,
        d_inner: int = 128,
        n_layers: int = 4,
        k: int = 4,
        V_th: float = 1.0,
        window: int = 5,
        tau: float = 0.5,
        reset_iters: int = 2,
        neuron_type: Literal["sj", "scan"] = "sj",
        norm_type: Literal["bn", "tdbn"] = "bn",
        tdbn_alpha: float = 1.0,
        reset_mode: Literal["soft", "hard"] = "soft",
        alpha_init: float = 0.9,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.d_model = d_model
        self.d_inner = d_inner
        self.n_layers = n_layers
        self.k = k
        self.V_th = V_th
        self.window = window
        self.tau = tau
        self.reset_iters = reset_iters
        self.neuron_type = neuron_type
        self.norm_type = norm_type
        self.reset_mode = reset_mode

        self.in_proj = nn.Linear(input_dim, d_model)
        self.in_sn = make_neuron(
            neuron_type, d_model, V_th, reset_iters, reset_mode, alpha_init
        )
        self.blocks = nn.ModuleList(
            [
                FireflyBlock(
                    d_model=d_model,
                    d_inner=d_inner,
                    k=k,
                    V_th=V_th,
                    window=window,
                    tau=tau,
                    reset_iters=reset_iters,
                    neuron_type=neuron_type,
                    norm_type=norm_type,
                    tdbn_alpha=tdbn_alpha,
                    reset_mode=reset_mode,
                    alpha_init=alpha_init,
                    dropout=dropout,
                )
                for _ in range(n_layers)
            ]
        )
        self.head_drop = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, num_classes)

    def _run_in_sn(self, current: Tensor, schedule: str) -> Tensor:
        if isinstance(self.in_sn, ScanLIF):
            return self.in_sn(current, schedule=schedule)
        return self.in_sn(current)

    def forward(
        self,
        x: Tensor,
        return_rate: bool = False,
        schedule: Literal["parallel", "sequential"] = "parallel",
    ) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        s = self._run_in_sn(self.in_proj(x), schedule)
        rates = [s.mean()] if return_rate else None
        for blk in self.blocks:
            if return_rate:
                s, br = blk(s, return_rates=True, schedule=schedule)
                rates += br
            else:
                s = blk(s, schedule=schedule)
        logits = self.head(self.head_drop(s.float().mean(dim=1)))
        if return_rate:
            return logits, torch.stack(rates).mean()
        return logits

    @torch.no_grad()
    def firing_breakdown(
        self, x: Tensor, schedule: Literal["parallel", "sequential"] = "parallel"
    ) -> Dict[str, float]:
        """Measure per-layer mean spike firing rates across all AC operands."""
        names = ["in_sn"]
        s = self._run_in_sn(self.in_proj(x), schedule)
        vals = [s.mean().item()]
        for i, blk in enumerate(self.blocks):
            s, br = blk(s, return_rates=True, schedule=schedule)
            names += [f"b{i}.z_s", f"b{i}.s", f"b{i}.s_out"]
            vals += [v.item() for v in br]
        return dict(zip(names, vals))

    @torch.no_grad()
    def gate_open_rates(
        self, x: Tensor, schedule: Literal["parallel", "sequential"] = "parallel"
    ) -> Dict[str, float]:
        """Measure mean IP-Gate open fraction per block."""
        s = self._run_in_sn(self.in_proj(x), schedule)
        rates: Dict[str, float] = {}
        for i, blk in enumerate(self.blocks):
            z_s = blk._run_neuron(blk.enc_sn, blk.enc_bn(blk.enc_lin(s)), schedule)
            g = blk.gate(z_s)
            rates[f"b{i}.gate"] = g.mean().item()
            scan = (
                parallel_spike_scan
                if schedule == "parallel"
                else sequential_spike_scan
            )
            _, s_ssm = scan(
                z_s,
                blk.alpha.alpha,
                g,
                blk._dwconv,
                V_th=blk.V_th,
                reset_iters=blk.reset_iters,
                reset_mode=blk.reset_mode,
            )
            y = blk.drop(blk.out_bn(blk.out_lin(s_ssm)))
            s = blk._run_neuron(blk.out_sn, y + s, schedule)
        return rates
