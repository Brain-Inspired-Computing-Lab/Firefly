"""Core spiking state-space operations for Firefly.

Implements:
  - LeakCoefficient: learnable per-channel leak alpha = exp(-softplus(theta)) in (0, 1)
  - InputProjectedGate: O(1)-depth causal event gate from input spike windows (Eq. 6)
  - affine_prefix_scan: O(log L) associative parallel scan for v_t = a_t v_{t-1} + b_t (Eq. 8)
  - sequential_affine_scan: O(L) causal streaming scan evaluating the exact same recurrence
  - SurrogateSpike: binary Heaviside forward with ATan surrogate gradient backward
  - parallel_spike_scan / sequential_spike_scan: schedule-invariant K-pass gated LIF-SSM (Eq. 9)
"""

import math
from typing import Callable, Literal, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class LeakCoefficient(nn.Module):
    """Learnable per-channel membrane leak alpha = exp(-softplus(theta)) in (0, 1)."""

    def __init__(self, d_inner: int, init_value: float = 0.9, device=None, dtype=None):
        super().__init__()
        if not (0.0 < init_value < 1.0):
            raise ValueError(f"init_value must lie in (0, 1), got {init_value}")
        factory_kwargs = {"device": device, "dtype": dtype}
        target_sp = -torch.log(torch.tensor(init_value))
        theta_init = torch.log(torch.exp(target_sp) - 1.0)
        self.theta = nn.Parameter(
            torch.full((d_inner,), theta_init.item(), **factory_kwargs)
        )

    @property
    def alpha(self) -> Tensor:
        return torch.exp(-F.softplus(self.theta))

    def forward(self) -> Tensor:
        return self.alpha


class InputProjectedGate(nn.Module):
    """Input-projected event gate with O(1) temporal parallel depth (Eq. 6).

    Computes:
        phi(z_t) = [ causal_AvgPool_k(z_t^2) || |z_t - z_{t-1}| ]
        g_t      = Theta( sigmoid(w_g^T phi(z_t) + b_g) - tau )

    Because phi(z_t) depends only on a fixed causal window z_{t-k+1:t} (not on the
    recurrent membrane state or past gates), all gates are computed in parallel in a
    single pass. On binary spikes z in {0, 1}, z^2 = z is a local firing rate and
    |z_t - z_{t-1}| marks spike transitions.
    """

    def __init__(
        self,
        d_inner: int,
        window: int = 5,
        tau: float = 0.5,
        learnable_tau: bool = False,
    ):
        super().__init__()
        self.d_inner = d_inner
        self.window = max(1, int(window))
        self.proj = nn.Linear(2 * d_inner, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.constant_(self.proj.bias, 1.0)  # initialize mostly open
        if learnable_tau:
            self.tau = nn.Parameter(torch.tensor(float(tau)))
        else:
            self.register_buffer("tau", torch.tensor(float(tau)))

    def features(self, z: Tensor) -> Tensor:
        """Extract causal window features phi(z) of shape (B, L, 2 * D)."""
        energy = (z * z).transpose(1, 2)
        energy = F.avg_pool1d(
            F.pad(energy, (self.window - 1, 0)),
            kernel_size=self.window,
            stride=1,
        ).transpose(1, 2)
        dz = torch.zeros_like(z)
        dz[:, 1:, :] = (z[:, 1:, :] - z[:, :-1, :]).abs()
        return torch.cat([energy, dz], dim=-1)

    def forward(self, z: Tensor) -> Tensor:
        """Compute binary gates g of shape (B, L) using STE during training."""
        p = torch.sigmoid(self.proj(self.features(z)).squeeze(-1))
        if self.training:
            hard = (p >= self.tau).float()
            return hard + p - p.detach()
        return (p >= self.tau).float()


def affine_prefix_scan(a: Tensor, b: Tensor) -> Tensor:
    """O(log L) associative parallel prefix scan for v_t = a_t * v_{t-1} + b_t, v_0 = 0.

    Args:
        a: Decay/hold coefficients of shape (B, L, D).
        b: Input increments of shape (B, L, D).

    Returns:
        State sequence v of shape (B, L, D).
    """
    A, B = a, b
    L = a.shape[1]
    d = 1
    while d < L:
        A_sh = torch.cat([torch.ones_like(A[:, :d]), A[:, : L - d]], dim=1)
        B_sh = torch.cat([torch.zeros_like(B[:, :d]), B[:, : L - d]], dim=1)
        B = A * B_sh + B
        A = A * A_sh
        d *= 2
    return B


def sequential_affine_scan(a: Tensor, b: Tensor) -> Tensor:
    """O(L) causal streaming evaluation of v_t = a_t * v_{t-1} + b_t, v_0 = 0.

    Mathematically equivalent to ``affine_prefix_scan`` under exact arithmetic
    (schedule invariance, Eq. 8–9), requiring only O(D) streaming state.
    """
    B_sz, L, D = a.shape
    v = torch.zeros(B_sz, D, device=a.device, dtype=a.dtype)
    outs = []
    for t in range(L):
        v = a[:, t, :] * v + b[:, t, :]
        outs.append(v)
    return torch.stack(outs, dim=1)


class SurrogateSpike(torch.autograd.Function):
    """Binary Heaviside step forward with ATan surrogate gradient backward."""

    @staticmethod
    def forward(ctx, x: Tensor) -> Tensor:
        ctx.save_for_backward(x)
        return (x >= 0).float()

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> Tensor:
        (x,) = ctx.saved_tensors
        return grad_output * (1.0 / (1.0 + (math.pi * x) ** 2))


def _gated_spike_scan(
    z: Tensor,
    alpha: Tensor,
    gate: Tensor,
    W_in: Callable[[Tensor], Tensor],
    scan_fn: Callable[[Tensor, Tensor], Tensor],
    V_th: float = 1.0,
    reset_iters: int = 2,
    reset_mode: Literal["soft", "hard"] = "soft",
) -> Tuple[Tensor, Tensor]:
    """K-pass fixed-point gated LIF-SSM core (Eq. 7–9).

    Parameterizing the scan via ``scan_fn`` allows switching between the O(log L)
    parallel prefix scan (training) and the O(L) causal sequential sweep (streaming
    inference) with identical mathematical semantics (schedule invariance).

    Args:
        z: Input spike tensor of shape (B, L, D).
        alpha: Per-channel leak coefficients of shape (D,) in (0, 1).
        gate: Binary event gate of shape (B, L) (with STE gradient in training).
        W_in: Input current projection (e.g., causal depthwise conv on binary z).
        scan_fn: Prefix scan implementation (``affine_prefix_scan`` or ``sequential_affine_scan``).
        V_th: Firing threshold.
        reset_iters: Number of fixed-point reset refinement passes K (default: 2).
        reset_mode: ``'soft'`` (subtractive reset) or ``'hard'`` (reset to zero).

    Returns:
        Tuple ``(v, s)`` of continuous post-reset membrane potential ``v`` and binary
        spike tensor ``s`` (with ATan surrogate gradient), both of shape (B, L, D).
    """
    _, L, D = z.shape
    I = W_in(z)
    g = gate.unsqueeze(-1)  # (B, L, 1)
    a = g * alpha.view(1, 1, D) + (1.0 - g)  # active: alpha; closed: 1 (hold)
    b = g * I                                 # active: I; closed: 0
    v_hat = scan_fn(a, b)

    if reset_mode == "soft":
        s = (v_hat >= V_th).to(z.dtype) * g
        v_tilde = v_hat
        for _ in range(max(0, reset_iters)):
            R = scan_fn(a, s)
            v = v_hat - V_th * R
            v_prev = F.pad(v, (0, 0, 1, 0))[:, :L, :]
            v_tilde = a * v_prev + b
            s = (v_tilde >= V_th).to(z.dtype) * g
        s = SurrogateSpike.apply(v_tilde - V_th) * g
        R = scan_fn(a, s)
        v = v_hat - V_th * R
        return v, s

    if reset_mode == "hard":
        v = v_hat
        v_tilde = v_hat
        for _ in range(max(0, reset_iters)):
            v_prev = F.pad(v, (0, 0, 1, 0))[:, :L, :]
            v_tilde = a * v_prev + b
            s = (v_tilde >= V_th).to(z.dtype) * g
            r = v_tilde * s
            v = scan_fn(a, b - r)
        v_prev = F.pad(v, (0, 0, 1, 0))[:, :L, :]
        v_tilde = a * v_prev + b
        s = SurrogateSpike.apply(v_tilde - V_th) * g
        return v, s

    raise ValueError(f"reset_mode must be 'soft' or 'hard' (got {reset_mode!r})")


def parallel_spike_scan(
    z: Tensor,
    alpha: Tensor,
    gate: Tensor,
    W_in: Callable[[Tensor], Tensor],
    V_th: float = 1.0,
    reset_iters: int = 2,
    reset_mode: Literal["soft", "hard"] = "soft",
) -> Tuple[Tensor, Tensor]:
    """Parallel O(K log L) gated LIF-SSM scan (Eq. 9)."""
    return _gated_spike_scan(
        z=z,
        alpha=alpha,
        gate=gate,
        W_in=W_in,
        scan_fn=affine_prefix_scan,
        V_th=V_th,
        reset_iters=reset_iters,
        reset_mode=reset_mode,
    )


def sequential_spike_scan(
    z: Tensor,
    alpha: Tensor,
    gate: Tensor,
    W_in: Callable[[Tensor], Tensor],
    V_th: float = 1.0,
    reset_iters: int = 2,
    reset_mode: Literal["soft", "hard"] = "soft",
) -> Tuple[Tensor, Tensor]:
    """Sequential (K+1)-sweep causal gated LIF-SSM scan (schedule-invariant to parallel)."""
    return _gated_spike_scan(
        z=z,
        alpha=alpha,
        gate=gate,
        W_in=W_in,
        scan_fn=sequential_affine_scan,
        V_th=V_th,
        reset_iters=reset_iters,
        reset_mode=reset_mode,
    )


GateType = Literal["ip_gate"]


def create_gate(
    gate_type: GateType,
    d_inner: int,
    window: int = 5,
    tau: float = 0.5,
    learnable_tau: bool = False,
    **kwargs,
) -> InputProjectedGate:
    """Factory for Firefly event gates."""
    if gate_type == "ip_gate":
        return InputProjectedGate(
            d_inner, window=window, tau=tau, learnable_tau=learnable_tau
        )
    raise ValueError(f"Firefly uses 'ip_gate' (got {gate_type!r})")
