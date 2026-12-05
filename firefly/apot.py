"""Additive Powers-of-Two (APoT) multiplier-free utilities and AC-invariant verification.

Implements the software-side two-term APoT shift-and-add representation (Eq. 12) for
the four scalar multiply sites remaining outside the accumulate-only backbone:
  1. Per-channel SSM leak: alpha_c = 1 - 2^{-k1_c} - s_c * 2^{-k2_c}
  2. Input projection:     in_proj.weight  = +-2^{e1} +- 2^{e2}
  3. IP-Gate projection:   gate.proj.weight = +-2^{e1} +- 2^{e2}
  4. Rate readout head:    head.weight     = +-2^{e1} +- 2^{e2}

Freezing a trained Firefly checkpoint onto this grid requires no retraining and keeps
every constant-times-data product expressible as shifts and adds (zero multipliers).
"""

import copy
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def pow2_round(x: Tensor, min_exp: int = -8, max_exp: int = 0) -> Tensor:
    """Round each non-zero element to the nearest signed power of two in [2^min_exp, 2^max_exp]."""
    sign = torch.sign(x)
    mag = x.abs()
    exp = torch.where(
        mag > 0,
        torch.log2(mag.clamp_min(1e-30)).round(),
        torch.full_like(mag, float(min_exp - 1)),
    )
    exp = exp.clamp(min_exp, max_exp)
    q = sign * torch.pow(2.0, exp)
    return torch.where(mag > 0, q, torch.zeros_like(q))


def apot_weight_grid(
    w: Tensor, terms: int = 2, min_exp: int = -8, max_exp: int = 0
) -> Tensor:
    """Snap a weight tensor to a greedy signed sum of at most ``terms`` powers of two."""
    q = torch.zeros_like(w)
    residual = w
    for _ in range(max(1, terms)):
        step = pow2_round(residual, min_exp=min_exp, max_exp=max_exp)
        q = q + step
        residual = w - q
    return q


def alpha_decompose(
    alpha: Tensor, terms: int = 2, ka_min: int = 1, ka_max: int = 8
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Decompose per-channel leak alpha in (0, 1) as 1 - 2^{-k1} - s * 2^{-k2} (Eq. 12).

    Args:
        alpha: Leak tensor in (0, 1).
        terms: Number of power-of-two terms (1 or 2; default 2).
        ka_min: Minimum shift exponent.
        ka_max: Maximum shift exponent.

    Returns:
        Tuple ``(alpha_q, k1, k2, s)`` where ``alpha_q`` is the quantized leak, ``k1``
        and ``k2`` are integer shift exponents, and ``s`` is the sign in ``{-1, 0, +1}``.
    """
    one = torch.ones_like(alpha)
    lo, hi = 2.0 ** (-ka_max), 1.0 - 2.0 ** (-ka_max)
    om = (one - alpha).clamp(lo, hi)  # 1 - alpha
    k1 = (-torch.log2(om)).round().clamp(ka_min, ka_max)
    t1 = torch.pow(2.0, -k1)

    if terms <= 1:
        k2 = torch.full_like(k1, float(ka_min))
        s = torch.zeros_like(k1)
        return 1.0 - t1, k1, k2, s

    residual = om - t1
    s = torch.sign(residual)
    abs_r = residual.abs().clamp_min(2.0 ** (-ka_max - 1))
    k2 = (-torch.log2(abs_r)).round().clamp(ka_min, ka_max)
    t2 = s * torch.pow(2.0, -k2)
    om_q = (t1 + t2).clamp(lo, hi)
    return 1.0 - om_q, k1, k2, s


@torch.no_grad()
def freeze_apot(
    model: nn.Module,
    alpha_terms: int = 2,
    weight_terms: int = 2,
    gate_terms: int = 2,
    min_exp: int = -8,
    max_exp: int = 0,
    ka_min: int = 1,
    ka_max: int = 8,
    inplace: bool = False,
) -> nn.Module:
    """Freeze a trained Firefly model onto the shift-and-add APoT grid (Mul-Free Firefly).

    Snaps ``in_proj.weight``, ``head.weight``, each block's ``gate.proj.weight``, and
    each block's per-channel leak ``alpha`` onto signed sums of powers of two so that
    every scalar multiplication reduces to bit-shifts and additions (Eq. 12).

    Args:
        model: A trained ``Firefly`` model.
        alpha_terms: APoT terms for leak ``alpha`` (default: 2).
        weight_terms: APoT terms for ``in_proj`` and ``head`` weights (default: 2).
        gate_terms: APoT terms for ``gate.proj`` weights (default: 2).
        min_exp: Minimum weight exponent (default: -8).
        max_exp: Maximum weight exponent (default: 0).
        ka_min: Minimum leak shift exponent (default: 1).
        ka_max: Maximum leak shift exponent (default: 8).
        inplace: Modify ``model`` in-place if True; otherwise return a frozen copy.

    Returns:
        The APoT-frozen ``Firefly`` model.
    """
    target = model if inplace else copy.deepcopy(model)
    target.in_proj.weight.copy_(
        apot_weight_grid(target.in_proj.weight, weight_terms, min_exp, max_exp)
    )
    target.head.weight.copy_(
        apot_weight_grid(target.head.weight, weight_terms, min_exp, max_exp)
    )
    for blk in target.blocks:
        blk.gate.proj.weight.copy_(
            apot_weight_grid(blk.gate.proj.weight, gate_terms, min_exp, max_exp)
        )
        raw_alpha = torch.exp(-F.softplus(blk.alpha.theta))
        a_q, _, _, _ = alpha_decompose(
            raw_alpha, terms=alpha_terms, ka_min=ka_min, ka_max=ka_max
        )
        # Solve exp(-softplus(theta)) == a_q  =>  theta = log(1/a_q - 1)
        blk.alpha.theta.copy_(
            torch.log((1.0 / a_q.clamp(1e-6, 1.0 - 1e-6) - 1.0).clamp_min(1e-8))
        )
    return target


def _is_binary(t: Tensor) -> bool:
    u = torch.unique(t.detach())
    allowed = torch.tensor([0.0, 1.0], device=u.device, dtype=u.dtype)
    return bool(torch.isin(u, allowed).all())


@torch.no_grad()
def verify_ac_invariant(
    model: nn.Module, sample_input: Tensor
) -> Tuple[bool, List[Tuple[str, Tuple[int, ...], List[float]]]]:
    """Verify that every heavy weight layer (enc_lin, W_in, out_lin) consumes binary {0, 1}.

    Args:
        model: ``Firefly`` model.
        sample_input: Example input batch of shape ``(B, L, C_in)``.

    Returns:
        Tuple ``(passed, violations)`` where ``passed`` is True iff zero violations occur.
    """
    was_training = model.training
    model.eval()
    hooks = []
    violations: List[Tuple[str, Tuple[int, ...], List[float]]] = []

    def _make_hook(name: str):
        def _hook(_mod, args):
            x = args[0]
            if not _is_binary(x):
                violations.append(
                    (name, tuple(x.shape), torch.unique(x.detach()).tolist()[:6])
                )

        return _hook

    for i, blk in enumerate(model.blocks):
        hooks.append(blk.enc_lin.register_forward_pre_hook(_make_hook(f"blk{i}.enc_lin")))
        hooks.append(blk.W_in.register_forward_pre_hook(_make_hook(f"blk{i}.W_in")))
        hooks.append(blk.out_lin.register_forward_pre_hook(_make_hook(f"blk{i}.out_lin")))

    try:
        model(sample_input)
    finally:
        for h in hooks:
            h.remove()
        model.train(was_training)

    return len(violations) == 0, violations


def apot_summary(model: nn.Module) -> Dict[str, int]:
    """Count total parameters in heavy AC layers vs. scalar APoT layers."""
    ac_params = 0
    for blk in model.blocks:
        ac_params += blk.enc_lin.weight.numel()
        ac_params += blk.W_in.weight.numel()
        ac_params += blk.out_lin.weight.numel()
    scalar_params = (
        model.in_proj.weight.numel()
        + model.head.weight.numel()
        + sum(blk.gate.proj.weight.numel() + blk.alpha.theta.numel() for blk in model.blocks)
    )
    return {
        "ac_weight_params": ac_params,
        "apot_scalar_params": scalar_params,
    }
