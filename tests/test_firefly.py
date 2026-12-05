"""Unit tests for Firefly (ops, model, AC invariant, schedule invariance, APoT, loaders)."""

import os

import numpy as np
import pytest
import torch

from data.loaders import get_dataloaders
from energy_analysis import compute_firefly_energy
from firefly import (
    FIREFLY_LOGO,
    Firefly,
    InputProjectedGate,
    LeakCoefficient,
    affine_prefix_scan,
    alpha_decompose,
    apot_weight_grid,
    freeze_apot,
    parallel_spike_scan,
    print_banner,
    sequential_affine_scan,
    sequential_spike_scan,
    verify_ac_invariant,
)
from firefly.model import _HAS_SPIKINGJELLY


@pytest.fixture
def device():
    return "cpu"


# =============================================================================
# Core ops tests
# =============================================================================


class TestAffineScanAndGatedSSM:
    def test_parallel_matches_sequential_affine_scan(self, device):
        torch.manual_seed(0)
        a = torch.rand(3, 64, 16, device=device) * 0.5 + 0.45
        b = torch.randn(3, 64, 16, device=device)
        v_par = affine_prefix_scan(a, b)
        v_seq = sequential_affine_scan(a, b)
        assert torch.allclose(v_par, v_seq, atol=1e-5, rtol=1e-5)

    def test_closed_gate_holds_membrane_and_emits_zero_spikes(self, device):
        torch.manual_seed(1)
        B, L, D = 2, 20, 8
        z = torch.ones(B, L, D, device=device)
        alpha = torch.full((D,), 0.8, device=device)
        # Gate open on steps 0..4, closed on steps 5..19
        gate = torch.zeros(B, L, device=device)
        gate[:, :5] = 1.0
        I_fn = lambda x: 0.1 * x  # below V_th=1.0 so no spikes

        v, s = parallel_spike_scan(z, alpha, gate, I_fn, V_th=1.0, reset_iters=2)
        assert (s[:, 5:] == 0).all()
        # Membrane stays held constant across closed-gate timesteps
        for t in range(5, L):
            assert torch.allclose(v[:, t], v[:, 4], atol=1e-5)

    @pytest.mark.parametrize("reset_mode", ["soft", "hard"])
    def test_schedule_invariance_parallel_vs_sequential_scan(self, device, reset_mode):
        torch.manual_seed(42)
        B, L, D = 2, 48, 16
        z = (torch.rand(B, L, D, device=device) > 0.6).float()
        alpha = torch.full((D,), 0.85, device=device)
        gate = (torch.rand(B, L, device=device) > 0.3).float()
        I_fn = lambda x: 0.45 * x

        v_par, s_par = parallel_spike_scan(
            z, alpha, gate, I_fn, V_th=1.0, reset_iters=2, reset_mode=reset_mode
        )
        v_seq, s_seq = sequential_spike_scan(
            z, alpha, gate, I_fn, V_th=1.0, reset_iters=2, reset_mode=reset_mode
        )
        assert torch.allclose(v_par, v_seq, atol=1e-4)
        assert torch.equal(s_par, s_seq)


class TestInputProjectedGate:
    def test_binary_output_and_strict_causality(self, device):
        torch.manual_seed(7)
        gate = InputProjectedGate(d_inner=16, window=5, tau=0.5).to(device).eval()
        # Non-zero weights so gate depends meaningfully on z
        nn_w = torch.randn_like(gate.proj.weight)
        with torch.no_grad():
            gate.proj.weight.copy_(nn_w)

        z1 = (torch.rand(2, 32, 16, device=device) > 0.5).float()
        z2 = z1.clone()
        z2[:, 16:, :] = 1.0 - z2[:, 16:, :]  # perturb future only

        g1 = gate(z1)
        g2 = gate(z2)
        assert set(torch.unique(g1).tolist()).issubset({0.0, 1.0})
        assert torch.equal(g1[:, :16], g2[:, :16])

    def test_ste_gradient_flows(self, device):
        gate = InputProjectedGate(d_inner=8, window=5).to(device).train()
        z = (torch.rand(2, 16, 8, device=device) > 0.5).float()
        g = gate(z)
        g.sum().backward()
        assert gate.proj.weight.grad is not None
        assert gate.proj.bias.grad is not None


# =============================================================================
# Full Firefly model & AC-invariant tests
# =============================================================================


class TestFireflyModel:
    @pytest.mark.parametrize("norm_type", ["bn", "tdbn"])
    @pytest.mark.parametrize("reset_mode", ["soft", "hard"])
    def test_forward_shapes_and_ac_invariant_scan(self, device, norm_type, reset_mode):
        torch.manual_seed(123)
        model = Firefly(
            input_dim=15,
            num_classes=2,
            d_model=32,
            d_inner=64,
            n_layers=2,
            neuron_type="scan",
            norm_type=norm_type,
            reset_mode=reset_mode,
            dropout=0.1,
        ).to(device)
        x = torch.randn(3, 40, 15, device=device)

        logits, rate = model(x, return_rate=True)
        assert logits.shape == (3, 2)
        assert 0.0 <= float(rate.detach()) <= 1.0

        passed, violations = verify_ac_invariant(model, x)
        assert passed, f"AC invariant violated: {violations}"

    @pytest.mark.skipif(not _HAS_SPIKINGJELLY, reason="spikingjelly not installed")
    def test_forward_and_ac_invariant_spikingjelly(self, device):
        torch.manual_seed(123)
        model = Firefly(
            input_dim=15,
            num_classes=2,
            d_model=32,
            d_inner=64,
            n_layers=2,
            neuron_type="sj",
            norm_type="bn",
        ).to(device)
        x = torch.randn(2, 32, 15, device=device)
        logits = model(x)
        assert logits.shape == (2, 2)
        passed, violations = verify_ac_invariant(model, x)
        assert passed, f"AC invariant violated: {violations}"

    def test_backward_gradient_flow(self, device):
        torch.manual_seed(99)
        model = Firefly(
            input_dim=15,
            num_classes=3,
            d_model=16,
            d_inner=32,
            n_layers=2,
            neuron_type="scan",
        ).to(device)
        x = torch.randn(2, 24, 15, device=device)
        target = torch.tensor([0, 2], dtype=torch.long, device=device)
        logits, rate = model(x, return_rate=True)
        loss = torch.nn.functional.cross_entropy(logits, target) + 1e-3 * rate
        loss.backward()

        assert model.in_proj.weight.grad is not None
        assert model.head.weight.grad is not None
        for blk in model.blocks:
            assert blk.enc_lin.weight.grad is not None
            assert blk.W_in.weight.grad is not None
            assert blk.out_lin.weight.grad is not None
            assert blk.alpha.theta.grad is not None

    def test_full_model_schedule_invariance(self, device):
        torch.manual_seed(5)
        model = Firefly(
            input_dim=15,
            num_classes=2,
            d_model=16,
            d_inner=32,
            n_layers=2,
            neuron_type="scan",
        ).to(device).eval()
        x = torch.randn(2, 32, 15, device=device)
        with torch.no_grad():
            y_par = model(x, schedule="parallel")
            y_seq = model(x, schedule="sequential")
        assert torch.allclose(y_par, y_seq, atol=1e-4)


# =============================================================================
# 2-term APoT & Mul-Free Firefly tests
# =============================================================================


class TestAPoTAndEnergy:
    def test_alpha_decompose_and_freeze_apot(self, device):
        torch.manual_seed(11)
        alpha = torch.tensor([0.9, 0.85, 0.72, 0.95], device=device)
        a_q, k1, k2, s = alpha_decompose(alpha, terms=2, ka_min=1, ka_max=8)
        reconstructed = 1.0 - torch.pow(2.0, -k1) - s * torch.pow(2.0, -k2)
        assert torch.allclose(a_q, reconstructed.clamp(2**-8, 1 - 2**-8), atol=1e-6)
        assert (a_q - alpha).abs().max() < 0.02

        model = Firefly(
            input_dim=15,
            num_classes=2,
            d_model=16,
            d_inner=32,
            n_layers=2,
            neuron_type="scan",
        ).to(device)
        orig_w = model.in_proj.weight.detach().clone()
        mf = freeze_apot(model, inplace=False)
        # Original model is untouched when inplace=False
        assert torch.equal(model.in_proj.weight, orig_w)
        # Frozen weights lie on the 2-term APoT grid (idempotent under apot_weight_grid)
        assert torch.allclose(
            mf.in_proj.weight, apot_weight_grid(mf.in_proj.weight, terms=2)
        )
        assert torch.allclose(
            mf.head.weight, apot_weight_grid(mf.head.weight, terms=2)
        )
        for blk in mf.blocks:
            a_after = blk.alpha.alpha
            a_re, _, _, _ = alpha_decompose(a_after, terms=2)
            assert torch.allclose(a_after, a_re, atol=1e-5)

    def test_energy_analysis_values(self):
        res = compute_firefly_energy(
            input_dim=15, seq_len=300, num_classes=2, d_model=64, d_inner=128, n_layers=4
        )
        assert res["ac_weight_share_pct"] > 97.0
        assert res["mulfree_energy_uj"] < res["base_energy_uj"] < res["dense_ann_energy_uj"]


# =============================================================================
# Data loader & CLI banner tests
# =============================================================================


class TestLoadersAndBanner:
    def test_subject_independent_split_no_overlap(self, tmp_path):
        feat_dir = tmp_path / "Feature"
        lbl_dir = tmp_path / "Label"
        feat_dir.mkdir()
        lbl_dir.mkdir()

        # 20 synthetic subjects (10 per class), 2 windows each, L=16, C=4
        labels = []
        for sid in range(1, 21):
            cls = 0 if sid <= 10 else 1
            labels.append([cls, sid])
            arr = np.full((2, 16, 4), float(sid), dtype=np.float32)
            arr += np.random.default_rng(sid).normal(0, 0.1, size=arr.shape).astype(np.float32)
            np.save(os.path.join(feat_dir, f"feature_{sid:02d}.npy"), arr)
        np.save(os.path.join(lbl_dir, "label.npy"), np.asarray(labels, dtype=np.int64))

        tr, va, te, info = get_dataloaders(
            "ptb", root_path=str(tmp_path), batch_size=4, num_workers=0
        )
        assert info["num_channels"] == 4
        assert info["seq_len"] == 16
        assert info["num_classes"] == 2
        assert info["train_size"] + info["val_size"] + info["test_size"] == 40
        assert set(tr.dataset.train_ids).isdisjoint(va.dataset.val_ids)
        assert set(tr.dataset.train_ids).isdisjoint(te.dataset.test_ids)
        assert set(va.dataset.val_ids).isdisjoint(te.dataset.test_ids)

    def test_cli_banner(self, capsys):
        from firefly import render_banner

        assert "███████╗" in FIREFLY_LOGO
        assert "(o)" in FIREFLY_LOGO
        plain = render_banner("test subtitle", color=False)
        assert "\033[" not in plain
        assert "test subtitle" in plain

        colored = render_banner("test subtitle", color=True)
        assert "\033[1;93m" in colored
        assert "test subtitle" in colored

        print_banner("test subtitle", color=False)
        out = capsys.readouterr().out
        assert "(o)" in out
        assert "test subtitle" in out
