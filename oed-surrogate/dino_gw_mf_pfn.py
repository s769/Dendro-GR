#!/usr/bin/env python3
"""DI-GW-MF-PFN: Derivative-Informed Multifidelity Transformer Neural Process
(Integrating UT Austin OPTIMUS DINO — O'Leary-Roseberry, Chen, Villa, Ghattas 2024 — into GW-MF-PFN v2!)

Core OPTIMUS DINO insight applied to Gravitational-Wave Surrogates & Bayesian Inference:
  - A surrogate trained purely on waveform values ||h - h_hat|| can still have noisy/biased
    input derivatives d(h_hat)/d(theta), which shifts the maximum-likelihood peak (grad log L = 0)
    and distorts posterior curvature during continuous MCMC!
  - Using exact zero-leakage synthetic GR + non-stationary universes (ZERO SXS/RIT data!), we
    compute exact ground-truth parameter Jacobians d(Z_f)/d(theta_5) AND d(Z_eob)/d(theta_5), and
    train DI-GW-MF-PFN with the exact chain-rule total-derivative Sobolev/DINO loss:
        d(mu)/d(theta) = grad_{x_q}(mu) . (dx_q / dtheta) + (dmu / dy_eob) . (dy_eob / dtheta)
        L_DINO = L_NLL + 0.20*L_NR + 0.35*L_IMBUE + lambda_J * SmoothL1(dmu/dtheta, dy_true/dtheta)
  - Crucially: when IMBUE shuts down EOB in Regime III (alpha_rel -> 0), dmu/dy_eob -> 0 so
    broken EOB derivatives NEVER poison the pure-NR Jacobian d(y_nr)/d(theta)!

Direct Head-to-Head Verification (100% Zero-Shot on Real SXS + RIT):
  1. Held-out real SXS+RIT Waveform Accuracy AND Directional Derivative (Slope) Accuracy
  2. Unified Fused GP (+) DI-GW-MF-PFN (Product-of-Experts) across Dataset 1A & Dataset 2
  3. Continuous 9D 2-Detector (H1+L1) 8-Mode MCMC on the 4 Extreme High-q / High-e Events
     (testing whether DINO Jacobian regularization reduces Regime-III eccentricity bias & boosts coverage!)
"""
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/campaign-notes")
sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/oed-surrogate")
from transformer_gp import MultiModeEccSVDBasis
from run_continuous_mcmc_pe import TwoDetectorWhittleLikelihood, run_emcee_continuous_9d
from benchmark_sota_unbiased import MultiChannelFineGP, MultiChannelMFGP, load_all_datasets, gpu_mm_batch_pairwise
from gw_mf_pfn import CKPT_PATH, GWMFPFN, load_pretrained_pfn, GWMFPFNPredictor, GWMFPFNResidual3BlockMFGP
from polar_nonmyopic_oed import POLAR_CKPT, POLARPolicyHead, run_polar_real_event
from ablation_and_fusion import FusedGPMFPFN

OED_ROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_eccentric")
DINO_CKPT = OED_ROOT / "di_gw_mf_pfn_v2.pt"


# ---------------------------------------------------------------------------
# 1. Zero-Leakage Synthetic GR + Non-Stationary Prior WITH EXACT JACOBIANS!
#    Computes exact dZ_f / dtheta_5, dZ_eob / dtheta_5, and manifold tangent dx_7 / dtheta_5!
# ---------------------------------------------------------------------------

def _eval_gr_channels(q, chi_eff, chi_a, ex, ey, phys):
    """Vectorized evaluation of one randomized GR universe at arbitrary (q, chi_eff, chi_a, ex, ey)
    so exact central finite-difference Jacobians wrt the 5 independent physical params take ~2 ms!"""
    eta = q / ((1.0 + q) ** 2)
    dm = (q - 1.0) / (1.0 + q)
    e_amp = np.sqrt(ex * ex + ey * ey + 1e-10)
    l_ref = np.arctan2(ey, ex)
    X = np.column_stack([np.log(q), eta, chi_eff, chi_a, ex, ey, e_amp])

    u = phys["u"]; ipk = phys["ipk"]; i500 = phys["i500"]; du = phys["du"]
    t0 = (18.0 * (1.0 - 0.35 * chi_eff) * (1.0 + 0.5 * (0.25 - eta)))[:, None]
    tau_pos = np.maximum(-u[None, :], 0.0) + t0
    om_insp = 0.28 * phys["c_chirp"] * ((4.0 * eta[:, None] * tau_pos / 25.0) ** (-0.375)) * (1.0 + 0.15 * phys["c_spin"] * chi_eff[:, None])
    om_qnm = (0.37 + 0.18 * chi_eff[:, None] + 0.45 * eta[:, None]) * phys["c_qnm"]
    sig_m = 1.0 / (1.0 + np.exp(-(u[None, :] + 10.0) / 14.0))
    om_sec = (1.0 - sig_m) * np.minimum(om_insp, om_qnm) + sig_m * om_qnm

    om_ratio = np.clip(om_sec[:, i500 : i500 + 1] / np.maximum(om_sec, 1e-4), 0.15, 2.5)
    e_t = np.clip(e_amp[:, None] * (om_ratio ** (0.65 * phys["c_ecc_rad"])) * (1.0 - 0.55 * sig_m), 0.0, 0.80)

    om_rad = om_sec * np.clip(1.0 - 0.22 * phys["c_periastron"] * (om_sec ** (2.0 / 3.0)), 0.35, 0.98)
    l_int = np.cumsum(om_rad, axis=1) * du
    l_u = l_ref[:, None] + (l_int - l_int[:, i500 : i500 + 1])

    ecc_fac = ((1.0 + e_t * np.cos(l_u)) ** 2) / np.maximum((1.0 - e_t ** 2) ** 1.5, 0.15)
    ecc_mod = 1.0 + (ecc_fac - 1.0) * (1.0 - 0.85 * sig_m)
    om_inst = om_sec * np.clip(ecc_mod, 0.25, 4.5)

    P22_raw = 2.0 * np.cumsum(om_inst, axis=1) * du
    P22_raw -= P22_raw[:, ipk : ipk + 1]
    X_std = (X - phys["mu_x0"]) / phys["sd_x0"]
    sf_coeff = np.tanh(X_std @ phys["w_sf"]) * (1.0 + 1.5 * e_amp[:, None] + 0.25 * q[:, None])
    P22_f = P22_raw + np.einsum("nk,tk->nt", sf_coeff, phys["sf_basis"])
    P22_f -= P22_f[:, ipk : ipk + 1]

    mrg_bump = 1.0 + (0.65 * phys["c_mrg_amp"] + phys["c_mrg_ecc"] * e_amp[:, None] * np.cos(l_u[:, ipk : ipk + 1])) * np.exp(-((u[None, :] / 38.0) ** 2))
    rd_decay = np.where(u[None, :] > 0.0, np.exp(-u[None, :] / (13.0 + 4.0 * chi_eff[:, None])), 1.0)
    A22_f = eta[:, None] * (np.maximum(om_inst, 1e-4) ** (2.0 / 3.0)) * mrg_bump * rd_decay

    v_orb = np.maximum(om_inst, 1e-4) ** (1.0 / 3.0)
    s_u = u[None, :] / 1200.0
    h33 = phys["c_hm33"] * dm[:, None] * v_orb * A22_f * np.exp(1j * (0.35 + 0.3 * e_t * np.sin(l_u) + 0.1 * dm[:, None] * s_u))
    h21 = phys["c_hm21"] * (dm[:, None] - 0.7 * chi_a[:, None] * v_orb) * v_orb * A22_f * np.exp(1j * (0.78 - 0.25 * e_t * np.sin(l_u) + 0.15 * chi_a[:, None] * s_u))
    h44 = phys["c_hm44"] * (1.0 - 3.0 * eta[:, None]) * (v_orb ** 2) * A22_f * np.exp(1j * (0.20 + 0.4 * e_t * np.sin(l_u)))
    HM_f = np.concatenate([h21.real, h21.imag, h33.real, h33.imag, h44.real, h44.imag], axis=1)

    # Smooth Tier-0 EOB (with deterministic breakdown above e_crit so EOB Jacobian is exact!)
    if phys["eob_avail"]:
        excess_e = np.maximum(0.0, e_amp - phys["e_crit"])
        fail_fac = 1.0 / (1.0 + np.exp(-(e_amp - phys["e_crit"]) / 0.03))
        dP_e = (
            phys["q_err"] * (q[:, None] ** 1.2) * (0.2 + e_amp[:, None]) * (s_u + 0.5 * s_u ** 2) * 12.0
            + phys["eob_amp_fail"] * (excess_e[:, None] * 18.0 + fail_fac[:, None] * 2.5) * np.sin(3.5 * s_u + phys["eob_ph_fail"])
            + phys["eob_glob_err"] * s_u
        )
        P22_e = P22_f + dP_e
        P22_e -= P22_e[:, ipk : ipk + 1]
        A22_e = A22_f * np.clip(1.0 + 0.03 * phys["q_err"] * q[:, None] - 0.35 * fail_fac[:, None] * np.exp(-((u[None, :] / 150.0) ** 2)), 0.2, 2.0)
        HM_e = HM_f * np.clip(1.0 - 0.04 * (q[:, None] / 10.0) - 0.45 * fail_fac[:, None], 0.1, 2.0)
    else:
        P22_e = np.zeros_like(P22_f); A22_e = np.zeros_like(A22_f); HM_e = np.zeros_like(HM_f)
    return X, A22_f, P22_f, HM_f, A22_e, P22_e, HM_e


def generate_gr_universe_with_jac(rng, n_pts=128):
    """Return (X, Ze, Zc, Zf, dZf_dth5, dZe_dth5, dx7_dth5, eob_avail) with exact 5D physical Jacobians!"""
    q = np.exp(rng.uniform(0.0, math.log(14.0), n_pts))
    if rng.random() < 0.35:
        q_c = math.exp(rng.uniform(0.0, math.log(12.0)))
        q = np.clip(q_c * np.exp(rng.normal(0.0, rng.uniform(0.15, 0.55), n_pts)), 1.0, 14.0)
    s1z = rng.uniform(-0.85, 0.85, n_pts); s2z = rng.uniform(-0.85, 0.85, n_pts)
    if rng.random() < 0.45:
        m = rng.random(n_pts) < 0.7; s1z[m] = 0.0; s2z[m] = 0.0
    e_amp = np.clip(np.abs(rng.normal(0.0, rng.uniform(0.12, 0.32), n_pts)), 0.008, 0.65)
    if rng.random() < 0.30:
        e_amp = np.clip(rng.uniform(0.10, 0.60, n_pts), 0.01, 0.65)
    l_ref = rng.uniform(-math.pi, math.pi, n_pts)
    ex, ey = e_amp * np.cos(l_ref), e_amp * np.sin(l_ref)
    chi_eff = (q * s1z + s2z) / (1.0 + q); chi_a = 0.5 * (s1z - s2z)
    eta = q / ((1.0 + q) ** 2)
    X0 = np.column_stack([np.log(q), eta, chi_eff, chi_a, ex, ey, e_amp])

    u = np.linspace(-1200.0, 60.0, 128, dtype=np.float64)
    s_u = u / 1200.0
    phys = {
        "u": u, "ipk": int(np.argmin(np.abs(u))), "i500": int(np.argmin(np.abs(u + 500.0))), "du": float(u[1] - u[0]),
        "c_chirp": rng.uniform(0.85, 1.18), "c_spin": rng.uniform(0.25, 0.65),
        "c_ecc_rad": rng.uniform(1.1, 2.2), "c_periastron": rng.uniform(0.6, 1.8),
        "c_mrg_amp": rng.uniform(0.80, 1.25), "c_mrg_ecc": rng.uniform(-0.45, 0.45), "c_qnm": rng.uniform(0.85, 1.20),
        "c_hm33": rng.uniform(0.75, 1.30), "c_hm21": rng.uniform(0.75, 1.30), "c_hm44": rng.uniform(0.75, 1.30),
        "w_sf": rng.normal(0.0, 0.35, size=(7, 3)),
        "mu_x0": X0.mean(0, keepdims=True), "sd_x0": X0.std(0, keepdims=True) + 0.15,
        "sf_basis": np.stack([s_u, s_u ** 2, np.exp(-((u / 120.0) ** 2)) - 1.0], axis=-1),
        "eob_avail": bool(rng.random() < 0.80), "e_crit": rng.uniform(0.14, 0.32),
        "q_err": rng.uniform(0.002, 0.015), "eob_amp_fail": rng.normal(0.0, 1.0),
        "eob_ph_fail": rng.uniform(0.0, 6.28), "eob_glob_err": (rng.normal(0.0, 2.0) if rng.random() < 0.12 else 0.0),
    }

    X, A22_f, P22_f, HM_f, A22_e, P22_e, HM_e = _eval_gr_channels(q, chi_eff, chi_a, ex, ey, phys)

    # Randomized coarse-NR warp (identical physics to synthetic_gw_prior.py!)
    coarse_kind = rng.choice(["smooth_amr", "nonsmooth_amr", "lev_lo_jitter"], p=[0.50, 0.25, 0.25])
    r0 = rng.uniform(0.002, 0.009) * rng.choice([-1.0, 1.0])
    rate = r0 * (1.0 + rng.uniform(0.1, 0.5) * (q - 1.0) + rng.uniform(0.5, 2.5) * e_amp - 0.25 * chi_eff)
    if coarse_kind == "nonsmooth_amr":
        rate = np.where(q > rng.uniform(2.5, 7.0), -rate, rate) + rng.normal(0.0, abs(r0) * 0.35, n_pts)
    elif coarse_kind == "lev_lo_jitter":
        rate = rate * 0.3 + rng.normal(0.0, 0.002, n_pts)
    P22_c, A22_c, HM_c = np.empty_like(P22_f), np.empty_like(A22_f), np.empty_like(HM_f)
    damp_s = rng.uniform(0.005, 0.03); eph_s = rng.uniform(0.1, 0.45)
    for i in range(n_pts):
        tau = np.clip(u + (rate[i] * 1200.0) * (s_u + 0.25 * s_u ** 2), u[0], u[-1])
        ad = 1.0 - damp_s * (1.0 + 0.15 * q[i]) * np.exp(-((u / 400.0) ** 2))
        P22_c[i] = np.interp(tau, u, P22_f[i]) + eph_s * e_amp[i] * np.sin(2.0 * math.pi * u / 280.0) * np.clip(-u / 600.0, 0.0, 1.0)
        P22_c[i] -= P22_c[i, phys["ipk"]]
        A22_c[i] = np.interp(tau, u, A22_f[i]) * ad
        for ch in range(6):
            s0, s1 = ch * len(u), (ch + 1) * len(u)
            HM_c[i, s0:s1] = np.interp(tau, u, HM_f[i, s0:s1]) * ad

    # Fixed per-channel SVD basis (encode base + perturbed points cleanly!)
    proj_info = []
    mf, mc, me = [], [], []
    for (Af, Ac, Ae, kk) in [(A22_f, A22_c, A22_e, 5), (P22_f, P22_c, P22_e, 7), (HM_f, HM_c, HM_e, 4)]:
        mu = Af.mean(0, keepdims=True)
        _, _, Vt = np.linalg.svd(Af - mu, full_matrices=False)
        V = Vt[: min(kk, Vt.shape[0])]
        cf = (Af - mu) @ V.T
        sd = np.maximum(cf.std(0, keepdims=True), 1e-4)
        sgn = rng.choice([-1.0, 1.0], size=(1, V.shape[0]))
        mf.append((cf / sd) * sgn)
        mc.append((((Ac - mu) @ V.T) / sd) * sgn)
        me.append((((Ae - mu) @ V.T) / sd) * sgn if phys["eob_avail"] else np.zeros_like(cf))
        proj_info.append((mu, V, sd, sgn))

    def encode_triplet(A_, P_, H_):
        out_l = []
        for arr, (mu, V, sd, sgn) in zip((A_, P_, H_), proj_info):
            out_l.append((((arr - mu) @ V.T) / sd) * sgn)
        return np.hstack(out_l)

    Zf = np.hstack(mf).astype(np.float32)  # (N, 16)
    Zc = np.hstack(mc).astype(np.float32)
    Ze = np.hstack(me).astype(np.float32)
    M = Zf.shape[1]

    # Exact central finite-difference Jacobians wrt the 5 independent physical params [log_q, chi_eff, chi_a, ex, ey]!
    lq = np.log(q)
    eps5 = [2e-3, 2e-3, 2e-3, 1.5e-3, 1.5e-3]
    dZf = np.zeros((n_pts, M, 5), dtype=np.float32)
    dZe = np.zeros((n_pts, M, 5), dtype=np.float32)
    for k, h in enumerate(eps5):
        p_args = [lq.copy(), chi_eff.copy(), chi_a.copy(), ex.copy(), ey.copy()]
        m_args = [lq.copy(), chi_eff.copy(), chi_a.copy(), ex.copy(), ey.copy()]
        p_args[k] += h; m_args[k] -= h
        _, Afp, Pfp, Hfp, Aep, Pep, Hep = _eval_gr_channels(np.exp(p_args[0]), p_args[1], p_args[2], p_args[3], p_args[4], phys)
        _, Afm, Pfm, Hfm, Aem, Pem, Hem = _eval_gr_channels(np.exp(m_args[0]), m_args[1], m_args[2], m_args[3], m_args[4], phys)
        dZf[:, :, k] = ((encode_triplet(Afp, Pfp, Hfp) - encode_triplet(Afm, Pfm, Hfm)) / (2.0 * h)).astype(np.float32)
        if phys["eob_avail"]:
            dZe[:, :, k] = ((encode_triplet(Aep, Pep, Hep) - encode_triplet(Aem, Pem, Hem)) / (2.0 * h)).astype(np.float32)

    # Exact analytical 7x5 manifold Jacobian dx_7 / dtheta_5 at every point!
    # x_7 = [log_q, eta(log_q), chi_eff, chi_a, ex, ey, hypot(ex, ey)]
    T = np.zeros((n_pts, 7, 5), dtype=np.float32)
    T[:, 0, 0] = 1.0
    T[:, 1, 0] = (eta * (1.0 - q) / (1.0 + q)).astype(np.float32)
    T[:, 2, 1] = 1.0
    T[:, 3, 2] = 1.0
    T[:, 4, 3] = 1.0
    T[:, 5, 4] = 1.0
    e_s = np.sqrt(ex * ex + ey * ey + 1e-10)
    T[:, 6, 3] = (ex / e_s).astype(np.float32)
    T[:, 6, 4] = (ey / e_s).astype(np.float32)
    return X.astype(np.float32), Ze, Zc, Zf, dZf, dZe, T, phys["eob_avail"]


def generate_rff_task_with_jac(rng, n_pts=128, n_modes=12):
    """Non-stationary warped 7D RFF MF task with 100% exact analytical 5D physical Jacobians!"""
    q = np.exp(rng.uniform(0.0, math.log(14.0), n_pts))
    s1z = rng.uniform(-0.85, 0.85, n_pts) * (rng.random(n_pts) > 0.4)
    s2z = rng.uniform(-0.85, 0.85, n_pts) * (rng.random(n_pts) > 0.4)
    e_amp = np.clip(np.abs(rng.normal(0.0, rng.uniform(0.12, 0.35), n_pts)), 0.008, 0.65)
    l_ref = rng.uniform(-math.pi, math.pi, n_pts)
    ex, ey = e_amp * np.cos(l_ref), e_amp * np.sin(l_ref)
    eta = q / ((1.0 + q) ** 2)
    chi_eff, chi_a = (q * s1z + s2z) / (1.0 + q), 0.5 * (s1z - s2z)
    X = np.column_stack([np.log(q), eta, chi_eff, chi_a, ex, ey, e_amp])
    mu_x = X.mean(0, keepdims=True); sd_x = np.maximum(X.std(0, keepdims=True), 0.15)
    Xn = (X - mu_x) / sd_x

    ard = np.exp(rng.uniform(-0.6, 1.4, size=(1, 7)))
    warp_p = rng.uniform(0.0, 0.65)
    W_w = rng.normal(0.0, 0.4, size=(7, 7))
    n_rf = 48
    W_f = rng.normal(0.0, 1.0, size=(7, n_rf))
    b_f = rng.uniform(0.0, 2.0 * math.pi, size=(1, n_rf))
    C_f = rng.normal(0.0, 1.0, size=(n_rf, n_modes))

    def eval_f(Xa):
        Xan = (Xa - mu_x) / sd_x
        Xw = Xan / ard + warp_p * np.tanh(Xan @ W_w)
        return (math.sqrt(2.0 / n_rf) * np.cos(Xw @ W_f + b_f)) @ C_f

    Zf_raw = eval_f(X)
    mu_z, sd_z = Zf_raw.mean(0, keepdims=True), Zf_raw.std(0, keepdims=True) + 1e-4
    Zf = (Zf_raw - mu_z) / sd_z

    # Coarse discrepancy
    W_d = rng.normal(0.0, rng.uniform(0.3, 1.2), size=(7, 32))
    b_d = rng.uniform(0.0, 2.0 * math.pi, size=(1, 32))
    delta = math.sqrt(2.0 / 32.0) * np.cos(Xn @ W_d + b_d) @ rng.normal(0.0, 1.0, size=(32, n_modes))
    delta /= (delta.std(0, keepdims=True) + 1e-4)
    gamma_s = 10.0 ** rng.uniform(-1.7, -0.45, size=(1, n_modes))
    ns_amp = 1.0 + rng.uniform(0.0, 1.5) * e_amp[:, None] + rng.uniform(0.0, 0.15) * q[:, None]
    Zc = Zf + gamma_s * ns_amp * delta + rng.normal(0.0, 0.015, size=Zf.shape)

    # Tier-0 EOB
    eob_avail = bool(rng.random() < 0.80)
    e_crit = rng.uniform(0.12, 0.35)
    W_e = rng.normal(0.0, rng.uniform(0.5, 1.4), size=(7, 32))
    b_e = rng.uniform(0.0, 2.0 * math.pi, size=(1, 32))
    C_e = rng.normal(0.0, 1.0, size=(32, n_modes))
    base_e = 10.0 ** rng.uniform(-2.0, -0.7, size=(1, n_modes))
    crash_a = rng.uniform(0.8, 2.8)
    ee_raw = math.sqrt(2.0 / 32.0) * np.cos(Xn @ W_e + b_e) @ C_e
    sd_ee = ee_raw.std(0, keepdims=True) + 1e-4

    def eval_eob(Xa):
        if not eob_avail:
            return np.zeros((len(Xa), n_modes))
        Xan = (Xa - mu_x) / sd_x
        zf_a = (eval_f(Xa) - mu_z) / sd_z
        ee = (math.sqrt(2.0 / 32.0) * np.cos(Xan @ W_e + b_e) @ C_e) / sd_ee
        crash = 1.0 / (1.0 + np.exp(-(Xa[:, 6:7] - e_crit) / 0.035))
        return zf_a + (base_e + crash_a * crash) * ee

    Ze = eval_eob(X)

    # Exact central FD Jacobians wrt 5D physical params
    lq = np.log(q); h = 1.5e-3
    dZf = np.zeros((n_pts, n_modes, 5), dtype=np.float32)
    dZe = np.zeros((n_pts, n_modes, 5), dtype=np.float32)
    for k in range(5):
        pa = [lq.copy(), chi_eff.copy(), chi_a.copy(), ex.copy(), ey.copy()]
        ma = [lq.copy(), chi_eff.copy(), chi_a.copy(), ex.copy(), ey.copy()]
        pa[k] += h; ma[k] -= h
        qp, qm = np.exp(pa[0]), np.exp(ma[0])
        Xp = np.column_stack([pa[0], qp / ((1 + qp) ** 2), pa[1], pa[2], pa[3], pa[4], np.sqrt(pa[3]**2 + pa[4]**2 + 1e-10)])
        Xm = np.column_stack([ma[0], qm / ((1 + qm) ** 2), ma[1], ma[2], ma[3], ma[4], np.sqrt(ma[3]**2 + ma[4]**2 + 1e-10)])
        dZf[:, :, k] = (((eval_f(Xp) - eval_f(Xm)) / sd_z) / (2.0 * h)).astype(np.float32)
        if eob_avail:
            dZe[:, :, k] = ((eval_eob(Xp) - eval_eob(Xm)) / (2.0 * h)).astype(np.float32)

    T = np.zeros((n_pts, 7, 5), dtype=np.float32)
    T[:, 0, 0] = 1.0; T[:, 1, 0] = (eta * (1.0 - q) / (1.0 + q)).astype(np.float32)
    T[:, 2, 1] = 1.0; T[:, 3, 2] = 1.0; T[:, 4, 3] = 1.0; T[:, 5, 4] = 1.0
    es_ = np.sqrt(ex * ex + ey * ey + 1e-10)
    T[:, 6, 3] = (ex / es_).astype(np.float32); T[:, 6, 4] = (ey / es_).astype(np.float32)
    return X.astype(np.float32), Ze.astype(np.float32), Zc.astype(np.float32), Zf.astype(np.float32), dZf, dZe, T, eob_avail


def build_dino_pretraining_pool(n_gr=700, n_gp=450, n_pts=128, seed=9090):
    rng = np.random.default_rng(seed)
    t0 = time.time()
    tasks = []
    for _ in range(n_gr):
        tasks.append(generate_gr_universe_with_jac(rng, n_pts=n_pts))
    for _ in range(n_gp):
        tasks.append(generate_rff_task_with_jac(rng, n_pts=n_pts, n_modes=12))
    nm = sum(t[3].shape[1] for t in tasks)
    print(f"Built zero-leakage DINO Jacobian synthetic pool: {len(tasks)} universes ({nm:,} modes w/ exact 5D Jacobians) in {time.time()-t0:.1f}s!", flush=True)
    return tasks


def sample_dino_batch(tasks, batch_size, rng, device):
    nc = 0 if rng.random() < 0.08 else int(rng.integers(10, 96))
    nf = int(rng.integers(4, 24)) if nc == 0 else int(rng.integers(2, min(24, nc)))
    nq = 28
    nested = (nc > 0) and bool(rng.random() < 0.80)

    Xc_b = np.zeros((batch_size, nc + nf, 7), dtype=np.float32)
    Yc_b = np.zeros((batch_size, nc + nf, 1), dtype=np.float32)
    Ye_c_b = np.zeros((batch_size, nc + nf, 1), dtype=np.float32)
    Fc_b = np.zeros((batch_size, nc + nf, 1), dtype=np.float32)
    He_c_b = np.zeros((batch_size, nc + nf, 1), dtype=np.float32)

    Xq_b = np.zeros((batch_size, nq, 7), dtype=np.float32)
    Yq_b = np.zeros((batch_size, nq), dtype=np.float32)
    Ye_q_b = np.zeros((batch_size, nq, 1), dtype=np.float32)
    Fq_b = np.zeros((batch_size, nq, 1), dtype=np.float32)
    He_q_b = np.zeros((batch_size, nq, 1), dtype=np.float32)
    # Exact scaled Jacobians wrt standardized 5D params (theta_std = theta / sd_th)!
    dYq_b = np.zeros((batch_size, nq, 5), dtype=np.float32)
    dYeq_b = np.zeros((batch_size, nq, 5), dtype=np.float32)
    Tq_b = np.zeros((batch_size, nq, 7, 5), dtype=np.float32)
    has_jac_b = np.zeros((batch_size, nq), dtype=np.float32)

    n_tasks = len(tasks)
    for b in range(batch_size):
        X, Ze, Zc, Zf, dZf, dZe, T, eob_avail = tasks[int(rng.integers(0, n_tasks))]
        N, M = Zf.shape
        d = int(rng.integers(0, M))
        perm = rng.permutation(N)
        idx_c = perm[:nc]
        idx_f = idx_c[:nf] if nested else perm[nc : nc + nf]
        rem = [i for i in perm if i not in set(idx_f)]
        idx_q = rng.choice(rem if len(rem) >= nq else N, size=nq, replace=(len(rem) < nq))

        X_ctx_raw = np.vstack([X[idx_c], X[idx_f]])
        mu_x = X_ctx_raw.mean(0, keepdims=True)
        sd_x = np.maximum(X_ctx_raw.std(0, keepdims=True), 0.15)  # (1, 7)
        # Characteristic std of the 5 physical params [log_q, chi_eff, chi_a, ex, ey] = sd_x[:, [0,2,3,4,5]]
        sd_th = sd_x[0, [0, 2, 3, 4, 5]]  # (5,)

        y_ctx_raw = np.concatenate([Zc[idx_c, d], Zf[idx_f, d]])
        mu_y = float(y_ctx_raw.mean())
        sd_y = float(max(y_ctx_raw.std(), 1e-3))
        sgn = 1.0 if rng.random() < 0.5 else -1.0

        use_eob = eob_avail and (rng.random() < 0.65)
        Xc_b[b] = (X_ctx_raw - mu_x) / sd_x
        Yc_b[b, :, 0] = sgn * (y_ctx_raw - mu_y) / sd_y
        Fc_b[b, :nc, 0] = 0.0; Fc_b[b, nc:, 0] = 1.0
        if use_eob:
            ye_c_raw = np.concatenate([Ze[idx_c, d], Ze[idx_f, d]])
            Ye_c_b[b, :, 0] = sgn * (ye_c_raw - mu_y) / sd_y
            He_c_b[b, :, 0] = 1.0

        Xq_b[b] = (X[idx_q] - mu_x) / sd_x
        is_fine_q = rng.random() < 0.85
        yq_raw = Zf[idx_q, d] if is_fine_q else Zc[idx_q, d]
        Yq_b[b] = sgn * (yq_raw - mu_y) / sd_y
        Fq_b[b, :, 0] = 1.0 if is_fine_q else 0.0
        if use_eob:
            Ye_q_b[b, :, 0] = sgn * (Ze[idx_q, d] - mu_y) / sd_y
            He_q_b[b, :, 0] = 1.0

        # Exact Jacobian scaling to standardized (Xq, Yq) coordinates:
        # d(x_std_i) / d(th_std_k) = T_{i,k} * (sd_th_k / sd_x_i)
        # d(y_std)   / d(th_std_k) = sgn * (dZ / dth_k) * (sd_th_k / sd_y)
        if is_fine_q:
            Tq_b[b] = T[idx_q] * (sd_th[None, None, :] / sd_x[0, :, None])
            dYq_b[b] = sgn * dZf[idx_q, d, :] * (sd_th[None, :] / sd_y)
            if use_eob:
                dYeq_b[b] = sgn * dZe[idx_q, d, :] * (sd_th[None, :] / sd_y)
            has_jac_b[b] = 1.0

    to_t = lambda a: torch.tensor(a, dtype=torch.float32, device=device)
    return (
        to_t(Xc_b), to_t(Yc_b), to_t(Ye_c_b), to_t(Fc_b), to_t(He_c_b),
        to_t(Xq_b), to_t(Yq_b), to_t(Ye_q_b), to_t(Fq_b), to_t(He_q_b),
        to_t(dYq_b), to_t(dYeq_b), to_t(Tq_b), to_t(has_jac_b),
    )


def train_dino_pfn(n_steps=2800, batch_size=48, lambda_j=0.25, device="cuda"):
    """Fine-tune GW-MF-PFN v2 with OPTIMUS DINO exact total-derivative Sobolev loss on fresh synthetic GR universes!"""
    t0 = time.time()
    print("=" * 116, flush=True)
    print(f"TRAINING DI-GW-MF-PFN (OPTIMUS DINO JACOBIAN LOSS, lambda_J={lambda_j}, steps={n_steps}, ZERO SXS/RIT!)", flush=True)
    print("=" * 116, flush=True)
    tasks = build_dino_pretraining_pool(n_gr=700, n_gp=450, n_pts=128, seed=9090)

    # Start from zero-leakage synthetic GW-MF-PFN v2 weights for clean 1:1 ablation!
    ck = torch.load(CKPT_PATH, map_location=device, weights_only=True)
    model = GWMFPFN(**ck["cfg"], dropout=0.04).to(device)
    model.load_state_dict(ck["state_dict"])

    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-5)
    rng = np.random.default_rng(2027)

    model.train()
    ema_nll, ema_j = None, None
    for step in range(1, n_steps + 1):
        Xc, Yc, Ye_c, Fc, He_c, Xq, Yq, Ye_q, Fq, He_q, dYq, dYeq, Tq, hjac = sample_dino_batch(tasks, batch_size, rng, device)
        Xq = Xq.detach().requires_grad_(True)
        Ye_q = Ye_q.detach().requires_grad_(True)

        mu, sig, rel, _, y_nr, sig_nr, rel_logit = model(
            Xc, Yc, Ye_c, Fc, He_c, Xq, Ye_q, Fq, He_q, return_aux=True
        )
        # Exact total physical Jacobian d(mu)/d(theta_5) in ONE autograd call!
        g_x, g_ye = torch.autograd.grad(mu.sum(), (Xq, Ye_q), create_graph=True)
        # g_x: (B, Nq, 7), Tq: (B, Nq, 7, 5) -> dmu_dth: (B, Nq, 5)
        dmu_dth = torch.einsum("bni,bnik->bnk", g_x, Tq) + g_ye * dYeq

        err2 = (Yq - mu) ** 2
        nll = 0.5 * (err2 / (sig ** 2) + 2.0 * torch.log(sig))
        nll_nr = 0.5 * (((Yq - y_nr) ** 2) / (sig_nr ** 2) + 2.0 * torch.log(sig_nr))

        eob_m = He_q.squeeze(-1) > 0.5
        loss_rel = torch.tensor(0.0, device=device)
        if torch.any(eob_m):
            r_tgt = torch.exp(-0.5 * (torch.abs(Ye_q.squeeze(-1)[eob_m].detach() - Yq[eob_m]) / 0.35) ** 2)
            loss_rel = F.binary_cross_entropy_with_logits(rel_logit[eob_m], r_tgt)

        # OPTIMUS DINO Jacobian loss (clamped gently at +-10 to guard steep merger singular points!)
        jm = hjac > 0.5
        if torch.any(jm):
            d_pred = torch.clamp(dmu_dth[jm], -15.0, 15.0)
            d_true = torch.clamp(dYq[jm], -15.0, 15.0)
            loss_dino = F.smooth_l1_loss(d_pred, d_true, beta=0.5)
        else:
            loss_dino = torch.tensor(0.0, device=device)

        loss = (
            torch.mean(nll)
            + 0.20 * torch.mean(nll_nr)
            + 0.35 * loss_rel
            + 0.15 * torch.mean(F.smooth_l1_loss(mu, Yq, beta=0.15))
            + lambda_j * loss_dino
        )

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()
        sched.step()

        nv = float(torch.mean(nll).item()); jv = float(loss_dino.item())
        ema_nll = nv if ema_nll is None else 0.95 * ema_nll + 0.05 * nv
        ema_j = jv if ema_j is None else 0.95 * ema_j + 0.05 * jv
        if step % 400 == 0 or step == 1:
            print(f"  step {step:4d}/{n_steps} | NLL={ema_nll:+.4f} | DINO_Jac_Loss={ema_j:.4f} | lr={sched.get_last_lr()[0]:.2e} | t={time.time()-t0:.1f}s", flush=True)

    model.eval()
    torch.save({"state_dict": model.state_dict(), "cfg": ck["cfg"], "version": "2-DINO", "ema_nll": ema_nll, "ema_j": ema_j}, DINO_CKPT)
    print(f"Saved DI-GW-MF-PFN checkpoint -> {DINO_CKPT} (t={time.time()-t0:.1f}s)", flush=True)
    return model


# ---------------------------------------------------------------------------
# 2. Head-to-Head Verification: GW-MF-PFN v2 (Value-Only) vs DI-GW-MF-PFN (DINO!)
#    Tests: (A) Real SXS+RIT Surrogate & Slope Accuracy, (B) PoE Fusion, (C) Continuous 9D MCMC!
# ---------------------------------------------------------------------------

def verify_dino_vs_value(m_val, m_dino, device="cuda"):
    sxs, comb = load_all_datasets()
    out = {"cv_ablation": {}, "slope_audit": {}, "mcmc_9d": {}}

    # A. Axis 1 CV + Unified PoE Fusion on Dataset 1A & Dataset 2 (Mod 120c+20f)
    print("\n" + "=" * 116, flush=True)
    print("VERIFICATION A: VALUE-ONLY GW-MF-PFN v2 vs DERIVATIVE-INFORMED DI-GW-MF-PFN (100% ZERO-SHOT SXS & SXS+RIT)", flush=True)
    print("=" * 116, flush=True)
    for dname, data, ckey in [("SXS_1A", sxs, "H_lo"), ("SXS_RIT_2", comb, "H_amr")]:
        X, th5, H_hi, H_c, H_eob = data["feat7"], data["theta5"], data["H_hi"], data[ckey], data["H_eob"]
        qs, es = th5[:, 0], np.hypot(th5[:, 3], th5[:, 4])
        N = len(X)
        order = np.argsort(10.0 * (qs >= 5.5) + es + 0.05 * qs)
        folds = [order[k::5] for k in range(5)]
        rng = np.random.default_rng(2026 + 120)
        models = ["3T PFN v2 (Value)", "3T DI-PFN (DINO!)", "3T Fused GP+PFN v2", "3T Fused GP+DI-PFN"]
        mm = {k: np.zeros(N) for k in models}
        # Also measure directional slope accuracy on real close test pairs!
        slope_err_v, slope_err_d, slope_err_g = [], [], []
        for fk in range(5):
            te = folds[fk]; tr = np.setdiff1d(np.arange(N), te)
            basis = MultiModeEccSVDBasis(16, 16, 18).fit(np.vstack([H_c[tr], H_hi[tr]]))
            slices = [(0, basis.ka), (basis.ka, basis.ka + basis.kp), (basis.ka + basis.kp, basis.ka + basis.kp + basis.kh)]
            Yc, Yf, Ze = basis.encode(H_c), basis.encode(H_hi), basis.encode(H_eob)
            perm = rng.permutation(tr); ic, ifi = perm[:120], perm[:20]

            pv = GWMFPFNPredictor(m_val, device=device).fit(X[ic], Yc[ic], X[ifi], Yf[ifi], Ye_c=Ze[ic], Ye_f=Ze[ifi])
            pd = GWMFPFNPredictor(m_dino, device=device).fit(X[ic], Yc[ic], X[ifi], Yf[ifi], Ye_c=Ze[ic], Ye_f=Ze[ifi])
            fv = FusedGPMFPFN(m_val, slices, basis.mode_energy, device=device).fit(X[ic], Yc[ic], X[ifi], Yf[ifi], Ye_c=Ze[ic], Ye_f=Ze[ifi])
            fd = FusedGPMFPFN(m_dino, slices, basis.mode_energy, device=device).fit(X[ic], Yc[ic], X[ifi], Yf[ifi], Ye_c=Ze[ic], Ye_f=Ze[ifi])

            zv = pv.predict_fine(X[te], Ye_te=Ze[te])[0]
            zd = pd.predict_fine(X[te], Ye_te=Ze[te])[0]
            zfv = fv.predict_fine(X[te], Ye_te=Ze[te])[0]
            zfd = fd.predict_fine(X[te], Ye_te=Ze[te])[0]
            mm[models[0]][te] = gpu_mm_batch_pairwise(basis.decode(zv), H_hi[te], device)
            mm[models[1]][te] = gpu_mm_batch_pairwise(basis.decode(zd), H_hi[te], device)
            mm[models[2]][te] = gpu_mm_batch_pairwise(basis.decode(zfv), H_hi[te], device)
            mm[models[3]][te] = gpu_mm_batch_pairwise(basis.decode(zfd), H_hi[te], device)

            # Secant / Directional Derivative Accuracy on closest pairs inside held-out fold!
            Xte_n = (X[te] - X[tr].mean(0)) / (X[tr].std(0) + 0.15)
            dmat = np.linalg.norm(Xte_n[:, None, :] - Xte_n[None, :, :], axis=-1) + 1e9 * np.eye(len(te))
            me_w = basis.mode_energy / (np.sum(basis.mode_energy) + 1e-30)
            for i in range(len(te)):
                j = int(np.argmin(dmat[i]))
                dist = float(dmat[i, j])
                if 0.02 < dist < 0.8:
                    dy_true = (Yf[te[j]] - Yf[te[i]]) / dist
                    dy_v = (zv[j] - zv[i]) / dist
                    dy_d = (zd[j] - zd[i]) / dist
                    dy_fd = (zfd[j] - zfd[i]) / dist
                    slope_err_v.append(float(np.sqrt(np.sum(me_w * (dy_v - dy_true) ** 2))))
                    slope_err_d.append(float(np.sqrt(np.sum(me_w * (dy_d - dy_true) ** 2))))
                    slope_err_g.append(float(np.sqrt(np.sum(me_w * (dy_fd - dy_true) ** 2))))

        print(f"\n  --- {dname} (Mod 120c+20f) ---", flush=True)
        out["cv_ablation"][dname] = {}
        for k in models:
            a = mm[k]
            r = {"all": float(np.median(a)), "pass": float(100.0 * np.mean(a < 5.6e-4)), "hie": float(np.median(a[es >= 0.25])), "hiq": float(np.median(a[qs >= 5.5])), "q90": float(np.quantile(a[(qs >= 5.5) | (es >= 0.25)], 0.9))}
            out["cv_ablation"][dname][k] = r
            print(f"    {k:24s} | ALL={r['all']:.2e} ({r['pass']:5.1f}%) | Hi-e={r['hie']:.2e} | Hi-q={r['hiq']:.2e} | 90%Extr={r['q90']:.2e}", flush=True)
        out["slope_audit"][dname] = {"med_slope_val": float(np.median(slope_err_v)), "med_slope_dino": float(np.median(slope_err_d)), "med_slope_fused_dino": float(np.median(slope_err_g))}
        print(f"    [Real NR Directional Derivative Error] Value-PFN={np.median(slope_err_v):.4f} | DI-PFN(DINO)={np.median(slope_err_d):.4f} | Fused GP+DI-PFN={np.median(slope_err_g):.4f}", flush=True)

    # B. Continuous 9D 2-Detector (H1+L1) MCMC: Value-Only PFN vs DINO DI-PFN vs Unified Fused GP+DI-PFN!
    print("\n" + "=" * 116, flush=True)
    print("VERIFICATION B: CONTINUOUS 9D H1+L1 8-MODE MCMC — VALUE PFN v2 vs DINO DI-PFN vs UNIFIED FUSED GP(+)DI-PFN", flush=True)
    print("=" * 116, flush=True)
    policy = POLARPolicyHead(in_dim=14, d_model=32, n_heads=4).to(device)
    policy.load_state_dict(torch.load(POLAR_CKPT, map_location=device, weights_only=True)["state_dict"])
    policy.eval()

    X, th5, sids = comb["feat7"], comb["theta5"], comb["sids"]
    H_hi, H_c, H_eob = comb["H_hi"], comb["H_amr"], comb["H_eob"]
    valid_eob = comb["vec_err"] < 0.015
    qs, es = th5[:, 0], np.hypot(th5[:, 3], th5[:, 4])
    N = len(X)
    def pick_closest(q_t, e_t):
        return int(np.argmin(((qs - q_t) / 0.5) ** 2 + ((es - e_t) / 0.04) ** 2))
    ev_mcmc = list(dict.fromkeys([pick_closest(8.55, 0.16), pick_closest(8.55, 0.25), pick_closest(6.0, 0.18), pick_closest(4.0, 0.30)]))
    M_true, dL_true, iota_true, phi_true = 60.0, 400.0, math.pi / 3.0, 0.7
    ci_t = math.cos(iota_true)
    keys = ["val_pfn", "dino_pfn", "fused_dino"]
    lbls = {
        "val_pfn":    "1. POLAR + Value GW-MF-PFN v2",
        "dino_pfn":   "2. POLAR + DINO DI-GW-MF-PFN",
        "fused_dino": "3. POLAR + FUSED GP(+)DI-PFN!",
    }
    stats = {k: {"bM": [], "bq": [], "be": [], "bci": [], "bdL": [], "cov": [], "rsnr": []} for k in keys}

    for k_ev, ev in enumerate(ev_mcmc):
        keep = [i for i in range(N) if i != ev]
        basis = MultiModeEccSVDBasis(16, 16, 18).fit(np.vstack([H_c[keep], H_hi[keep]]))
        slices = [(0, basis.ka), (basis.ka, basis.ka + basis.kp), (basis.ka + basis.kp, basis.ka + basis.kp + basis.kh)]
        Yc, Yf, Ze = basis.encode(H_c), basis.encode(H_hi), basis.encode(H_eob)
        keep_eob = [i for i in keep if valid_eob[i]]
        m_eob_cont = MultiChannelFineGP(slices, basis.mode_energy).fit(X[keep_eob], Ze[keep_eob])

        q_t, s1_t, s2_t, ex_t, ey_t = th5[ev]
        ce_t = (q_t * s1_t + s2_t) / (1.0 + q_t); ca_t = 0.5 * (s1_t - s2_t); e_t = float(math.hypot(ex_t, ey_t))
        theta9_true = np.array([M_true, q_t, ce_t, ca_t, ex_t, ey_t, ci_t, math.log(dL_true), phi_true])
        lo = np.array([45.0, max(1.0, q_t * 0.72), max(-0.85, ce_t - 0.35), max(-0.85, ca_t - 0.35), ex_t - 0.16, ey_t - 0.16, -0.98, math.log(150.0), -math.pi])
        hi = np.array([78.0, min(11.0, q_t * 1.32), min(0.85, ce_t + 0.35), min(0.85, ca_t + 0.35), ex_t + 0.16, ey_t + 0.16, 0.98, math.log(1200.0), math.pi])
        like2d = TwoDetectorWhittleLikelihood(H_hi[ev], M_true, dL_true, iota_true, phi_true, 25.0, False, 4000 + k_ev, device)

        # Use the exact same OED budget (B=48, 4 parallel rounds) driven by Value-PFN vs DINO-PFN!
        _, oc_v, of_v = run_polar_real_event(ev, X, th5, H_hi, H_c, H_eob, basis, slices, Yc, Yf, Ze, m_val, policy, True, 1.0, 6.0, 48.0, 12.0, 12, 4, 25.0, device, 5000 + k_ev)
        _, oc_d, of_d = run_polar_real_event(ev, X, th5, H_hi, H_c, H_eob, basis, slices, Yc, Yf, Ze, m_dino, policy, True, 1.0, 6.0, 48.0, 12.0, 12, 4, 25.0, device, 5000 + k_ev)
        ic_v, if_v = sorted(oc_v), sorted(of_v)
        ic_d, if_d = sorted(oc_d), sorted(of_d)

        mv = GWMFPFNResidual3BlockMFGP(m_val, slices, basis.mode_energy, device=device).fit(
            X[ic_v], Yc[ic_v], X[if_v], Yf[if_v], Ye_c=m_eob_cont.predict(X[ic_v])[0], Ye_f=m_eob_cont.predict(X[if_v])[0]
        )
        md = GWMFPFNResidual3BlockMFGP(m_dino, slices, basis.mode_energy, device=device).fit(
            X[ic_d], Yc[ic_d], X[if_d], Yf[if_d], Ye_c=m_eob_cont.predict(X[ic_d])[0], Ye_f=m_eob_cont.predict(X[if_d])[0]
        )
        mf = FusedGPMFPFN(m_dino, slices, basis.mode_energy, device=device).fit(
            X[ic_d], Yc[ic_d], X[if_d], Yf[if_d], Ye_c=m_eob_cont.predict(X[ic_d])[0], Ye_f=m_eob_cont.predict(X[if_d])[0]
        )
        p_fns = {
            "val_pfn":    lambda Xq, m=mv, me=m_eob_cont: m.predict_fine(Xq, Ye_te=me.predict(Xq)[0])[0],
            "dino_pfn":   lambda Xq, m=md, me=m_eob_cont: m.predict_fine(Xq, Ye_te=me.predict(Xq)[0])[0],
            "fused_dino": lambda Xq, m=mf, me=m_eob_cont: m.predict_fine(Xq, Ye_te=me.predict(Xq)[0])[0],
        }
        print(f"\n  --- {sids[ev]} (q={q_t:.2f}, e={e_t:.3f}, EOBok={int(valid_eob[ev])}) ---", flush=True)
        for key in keys:
            pfn = p_fns[key]
            def log_prob(TH, fn=pfn):
                M_w, q_w, ce_w, ca_w, ex_w, ey_w, ci_w, ld_w, ph_w = [TH[:, j] for j in range(9)]
                Xq = np.column_stack([np.log(q_w), q_w / ((1 + q_w) ** 2), ce_w, ca_w, ex_w, ey_w, np.hypot(ex_w, ey_w)])
                return like2d.log_likelihood_batch(basis.decode(fn(Xq)), M_w, np.exp(ld_w), np.arccos(np.clip(ci_w, -1, 1)), ph_w) + 3.0 * ld_w
            samps, _ = run_emcee_continuous_9d(log_prob, theta9_true, lo, hi, n_walkers=48, n_steps=560, burn=200, seed=6000 + k_ev)
            e_s = np.hypot(samps[:, 4], samps[:, 5]); dL_s = np.exp(samps[:, 7])
            zb = lambda a, t: abs(float(np.mean(a)) - t) / max(float(np.std(a)), 1e-6)
            i90 = lambda a, t: 1.0 if (np.quantile(a, 0.05) <= t <= np.quantile(a, 0.95)) else 0.0
            bM, bq, bce, be, bci, bdL = zb(samps[:, 0], M_true), zb(samps[:, 1], q_t), zb(samps[:, 2], ce_t), zb(e_s, e_t), zb(samps[:, 6], ci_t), zb(dL_s, dL_true)
            cov = (i90(samps[:, 0], M_true) + i90(samps[:, 1], q_t) + i90(samps[:, 2], ce_t) + i90(e_s, e_t) + i90(samps[:, 6], ci_t) + i90(dL_s, dL_true)) / 6.0
            thm = np.median(samps, axis=0)[None, :]
            rsnr = math.sqrt(max(0.0, -2.0 * float(log_prob(thm)[0] - 3.0 * thm[0, 7])))
            for mk, mv_ in [("bM", bM), ("bq", bq), ("be", be), ("bci", bci), ("bdL", bdL), ("cov", cov), ("rsnr", rsnr)]:
                stats[key][mk].append(mv_)
            print(f"    {lbls[key]:32s} | Bias(M,q,chi,e)=({bM:.2f},{bq:.2f},{bce:.2f},{be:.2f})s | Ext(ci,dL)=({bci:.2f},{bdL:.2f})s | 90%={100*cov:3.0f}% | RSNR={rsnr:5.2f}", flush=True)

    print("\n  " + "=" * 106, flush=True)
    for key in keys:
        s = stats[key]
        out["mcmc_9d"][key] = {k: float(np.median(v) if k != "cov" else np.mean(v)) for k, v in s.items()}
        print(f"  {lbls[key]:32s} | Bias(M,q,e)=({np.median(s['bM']):.2f},{np.median(s['bq']):.2f},{np.median(s['be']):.2f})s | Ext(ci,dL)=({np.median(s['bci']):.2f},{np.median(s['bdL']):.2f})s | 90%={100*np.mean(s['cov']):5.1f}% | MedRSNR={np.median(s['rsnr']):5.2f}", flush=True)
    return out


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m_dino = train_dino_pfn(n_steps=2800, batch_size=48, lambda_j=0.25, device=device)
    m_val = load_pretrained_pfn(CKPT_PATH, device=device)
    out = verify_dino_vs_value(m_val, m_dino, device=device)
    p = OED_ROOT / "dino_pfn_results.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved DI-GW-MF-PFN (DINO) verification -> {p} (Total time: {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
