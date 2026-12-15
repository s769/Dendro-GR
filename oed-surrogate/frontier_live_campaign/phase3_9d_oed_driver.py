#!/usr/bin/env python3
"""Phase 3 Live Frontier Generic 9D Precessing + Eccentric BBH Closed-Loop Driver!

Loads all completed real Frontier Dendro-GR 9D runs (L15_14 coarse & L16_15 fine) at r = 100 M,
extracts ALL 21 inertial strain modes (l = 2, 3, 4; m = -l..+l) via FFI, transforms into the
lossless SO(3)-complete Boyle minimal-rotation co-precessing frame (PrecessingEccentric9DSVDBasis),
evaluates strict ZERO-LEAKAGE surrogates on strictly held-out fine target tgt_prec_ecc
(EXPLICITLY excluding coarse twin probe_prec_L15_14 from all training sets!), computes the exact
8D Gauss-Newton Fisher Identifiability Spectrum + Dense Gauss-Newton Preconditioned HMC posterior
on a coherent SNR = 30, iota = 65 deg multi-mode injection, and runs Continuous Posterior-Targeted
Block-Schur AutonomousOED to select Phase-3 Wave 1 (+4 coarse L15_14 + 2 nested fine L16_15)!
"""
import argparse
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/campaign-notes")
sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/oed-surrogate")
sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/oed-surrogate/frontier_live_campaign")

from phase2_generic9d_pfn import (
    CKPT_9D,
    COPR_MODES_ALL,
    PrecessingEccentric9DSVDBasis,
    inertial_to_coprecessing_boyle,
    spin_summary_9d,
    spin_weighted_ylm,
    theta9_to_feat11,
)
from gw_mf_pfn import GWMFPFN, GWMFPFNPredictor
from benchmark_sota_unbiased import MultiChannelFineGP, MultiChannelMFGP
from ablation_and_fusion import FusedGPMFPFN
import make_generic9d_par as mg9
import make_highq_par as mhq
import make_stage2_par as m2p

P3_ROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_live_frontier_prec9d")
RUNS_DIR = P3_ROOT / "runs"
CDIR = Path("/ccs/home/srvenkat/Dendro-GR/oed-surrogate/frontier_live_campaign")
RADII = [50.0, 60.0, 70.0, 80.0, 90.0, 100.0]

# Safe Phase-3 Wave-1 8D box: [log(q), c1x, c1y, c1z, c2x, c2y, c2z, pt_scale]
# NOTE: pt_scale capped at 0.935 (vs 0.955 in R0) so NO orbit drifts past D=13.0M like p3c10!
Q_LO, Q_HI = 1.85, 3.70
PT_LO, PT_HI = 0.875, 0.935
C1_MAX = 0.42
C2_MIN, C2_MAX = 0.25, 0.70

_MS21 = np.array([m for _, m in COPR_MODES_ALL], dtype=np.float64)


def precompute_ylm_matrix(iota=math.radians(65.0), n_phi=8):
    phis = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False)
    Y = np.zeros((n_phi, 21), dtype=np.complex128)
    for ip, ph in enumerate(phis):
        for k, (ell, m) in enumerate(COPR_MODES_ALL):
            Y[ip, k] = spin_weighted_ylm(ell, m, iota, ph, s=-2)
    return Y


_Y65 = precompute_ylm_matrix(math.radians(65.0), n_phi=8)


def parse_par_9d(par_path: Path):
    """Parse exact (q, chi1_vec_sec, chi2_vec_pri, pt_scale, sep, ls, lb, tier) from local.par.toml."""
    txt = par_path.read_text()
    def parse_bh(key):
        blk = re.search(rf"{key}\s*=\s*\{{([^}}]+)\}}", txt).group(1)
        m = float(re.search(r"MASS\s*=\s*([0-9.eE+-]+)", blk).group(1))
        vy = float(re.search(r"V_Y\s*=\s*([0-9.eE+-]+)", blk).group(1))
        s = float(re.search(r"SPIN\s*=\s*([0-9.eE+-]+)", blk).group(1))
        th = float(re.search(r"SPIN_THETA\s*=\s*([0-9.eE+-]+)", blk).group(1))
        ph = float(re.search(r"SPIN_PHI\s*=\s*([0-9.eE+-]+)", blk).group(1))
        cm = s / (m * m)
        vec = np.array([cm * math.sin(th) * math.cos(ph), cm * math.sin(th) * math.sin(ph), cm * math.cos(th)])
        return m, vy, vec

    m1, vy1, c1 = parse_bh("BSSN_BH1")
    m2, _, c2 = parse_bh("BSSN_BH2")
    q = round(m2 / m1, 4)
    sep = round(2.0 * float(re.search(r"TPID_PAR_B\s*=\s*([0-9.eE+-]+)", txt).group(1)), 3)
    # Invert exact make_generic9d_par P_t formula -> pt_scale
    m2p._C_PT = mhq._C_PT
    nu = m1 * m2
    P_t_ref8 = nu * float(np.polyval(mhq._C_PT, nu))
    _, pt8_tm = mg9.tm_3d_pt_pr(q, 8.0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    _, ptD_tm = mg9.tm_3d_pt_pr(q, sep, c1, c2)
    pt_qc = ptD_tm * (P_t_ref8 / pt8_tm)
    pt_scale = round(vy1 / pt_qc, 4)
    ls = int(re.search(r"BSSN_BH1_MAX_LEV\s*=\s*(\d+)", txt).group(1))
    lb = int(re.search(r"BSSN_BH2_MAX_LEV\s*=\s*(\d+)", txt).group(1))
    tier = "fine" if lb >= 15 else "coarse"
    # Map to theta_9 = [log(q), c1x, c1y, c1z, c2x, c2y, c2z, ex, ey] (apocenter l0=pi => ex = -(1 - pt^2), ey = 0)
    e_proxy = float(np.clip(1.0 - pt_scale ** 2, 0.0, 0.50))
    th9 = np.array([math.log(q), c1[0], c1[1], c1[2], c2[0], c2[1], c2[2], -e_proxy, 0.0], dtype=np.float64)
    return {
        "q": q, "sep": sep, "pt_scale": pt_scale, "e_proxy": e_proxy,
        "chi1": c1, "chi2": c2, "th9": th9, "x11": theta9_to_feat11(th9)[0],
        "ls": ls, "lb": lb, "tier": tier,
    }


def measure_case_nh(run_dir: Path):
    """Sum exact Frontier Node-Hours from sacct across all run_<jobid>.log segments."""
    jids = []
    for f in run_dir.glob("run_*.log"):
        m = re.match(r"run_(\d+)\.log$", f.name)
        if m:
            jids.append(m.group(1))
    if not jids:
        return 0.0
    try:
        out = subprocess.check_output(
            ["sacct", "-j", ",".join(jids), "-X", "-n", "-o", "NNodes,ElapsedRaw"], text=True
        )
        nh = 0.0
        for ln in out.strip().splitlines():
            p = ln.split()
            if len(p) == 2 and p[0].isdigit() and p[1].isdigit():
                nh += int(p[0]) * int(p[1]) / 3600.0
        return nh
    except Exception:
        return 0.0


def load_raw_21modes_ffi(run_dir: Path, r_idx: int = 5, f0: float = 0.015):
    """Load all 21 inertial strain modes r*h_{lm}/M on uniform t grid at r=100M, peak-aligned on ||H_{l=2}||."""
    r_val = RADII[r_idx]
    r_col = 2 + r_idx
    raw = {}
    t_min, t_max = -1e9, 1e9
    for ell, m in COPR_MODES_ALL:
        f = run_dir / "dat" / f"dgr_GW_l{ell}_m{m}.dat"
        if not f.exists():
            return None
        rows = []
        for ln in f.read_text().splitlines():
            if ln.startswith("TimeStep") or not ln.strip():
                continue
            cols = ln.split()
            if len(cols) <= r_col:
                continue
            mt = re.match(r"\(([^,]+),([^)]+)\)", cols[r_col])
            if mt:
                rows.append((float(cols[1]), float(mt.group(1)), float(mt.group(2))))
        if len(rows) < 50:
            return None
        a = np.array(rows, dtype=np.float64)
        _, idx = np.unique(a[:, 0][::-1], return_index=True)
        a = a[len(a) - 1 - idx]
        a = a[np.argsort(a[:, 0])]
        raw[(ell, m)] = (a[:, 0], r_val * (a[:, 1] + 1j * a[:, 2]))
        t_min = max(t_min, float(a[0, 0]))
        t_max = min(t_max, float(a[-1, 0]))

    t_start = max(r_val + 45.0, t_min + 2.0)
    t_end = t_max - 1.0
    if t_end <= t_start + 120.0:
        return None
    tu = np.arange(t_start, t_end, 0.5)
    H_u = np.zeros((21, len(tu)), dtype=np.complex128)
    for k, lm in enumerate(COPR_MODES_ALL):
        ts, zs = raw[lm]
        zu = np.interp(tu, ts, zs.real) + 1j * np.interp(tu, ts, zs.imag)
        n = len(tu)
        w = np.ones(n, dtype=np.float64)
        nt = min(24, n // 8)
        w[:nt] = 0.5 * (1.0 - np.cos(np.pi * np.arange(nt) / nt))
        w[-nt:] = 0.5 * (1.0 - np.cos(np.pi * np.arange(nt)[::-1] / nt))
        npad = 1 << int(np.ceil(np.log2(4 * n)))
        F = np.fft.fft(zu * w, npad)
        freqs = np.fft.fftfreq(npad, d=0.5)
        om = 2.0 * np.pi * freqs
        w0 = 2.0 * np.pi * f0
        denom = np.where(np.abs(om) >= w0, -om * om, -(w0 * w0))
        H_u[k] = np.fft.ifft(F / denom)[:n]

    amp2 = np.sqrt(np.sum(np.abs(H_u[:5]) ** 2, axis=0))
    ipk = int(np.argmax(amp2))
    # Sub-sample parabolic peak refinement
    if 0 < ipk < len(amp2) - 1:
        y0, y1, y2 = amp2[ipk - 1], amp2[ipk], amp2[ipk + 1]
        den = y0 - 2.0 * y1 + y2
        delta = float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5)) if abs(den) > 1e-30 else 0.0
        t_pk = float(tu[ipk]) + delta * 0.5
    else:
        t_pk = float(tu[ipk])
    return tu - t_pk, H_u, t_pk


def eval_21mode_mismatch(H_pred, H_true, u_grid, allow_shift=True):
    """Exact 21-mode sky-averaged strain mismatch at iota=65 deg (8 observer azimuths) + amplitude error."""
    def at_dt(dt_s):
        if abs(dt_s) < 1e-9:
            Hs = H_pred
        else:
            Hs = np.zeros_like(H_pred)
            for k in range(21):
                Hs[k] = np.interp(u_grid + dt_s, u_grid, H_pred[k].real) + 1j * np.interp(u_grid + dt_s, u_grid, H_pred[k].imag)
        hm = _Y65 @ Hs
        ht = _Y65 @ H_true
        if not allow_shift:
            # Strict direct overlap (0 dt, 0 dphi_orb, only constant polarization phase marginalized via |<.|.>|)
            num = np.abs(np.sum(np.conj(hm) * ht, axis=-1))
            den = np.linalg.norm(hm, axis=-1) * np.linalg.norm(ht, axis=-1)
            return float(np.mean(1.0 - np.clip(num / np.maximum(den, 1e-30), 0.0, 1.0))), 0.0
        best_mm = 1e9
        best_ph = 0.0
        for phz in np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False):
            Hr = Hs * np.exp(1j * _MS21[:, None] * phz)
            hm_r = _Y65 @ Hr
            num = np.abs(np.sum(np.conj(hm_r) * ht, axis=-1))
            den = np.linalg.norm(hm_r, axis=-1) * np.linalg.norm(ht, axis=-1)
            mm = float(np.mean(1.0 - np.clip(num / np.maximum(den, 1e-30), 0.0, 1.0)))
            if mm < best_mm:
                best_mm, best_ph = mm, phz
        for phz in np.linspace(best_ph - 0.25, best_ph + 0.25, 9):
            Hr = Hs * np.exp(1j * _MS21[:, None] * phz)
            hm_r = _Y65 @ Hr
            num = np.abs(np.sum(np.conj(hm_r) * ht, axis=-1))
            den = np.linalg.norm(hm_r, axis=-1) * np.linalg.norm(ht, axis=-1)
            mm = float(np.mean(1.0 - np.clip(num / np.maximum(den, 1e-30), 0.0, 1.0)))
            if mm < best_mm:
                best_mm, best_ph = mm, phz
        return best_mm, best_ph

    if not allow_shift:
        mm0, _ = at_dt(0.0)
        dA = 100.0 * (float(np.linalg.norm(H_pred[:5])) / max(float(np.linalg.norm(H_true[:5])), 1e-30) - 1.0)
        return mm0, dA, 0.0

    best_mm, best_dt = 1e9, 0.0
    for dt_s in np.linspace(-6.0, 6.0, 25):
        mm, _ = at_dt(dt_s)
        if mm < best_mm:
            best_mm, best_dt = mm, dt_s
    for dt_s in np.linspace(best_dt - 0.5, best_dt + 0.5, 9):
        mm, _ = at_dt(dt_s)
        if mm < best_mm:
            best_mm, best_dt = mm, dt_s
    dA = 100.0 * (float(np.linalg.norm(H_pred[:5])) / max(float(np.linalg.norm(H_true[:5])), 1e-30) - 1.0)
    return best_mm, dA, best_dt


def load_pfn_9d(device="cuda"):
    ck = torch.load(CKPT_9D, map_location=device, weights_only=False)
    model = GWMFPFN(**ck["cfg"]).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model


def compute_fisher_and_hmc_8d(surrogate, basis, H_true, th9_true, u_grid, snr=30.0, seed=202709, rt_cor=None, rt_frm=None):
    """Exact 8D Gauss-Newton Fisher Identifiability Spectrum + Laplace-Preconditioned HMC
    on coherent 3-azimuth iota=65 deg 21-mode strain (SNR = 30) from held-out tgt_prec_ecc!
    Active 8D parameter vector: theta_8 = [log(q), c1x, c1y, c1z, c2x, c2y, c2z, e_x] (e_y = 0 at D0=10.5M)."""
    rng = np.random.default_rng(seed)
    # 3 orthogonal observer lines of sight (iota=65 deg, phi=0, 120, 240 deg) emulate coherent H1+L1+V1 polarization diversity!
    Y3 = precompute_ylm_matrix(math.radians(65.0), n_phi=3)  # (3, 21)

    def predict_h_flat(th8):
        th9 = np.zeros((1, 9), dtype=np.float64)
        th9[0, :8] = th8
        x11 = theta9_to_feat11(th9)
        if isinstance(surrogate, FusedGPMFPFN):
            mu_z, sd_z, _ = surrogate.predict_fine(x11)
        elif hasattr(surrogate, "predict_fine"):
            mu_z, sd_z = surrogate.predict_fine(x11)
        else:
            mu_z, sd_z = surrogate.predict(x11)
        H_ine = basis.decode_to_inertial(mu_z)
        H21 = np.concatenate([H_ine["l2"][0], H_ine["l3"][0], H_ine["l4"][0]], axis=0)  # (21, Nt)
        h3 = Y3 @ H21  # (3, Nt)
        return np.concatenate([h3.real.ravel(), h3.imag.ravel()]), float(np.sum((sd_z[0] ** 2) * basis.mode_energy))

    # Reconstruct exact canonical-azimuth inertial H_true directly via exact Wigner D^(2,3,4)
    # (ZERO SVD basis projection — 100% exact full-GR Dendro truth rotated to canonical merger azimuth!)
    if rt_cor is not None and rt_frm is not None:
        import sxs_rpdmb_reader as sxs_r
        from phase2_generic9d_pfn import quat_from_rotvec
        Nt = rt_cor.shape[-1]
        q_copr = quat_from_rotvec(rt_frm[:3].T)
        P = rt_frm[3]
        rz = np.stack([np.cos(0.5 * P), np.zeros(Nt), np.zeros(Nt), np.sin(0.5 * P)], axis=-1)
        q_inv = sxs_r.quat_conj(sxs_r.quat_mul(q_copr, rz))
        H_true_use = np.vstack([
            np.einsum("tmn,nt->mt", sxs_r.wigner_D_l(q_inv, 2), rt_cor[:5]),
            np.einsum("tmn,nt->mt", sxs_r.wigner_D_l(q_inv, 3), rt_cor[5:12]),
            np.einsum("tmn,nt->mt", sxs_r.wigner_D_l(q_inv, 4), rt_cor[12:21]),
        ])
    else:
        H_true_use = H_true
    # Complex 3-azimuth coherent observation d_obs (3, Nt) from exact canonical full-GR truth!
    h3_tru = Y3 @ H_true_use  # (3, Nt) complex
    norm_tru = float(np.linalg.norm(h3_tru))
    # Complex Gaussian noise with E[||n||^2] = norm_tru^2 / snr^2 -> per-real-component std = norm_tru / (snr * sqrt(2*N_elem))?
    # Note: matched-filter SNR^2 = ||h||^2 / sigma_n^2 -> per-sample complex variance E[|n_i|^2] = 2 * sigma_real^2 = sigma_n^2
    # Wait: E[<h, n>^2] / ||h||^2 = sigma_n^2 => sigma_real = sigma_n / sqrt(2) so E[|n_i|^2] = sigma_n^2!
    sigma_n = norm_tru / snr
    d_obs_c = h3_tru + (sigma_n / math.sqrt(2.0)) * (
        rng.normal(0.0, 1.0, size=h3_tru.shape) + 1j * rng.normal(0.0, 1.0, size=h3_tru.shape)
    )
    d_norm2 = float(np.sum(np.abs(d_obs_c) ** 2))
    _SHIFTS = np.arange(-10, 11, 1)  # dt in [-5.0, +5.0] M at 0.5M steps (exact GW extrinsic t_c maximization!)

    def predict_h3(th8):
        th9 = np.zeros((1, 9), dtype=np.float64)
        th9[0, :8] = th8
        x11 = theta9_to_feat11(th9)
        if isinstance(surrogate, FusedGPMFPFN):
            mu_z, sd_z, _ = surrogate.predict_fine(x11)
        elif hasattr(surrogate, "predict_fine"):
            mu_z, sd_z = surrogate.predict_fine(x11)
        else:
            mu_z, sd_z = surrogate.predict(x11)
        H_ine = basis.decode_to_inertial(mu_z)
        H21 = np.concatenate([H_ine["l2"][0], H_ine["l3"][0], H_ine["l4"][0]], axis=0)
        return Y3 @ H21, float(np.sum((sd_z[0] ** 2) * basis.mode_energy))

    def best_tc_phi_align(h3):
        """Exact analytical (t_c, phi_pol)-maximized coherent 3-detector complex alignment!
        Preserves exact amplitude ||h3||^2 while removing extrinsic (t_c, phi_pol) phase degeneracy."""
        best_abs = -1.0
        best_sh = 0
        best_ov = 1.0 + 0.0j
        for sh in _SHIFTS:
            if sh == 0:
                ov = np.sum(np.conj(h3) * d_obs_c)
            elif sh > 0:
                ov = np.sum(np.conj(h3[:, sh:]) * d_obs_c[:, :-sh])
            else:
                ov = np.sum(np.conj(h3[:, :sh]) * d_obs_c[:, -sh:])
            a_ov = abs(ov)
            if a_ov > best_abs:
                best_abs, best_sh, best_ov = a_ov, int(sh), ov
        h_n2 = float(np.sum(np.abs(h3) ** 2))
        resid2 = max(0.0, h_n2 + d_norm2 - 2.0 * best_abs)
        phi_opt = float(np.angle(best_ov))
        return resid2, best_sh, phi_opt

    # Prior box on theta_8 = [log(q), c1x, c1y, c1z, c2x, c2y, c2z, ex]
    lo8 = np.array([math.log(Q_LO), -C1_MAX, -C1_MAX, -C1_MAX, -C2_MAX, -C2_MAX, -C2_MAX, -(1.0 - PT_LO ** 2)])
    hi8 = np.array([math.log(Q_HI), +C1_MAX, +C1_MAX, +C1_MAX, +C2_MAX, +C2_MAX, +C2_MAX, -(1.0 - 0.960 ** 2)])
    mid8 = 0.5 * (lo8 + hi8)
    span8 = 0.5 * (hi8 - lo8)

    def in_prior(th8):
        if np.any(th8 < lo8) or np.any(th8 > hi8):
            return False
        if np.linalg.norm(th8[1:4]) > C1_MAX + 0.03 or np.linalg.norm(th8[4:7]) > C2_MAX + 0.03:
            return False
        return True

    def log_post(th8):
        if not in_prior(th8):
            return -1e12, None, 0.0
        h3, var_ep = predict_h3(th8)
        resid2, sh, phi = best_tc_phi_align(h3)
        # Honest epistemic variance inflation proportional to surrogate latent variance * SNR^2
        # (prevents overconfident narrow posteriors when N_train = 8 in 8D!)
        sig2 = (sigma_n ** 2) * (1.0 + 12.0 * var_ep * (snr / 20.0) ** 2)
        ll = -0.5 * resid2 / sig2
        lp = -0.5 * float(np.sum(((th8 - mid8) / (1.2 * span8)) ** 2))
        return ll + lp, (h3, sh, phi), sig2

    # 1. Blind multi-start global search (400 random prior samples -> exact (t_c, phi_pol) coherent GW likelihood!)
    cand8 = lo8 + rng.uniform(0.0, 1.0, size=(400, 8)) * (hi8 - lo8)
    n1 = np.linalg.norm(cand8[:, 1:4], axis=1, keepdims=True)
    cand8[:, 1:4] *= np.minimum(1.0, C1_MAX / np.maximum(n1, 1e-8))
    n2 = np.linalg.norm(cand8[:, 4:7], axis=1, keepdims=True)
    cand8[:, 4:7] *= np.minimum(1.0, C2_MAX / np.maximum(n2, 1e-8))

    th9_c = np.zeros((len(cand8), 9), dtype=np.float64)
    th9_c[:, :8] = cand8
    X11_c = theta9_to_feat11(th9_c)
    if isinstance(surrogate, FusedGPMFPFN):
        mu_c, sd_c, _ = surrogate.predict_fine(X11_c)
    elif hasattr(surrogate, "predict_fine"):
        mu_c, sd_c = surrogate.predict_fine(X11_c)
    else:
        mu_c, sd_c = surrogate.predict(X11_c)

    scores = np.full(len(cand8), -1e12)
    for b0 in range(0, len(cand8), 50):
        b1 = min(len(cand8), b0 + 50)
        Hi = basis.decode_to_inertial(mu_c[b0:b1])
        H21_b = np.concatenate([Hi["l2"], Hi["l3"], Hi["l4"]], axis=1)
        h3_b = np.einsum("pm,bmt->bpt", Y3, H21_b)
        ve_b = np.sum((sd_c[b0:b1] ** 2) * basis.mode_energy[None, :], axis=1)
        for bi in range(b1 - b0):
            r2, _, _ = best_tc_phi_align(h3_b[bi])
            s2 = (sigma_n ** 2) * (1.0 + 12.0 * ve_b[bi] * (snr / 20.0) ** 2)
            lp0 = -0.5 * float(np.sum(((cand8[b0 + bi] - mid8) / (1.2 * span8)) ** 2))
            scores[b0 + bi] = -0.5 * r2 / s2 + lp0

    top_idx = np.argsort(scores)[-5:][::-1]
    best_th = cand8[top_idx[0]].copy()
    best_lp = float(scores[top_idx[0]])

    # Exact Gauss-Newton MAP polish (holding optimal (sh, phi) fixed per GN step -> smooth exact Jacobian!)
    def gn_jac_aligned(th8, sh_fix=None, phi_fix=None, eps=1.5e-3):
        h0_c, ve0 = predict_h3(th8)
        if sh_fix is None or phi_fix is None:
            _, sh_fix, phi_fix = best_tc_phi_align(h0_c)
        def to_vec(hc):
            hs = np.roll(hc, -sh_fix, axis=-1) * np.exp(1j * phi_fix)
            return np.concatenate([hs.real.ravel(), hs.imag.ravel()])
        h0 = to_vec(h0_c)
        J = np.zeros((len(h0), 8), dtype=np.float64)
        for k in range(8):
            step = eps * max(0.15, span8[k])
            tp = th8.copy(); tm = th8.copy()
            tp[k] = min(hi8[k], tp[k] + step)
            tm[k] = max(lo8[k], tm[k] - step)
            hp_c, _ = predict_h3(tp)
            hm_c, _ = predict_h3(tm)
            J[:, k] = (to_vec(hp_c) - to_vec(hm_c)) / max(tp[k] - tm[k], 1e-8)
        return h0, J, ve0

    d_obs_vec = np.concatenate([d_obs_c.real.ravel(), d_obs_c.imag.ravel()])
    P0 = np.diag(1.0 / ((1.2 * span8) ** 2))
    for i_start in top_idx[:3]:
        th = cand8[i_start].copy()
        lp, _, _ = log_post(th)
        for _ in range(10):
            h0, J, ve0 = gn_jac_aligned(th)
            s2 = (sigma_n ** 2) * (1.0 + 12.0 * ve0 * (snr / 20.0) ** 2)
            H_gn = (J.T @ J) / s2 + P0
            g = -(J.T @ (h0 - d_obs_vec)) / s2 - P0 @ (th - mid8)
            step = np.linalg.solve(H_gn + 5e-2 * np.diag(np.diag(H_gn) + 1.0), g)
            accepted = False
            for alpha in (1.0, 0.5, 0.25, 0.1):
                cand = th + alpha * step
                lp_c, _, _ = log_post(cand)
                if lp_c > lp:
                    th, lp = cand, lp_c
                    accepted = True
                    break
            if not accepted:
                break
        if lp > best_lp:
            best_th, best_lp = th.copy(), lp

    # 2. Exact 8D Gauss-Newton Fisher Identifiability Spectrum at MAP (pure SNR=30 detector Fisher!)
    _, J_map, _ = gn_jac_aligned(best_th)
    F_gn = (J_map.T @ J_map) / (sigma_n ** 2)
    # Normalize columns to dimensionless unit prior width so eigenvalues are directly comparable across params!
    S_norm = np.diag(span8)
    F_norm = S_norm @ F_gn @ S_norm
    evals, evecs = np.linalg.eigh(F_norm)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]

    names8 = ["log(q)", "c1x", "c1y", "c1z", "c2x", "c2y", "c2z", "e_x"]
    print("\n=== EXACT 8D GAUSS-NEWTON FISHER IDENTIFIABILITY SPECTRUM (SNR = 30, iota = 65 deg, 21 modes) ===")
    cond = float(evals[0] / max(evals[-1], 1e-12))
    print(f"  Condition number kappa(F_GN) = {cond:.2e} | Effective identifiable DoFs (lambda > 1.0) = {int(np.sum(evals > 1.0))}/8")
    fisher_modes = []
    for k in range(8):
        v = evecs[:, k]
        top3 = np.argsort(np.abs(v))[::-1][:3]
        desc = " ".join(f"{v[j]:+.2f}*{names8[j]}" for j in top3)
        status = "STIFF (well-constrained)" if evals[k] >= 10.0 else ("MODERATE" if evals[k] >= 1.0 else "SLOPPY (degenerate)")
        print(f"    Mode {k+1}: lambda = {evals[k]:9.2f} (sigma_norm = {1.0/math.sqrt(max(evals[k],1e-6)):5.3f}) | {status:24s} | {desc}")
        fisher_modes.append({"mode": k + 1, "lambda": float(evals[k]), "status": status, "loading": desc})

    # 3. Exact Gauss-Newton Preconditioned MCMC Sampler (epistemic-calibrated covariance + Robbins-Monro scale!)
    _, _, s2_map = log_post(best_th)
    F_eff = (J_map.T @ J_map) / max(s2_map, sigma_n ** 2)
    H_post = F_eff + P0
    Cov_gn = np.linalg.inv(H_post + 1e-4 * np.eye(8))
    L_cov = np.linalg.cholesky(0.5 * (Cov_gn + Cov_gn.T) + 1e-9 * np.eye(8))

    # Run 2 independent Gauss-Newton-preconditioned chains from MAP (100 warmup + 200 draw each = 400 samples)
    samples = []
    n_acc, n_tot = 0, 0
    for ch in range(2):
        th = best_th.copy() + 0.05 * (L_cov @ rng.normal(size=8))
        if not in_prior(th):
            th = best_th.copy()
        lp, _, _ = log_post(th)
        scale = 0.50
        acc_win, tot_win = 0, 0
        for it in range(300):
            prop = th + scale * (L_cov @ rng.normal(size=8))
            lp_p, _, _ = log_post(prop)
            tot_win += 1
            if math.log(rng.uniform(1e-12, 1.0)) < (lp_p - lp):
                th, lp = prop, lp_p
                acc_win += 1
                if it >= 100:
                    n_acc += 1
            if it < 100 and (it + 1) % 20 == 0:
                ar = acc_win / max(tot_win, 1)
                scale *= 1.25 if ar > 0.38 else (0.70 if ar < 0.18 else 1.0)
                scale = float(np.clip(scale, 0.02, 2.5))
                acc_win, tot_win = 0, 0
            if it >= 100:
                n_tot += 1
                samples.append(th.copy())

    S8 = np.array(samples)
    S9 = np.zeros((len(S8), 9), dtype=np.float64)
    S9[:, :8] = S8
    q_s, ce_s, cp_s, e_s = spin_summary_9d(S9)
    c2m_s = np.linalg.norm(S8[:, 4:7], axis=1)
    th2_s = np.degrees(np.arccos(np.clip(S8[:, 6] / np.maximum(c2m_s, 1e-8), -1.0, 1.0)))

    q_t, ce_t, cp_t, e_t = [float(v[0]) for v in spin_summary_9d(th9_true[None, :])]
    c2m_t = float(np.linalg.norm(th9_true[4:7]))
    th2_t = math.degrees(math.acos(float(np.clip(th9_true[6] / max(c2m_t, 1e-8), -1.0, 1.0))))

    print(f"\n=== BLIND 8D BAYESIAN POSTERIOR RECOVERY ON HELD-OUT tgt_prec_ecc (acc={100*n_acc/max(n_tot,1):.1f}%, N={len(S8)}) ===")
    post_summary = {}
    n_in90 = 0
    for pname, arr, tru in [
        ("q", q_s, q_t), ("chi_eff", ce_s, ce_t), ("chi_p", cp_s, cp_t),
        ("|chi2|", c2m_s, c2m_t), ("theta2_deg", th2_s, th2_t), ("e_proxy", e_s, e_t),
    ]:
        q05, q50, q95 = [float(v) for v in np.percentile(arr, [5, 50, 95])]
        in90 = (q05 <= tru <= q95)
        n_in90 += int(in90)
        mark = "IN 90% CI" if in90 else "OUT"
        print(f"  {pname:12s} | post = {q50:7.3f} [{q05:7.3f}, {q95:7.3f}] | true = {tru:7.3f} | {mark}")
        post_summary[pname] = {"med": q50, "p05": q05, "p95": q95, "true": tru, "in90": in90}
    print(f"  Total physical observables recovered inside 90% CI: {n_in90}/6")
    return {
        "map_th8": best_th.tolist(), "fisher_cond": cond, "fisher_modes": fisher_modes,
        "posterior": post_summary, "n_in90": n_in90, "samples_th8": S8,
    }


def select_phase3_wave1(rc, rf, post_samples_th8, n_coarse=4, n_fine=2, seed=202711):
    """Continuous 8D Posterior-Targeted Block-Schur AutonomousOED for Phase-3 Wave 1!
    Enforces strict safe box: q in [1.85, 3.70], pt_scale in [0.875, 0.935] (NO unbound drift!),
    |chi2| in [0.25, 0.70], |chi1| in [0.05, 0.42]."""
    rng = np.random.default_rng(seed)
    N_cand = 3000

    # Sample 50% around blind Round-0 posterior samples (perturbed smoothly) + 50% global 8D box!
    def sample_safe_global(n):
        q = rng.uniform(Q_LO, Q_HI, size=n)
        pt = rng.uniform(PT_LO, PT_HI, size=n)
        # Uniform direction on sphere for tilted 3D spins!
        def rand_spin(rmin, rmax):
            mag = rng.uniform(rmin, rmax, size=n)
            cz = rng.uniform(-0.88, 0.88, size=n)
            sz = np.sqrt(np.maximum(0.0, 1.0 - cz * cz))
            ph = rng.uniform(0.0, 2.0 * math.pi, size=n)
            return np.column_stack([mag * sz * np.cos(ph), mag * sz * np.sin(ph), mag * cz])
        c1 = rand_spin(0.05, C1_MAX)
        c2 = rand_spin(C2_MIN, C2_MAX)
        return np.column_stack([np.log(q), c1, c2, -(1.0 - pt ** 2)])

    G_cand = sample_safe_global(N_cand // 2)
    idx_p = rng.integers(0, len(post_samples_th8), size=N_cand - len(G_cand))
    P_cand = post_samples_th8[idx_p] + rng.normal(0.0, 0.08, size=(N_cand - len(G_cand), 8))
    # Clamp strictly into safe Dendro-GR box (especially pt_scale <= 0.935!)
    P_cand[:, 0] = np.clip(P_cand[:, 0], math.log(Q_LO), math.log(Q_HI))
    P_cand[:, 7] = np.clip(P_cand[:, 7], -(1.0 - PT_LO ** 2), -(1.0 - PT_HI ** 2))
    for sl, rmax in ((slice(1, 4), C1_MAX), (slice(4, 7), C2_MAX)):
        nm = np.linalg.norm(P_cand[:, sl], axis=1, keepdims=True)
        P_cand[:, sl] *= np.minimum(1.0, rmax / np.maximum(nm, 1e-8))

    C8 = np.vstack([P_cand, G_cand])
    w_eval = np.concatenate([
        np.full(len(P_cand), 0.65 / len(P_cand)),
        np.full(len(G_cand), 0.35 / len(G_cand)),
    ])

    lo8 = np.array([math.log(Q_LO), -C1_MAX, -C1_MAX, -C1_MAX, -C2_MAX, -C2_MAX, -C2_MAX, -(1.0 - PT_LO ** 2)])
    hi8 = np.array([math.log(Q_HI), +C1_MAX, +C1_MAX, +C1_MAX, +C2_MAX, +C2_MAX, +C2_MAX, -(1.0 - PT_HI ** 2)])
    norm8 = lambda A: (A - lo8) / (hi8 - lo8)

    Uc = norm8(np.stack([r["th9"][:8] for r in rc]))
    Uf = norm8(np.stack([r["th9"][:8] for r in rf]))
    Ucand = norm8(C8)

    # Subsample 500 evaluation points weighted by w_eval (65% posterior + 35% global)
    idx_e = rng.choice(len(C8), size=500, replace=False, p=w_eval)
    Ue = Ucand[idx_e]

    def rbf(A, B, ls=0.45):
        d2 = np.sum((A[:, None, :] - B[None, :, :]) ** 2, axis=-1)
        return np.exp(-0.5 * d2 / (ls * ls))

    rho = 0.94
    vc, vd = 0.88, 0.12
    jit = 1e-4

    def total_post_var(U_c, U_f):
        nc_, nf_ = len(U_c), len(U_f)
        Kcc = vc * rbf(U_c, U_c) + jit * np.eye(nc_)
        Kcf = rho * vc * rbf(U_c, U_f)
        Kff = (rho ** 2 * vc + vd) * rbf(U_f, U_f) + jit * np.eye(nf_)
        K = np.block([[Kcc, Kcf], [Kcf.T, Kff]])
        Kec = rho * vc * rbf(Ue, U_c)
        Kef = (rho ** 2 * vc + vd) * rbf(Ue, U_f)
        Ke = np.hstack([Kec, Kef])
        L = np.linalg.cholesky(K)
        V = np.linalg.solve(L, Ke.T)
        pv = np.maximum(0.0, (rho ** 2 * vc + vd) - np.sum(V * V, axis=0))
        return float(np.mean(pv))

    # Select n_coarse continuous coarse points greedily via Block-Schur Kriging-Believer
    chosen_c = []
    Uc_cur, Uf_cur = Uc.copy(), Uf.copy()
    # Evaluate on a crisp 400-point candidate pool (half posterior, half global)
    pool_idx = np.concatenate([rng.choice(len(P_cand), 250, replace=False), len(P_cand) + rng.choice(len(G_cand), 150, replace=False)])
    for step in range(n_coarse):
        base_v = total_post_var(Uc_cur, Uf_cur)
        best_i, best_gain = None, -1.0
        for ci in pool_idx:
            # Enforce minimum separation in normalized 8D space so batch doesn't cluster
            if np.min(np.linalg.norm(Uc_cur - Ucand[ci], axis=1)) < 0.20:
                continue
            v_new = total_post_var(np.vstack([Uc_cur, Ucand[ci : ci + 1]]), Uf_cur)
            gain = base_v - v_new
            if gain > best_gain:
                best_gain, best_i = gain, ci
        Uc_cur = np.vstack([Uc_cur, Ucand[best_i : best_i + 1]])
        chosen_c.append((C8[best_i], best_gain))

    # Select n_fine nested fine points from ALL available coarse points (Round-0 + new Wave-1 coarse!)
    # Reusing bit-identical coarse TPIDs gives 0 TPID cost + exact resolution convergence pairs!
    all_c_meta = [(r["name"], r["th9"][:8], False) for r in rc] + [
        (f"p3w1c{k+1}", th8, True) for k, (th8, _) in enumerate(chosen_c)
    ]
    all_c_U = norm8(np.stack([x[1] for x in all_c_meta]))
    chosen_f = []
    for step in range(n_fine):
        base_v = total_post_var(Uc_cur, Uf_cur)
        best_j, best_gain = None, -1.0
        for j, (nm, th8, _) in enumerate(all_c_meta):
            if np.min(np.linalg.norm(Uf_cur - all_c_U[j], axis=1)) < 0.12:
                continue
            v_new = total_post_var(Uc_cur, np.vstack([Uf_cur, all_c_U[j : j + 1]]))
            gain = base_v - v_new
            if gain > best_gain:
                best_gain, best_j = gain, j
        Uf_cur = np.vstack([Uf_cur, all_c_U[best_j : best_j + 1]])
        chosen_f.append((all_c_meta[best_j][0], all_c_meta[best_j][1], best_gain))

    def fmt_case(prefix, th8):
        q = round(float(math.exp(th8[0])), 2)
        pt = round(float(math.sqrt(max(0.0, 1.0 + th8[7]))), 3)
        c1 = [round(float(v), 6) for v in th8[1:4]]
        c2 = [round(float(v), 6) for v in th8[4:7]]
        tag = f"{prefix}_q{str(q).replace('.','p')}_pt{int(round(pt*1000))}"
        return {"name": tag, "q": q, "sep": 10.5, "pt_scale": pt, "chi1": c1, "chi2": c2}

    out_c = [fmt_case(f"p3w1c{k+1}", th8) for k, (th8, _) in enumerate(chosen_c)]
    out_f = []
    for k, (src_nm, th8, _) in enumerate(chosen_f, 1):
        # Map temp p3w1c<m> name to actual formatted coarse name
        if src_nm.startswith("p3w1c"):
            idx_m = int(src_nm.replace("p3w1c", "")) - 1
            tptag = out_c[idx_m]["name"]
        else:
            tptag = src_nm
        d = fmt_case(f"p3w1f{k}", th8)
        d["tpid_tag"] = tptag
        out_f.append(d)
    return out_c, out_f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--u-lo", type=float, default=-105.0)
    ap.add_argument("--u-hi", type=float, default=55.0)
    ap.add_argument("--snr", type=float, default=30.0)
    ap.add_argument("--target-name", default="tgt_prec_ecc", help="Held-out target case (default: tgt_prec_ecc; use probe_prec_L15_14 for dry-run)")
    ap.add_argument("--emit-wave1", action="store_true", help="Emit phase3_w1_tpid.job & launch_phase3_w1.sh")
    ap.add_argument("--submit-wave1", action="store_true", help="Also submit emitted Wave-1 jobs directly via Python sbatch")
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 120)
    print(f"PHASE 3 LIVE FRONTIER GENERIC 9D PRECESSING + ECCENTRIC CLOSED-LOOP OED DRIVER (device={device})")
    print("=" * 120)

    raw_recs = []
    for rdir in sorted(RUNS_DIR.iterdir()):
        if not rdir.is_dir() or not (rdir / "DONE").exists() or not (rdir / "local.par.toml").exists():
            continue
        meta = parse_par_9d(rdir / "local.par.toml")
        res = load_raw_21modes_ffi(rdir, r_idx=5, f0=0.015)
        if res is None:
            print(f"  [WARN] {rdir.name}: incomplete 21-mode data, skipping")
            continue
        u_raw, H_u, t_pk = res
        nh = measure_case_nh(rdir)
        meta.update({"name": rdir.name, "u_raw": u_raw, "H_u": H_u, "t_pk": t_pk, "nh": nh})
        raw_recs.append(meta)

    if not raw_recs:
        print("No DONE Phase-3 runs found yet.")
        return

    # Compute exact common post-junk window covering ALL DONE runs cleanly!
    u_lo = max(a.u_lo, max(float(r["u_raw"][0]) for r in raw_recs) + 2.0)
    u_hi = min(a.u_hi, min(float(r["u_raw"][-1]) for r in raw_recs) - 2.0)
    u_grid = np.arange(math.ceil(u_lo * 2.0) / 2.0, math.floor(u_hi * 2.0) / 2.0 + 1e-6, 0.5)
    print(f"Loaded {len(raw_recs)} DONE Phase-3 9D runs | Common post-junk window: u in [{u_grid[0]:.1f}, {u_grid[-1]:.1f}] M (Nt={len(u_grid)})")

    for r in raw_recs:
        H = np.zeros((21, len(u_grid)), dtype=np.complex128)
        for k in range(21):
            H[k] = np.interp(u_grid, r["u_raw"], r["H_u"][k].real) + 1j * np.interp(u_grid, r["u_raw"], r["H_u"][k].imag)
        H_cor21, Frame4, q_copr = inertial_to_coprecessing_boyle(H[:5], H[5:12], H[12:21], u_grid=u_grid)
        # Canonical NRSur7dq4 / SXS merger orbital-phase alignment!
        # Removes chaotic t_mrg-wrapping orbital phase mod 2*pi at u=0 (pure extrinsic azimuth!)
        # so ALL runs have Re(h_cor_{2,+2}(u=0)) > 0, Im = 0 (ZERO destructive complex averaging!).
        i0 = int(np.argmin(np.abs(u_grid)))
        phi0 = 0.5 * float(np.angle(H_cor21[4, i0]))
        H_cor21 = H_cor21 * np.exp(-1j * _MS21[:, None] * phi0)
        # Break Z2 (phi0 -> phi0 + pi) odd-m sign ambiguity consistently using Im(h_cor_{2,+1}(0)) >= 0
        if H_cor21[3, i0].imag < 0.0:
            odd_m = (np.abs(_MS21.astype(int)) % 2) == 1
            H_cor21[odd_m] = -H_cor21[odd_m]
        # Also store exact canonically phase-aligned inertial modes (reconstructed with 1e-16 unitarity)
        r["H21"] = H
        r["H_cor21"] = H_cor21
        r["Frame4"] = Frame4
        print(
            f"  {r['name']:26s} | {r['tier']:6s} L{r['ls']}_{r['lb']} | q={r['q']:.2f} pt={r['pt_scale']:.3f} | "
            f"|c2|={np.linalg.norm(r['chi2']):.2f} |c1|={np.linalg.norm(r['chi1']):.2f} | NH={r['nh']:5.1f}"
        )

    # STRICT ZERO-LEAKAGE PARTITION:
    # - tgt_prec_ecc      -> strictly held-out test target
    # - probe_prec_L15_14 -> strictly excluded from ALL training (same 9D coords as tgt_prec_ecc!)
    by_name = {r["name"]: r for r in raw_recs}
    rt = by_name.get(a.target_name, None)
    r_probe = by_name.get("probe_prec_L15_14", None)
    rc = [r for r in raw_recs if r["tier"] == "coarse" and r["name"] != "probe_prec_L15_14"]
    rf = [r for r in raw_recs if r["tier"] == "fine" and r["name"] != "tgt_prec_ecc"]
    print(f"\nStrict Zero-Leakage Split: {len(rc)} coarse training + {len(rf)} fine training | held-out target={a.target_name} ({'FOUND' if rt else 'WAIT'}) | probe excluded from training!")

    # 1. Exact 9D Resolution Convergence Pairs (Coarse L15_14 vs Fine L16_15 at IDENTICAL 9D TPIDs!)
    print("\n=== LIVE FRONTIER 9D RESOLUTION CONVERGENCE PAIRS (L15_14 2N vs L16_15 8N, 21 MODES) ===")
    pairs = [
        ("p3c02_q2p06_pt878", "p3f1_from_c02_q2p06_pt878"),
        ("p3c07_q3p05_pt897", "p3f2_from_c07_q3p05_pt897"),
        ("probe_prec_L15_14", "tgt_prec_ecc"),
    ]
    pair_res = {}
    for cn, fn in pairs:
        if cn in by_name and fn in by_name:
            mm_dir, dA_d, _ = eval_21mode_mismatch(by_name[cn]["H21"], by_name[fn]["H21"], u_grid, allow_shift=False)
            mm_al, dA_a, dt_s = eval_21mode_mismatch(by_name[cn]["H21"], by_name[fn]["H21"], u_grid, allow_shift=True)
            rel = float(np.linalg.norm(by_name[cn]["H21"][:5] - by_name[fn]["H21"][:5]) / np.linalg.norm(by_name[fn]["H21"][:5]))
            print(f"  ({cn:20s}, {fn:26s}) | direct mm(65d)={mm_dir:.3e} | aligned mm(65d)={mm_al:.3e} (dt={dt_s:+.2f}M) | dA={dA_d:+.2f}% | relL2(l2)={100*rel:.2f}%")
            pair_res[f"{cn}_vs_{fn}"] = {"mm_direct": mm_dir, "mm_aligned": mm_al, "dA_pct": dA_d, "dt": dt_s, "relL2_l2": rel}

    if len(rc) < 5 or rt is None:
        print("\nWaiting for held-out tgt_prec_ecc and >=5 coarse runs to complete before surrogate evaluation.")
        return

    # 2. Fit strictly zero-leakage PrecessingEccentric9DSVDBasis on training runs (rc + rf) ONLY!
    Hcor_tr = np.stack([r["H_cor21"] for r in rc + rf])
    Frm_tr = np.stack([r["Frame4"] for r in rc + rf])
    k_c = min(10, len(Hcor_tr))
    basis = PrecessingEccentric9DSVDBasis(k_c2=k_c, k_c34=min(8, len(Hcor_tr)), k_rv=min(8, len(Hcor_tr)), k_ph=min(8, len(Hcor_tr))).fit(Hcor_tr, Frm_tr)
    slices = basis.channel_slices
    print(f"\nStrict zero-target 21-mode Boyle SVD basis: ks={basis.ks} (D_z={basis.dim})")

    Xc = np.stack([r["x11"] for r in rc])
    Yc = basis.encode(np.stack([r["H_cor21"] for r in rc]), np.stack([r["Frame4"] for r in rc]))
    Xf = np.stack([r["x11"] for r in rf]) if rf else None
    Yf = basis.encode(np.stack([r["H_cor21"] for r in rf]), np.stack([r["Frame4"] for r in rf])) if rf else None
    Xt = rt["x11"][None, :]

    nh_c = sum(r["nh"] for r in rc)
    nh_f = sum(r["nh"] for r in rf)
    print(f"Training spend: {len(rc)}c ({nh_c:.1f} NH) + {len(rf)}f ({nh_f:.1f} NH) = {nh_c + nh_f:.1f} NH")

    pfn_9d = load_pfn_9d(device=device)
    m_co = MultiChannelFineGP(slices, basis.mode_energy).fit(Xc, Yc)
    models = [("Coarse-Only GP (L15_14)", m_co)]
    m_fo = m_mf = m_pf = m_fu = None
    if len(rf) >= 2:
        m_fo = MultiChannelFineGP(slices, basis.mode_energy).fit(Xf, Yf)
        m_mf = MultiChannelMFGP(slices, basis.mode_energy).fit(Xc, Yc, Xf, Yf)
        m_pf = GWMFPFNPredictor(pfn_9d, device=device).fit(Xc, Yc, Xf, Yf)
        m_fu = FusedGPMFPFN(pfn_9d, slices, basis.mode_energy, device=device, moment_matched_var=True).fit(Xc, Yc, Xf, Yf)
        models += [
            (f"Fine-Only GP ({len(rf)}f)", m_fo),
            (f"2T MF-GP ({len(rc)}c+{len(rf)}f)", m_mf),
            (f"2T DI-GW-MF-PFN-9D (Zero-Shot!)", m_pf),
            (f"2T Fused GP (+) DI-PFN-9D (Stack)", m_fu),
        ]
    else:
        m_pf = GWMFPFNPredictor(pfn_9d, device=device).fit(Xc, Yc, Xf, Yf)
        models.append(("2T DI-GW-MF-PFN-9D (Zero-Shot!)", m_pf))

    print("\n=== STRICT ZERO-LEAKAGE HELD-OUT EVALUATION ON tgt_prec_ecc (21 MODES, iota=65 deg) ===")
    eval_out = {}
    for mname, mdl in models:
        if isinstance(mdl, FusedGPMFPFN):
            mu_z, sd_z, wp = mdl.predict_fine(Xt)
            w_str = f" [lam_PFN={np.round(mdl.stack_weights_, 2).tolist()}]" if hasattr(mdl, "stack_weights_") else ""
        elif hasattr(mdl, "predict_fine"):
            mu_z, sd_z = mdl.predict_fine(Xt)
            w_str = ""
        else:
            mu_z, sd_z = mdl.predict(Xt)
            w_str = ""
        H_ine = basis.decode_to_inertial(mu_z)
        H_hat = np.concatenate([H_ine["l2"][0], H_ine["l3"][0], H_ine["l4"][0]], axis=0)
        mm_dir, dA_d, _ = eval_21mode_mismatch(H_hat, rt["H21"], u_grid, allow_shift=False)
        mm_al, dA_a, dt_s = eval_21mode_mismatch(H_hat, rt["H21"], u_grid, allow_shift=True)
        print(f"  {mname:34s} | direct mm(65d)={mm_dir:.3e} | aligned mm(65d)={mm_al:.3e} (dt={dt_s:+.2f}M) | dA={dA_d:+5.1f}%{w_str}")
        eval_out[mname] = {"mm_direct": mm_dir, "mm_aligned": mm_al, "dA_pct": dA_d, "dt": dt_s}

    # 3. Exact 8D Gauss-Newton Fisher Identifiability Spectrum & Blind Posterior Recovery!
    # Pass exact canonical-azimuth inertial truth (from exact Wigner back-rotation, ZERO basis projection!)
    flagship = m_fu if m_fu is not None else (m_pf if m_pf is not None else m_co)
    inv_res = compute_fisher_and_hmc_8d(flagship, basis, rt["H21"], rt["th9"], u_grid, snr=a.snr, rt_cor=rt["H_cor21"], rt_frm=rt["Frame4"])

    # 4. Continuous Posterior-Targeted Block-Schur OED -> Phase-3 Wave 1 (+4 coarse + 2 nested fine)!
    w1_c, w1_f = select_phase3_wave1(rc, rf, inv_res["samples_th8"], n_coarse=4, n_fine=2)
    print("\n=== PHASE-3 WAVE 1 POSTERIOR-TARGETED CONTINUOUS 8D AUTONOMOUS OED PROPOSALS ===")
    for c in w1_c:
        print(f"  [COARSE L15_14 2N] {c['name']:26s} | q={c['q']:.2f} pt={c['pt_scale']:.3f} | |c2|={np.linalg.norm(c['chi2']):.2f} |c1|={np.linalg.norm(c['chi1']):.2f}")
    for f in w1_f:
        print(f"  [FINE   L16_15 8N] {f['name']:26s} | q={f['q']:.2f} pt={f['pt_scale']:.3f} | tpid={f['tpid_tag']}")

    summary = {
        "n_coarse": len(rc), "n_fine": len(rf), "nh_coarse": nh_c, "nh_fine": nh_f,
        "window": [float(u_grid[0]), float(u_grid[-1])],
        "resolution_pairs": pair_res,
        "surrogate_eval": eval_out,
        "fisher_cond": inv_res["fisher_cond"],
        "fisher_modes": inv_res["fisher_modes"],
        "posterior": inv_res["posterior"],
        "n_in90": inv_res["n_in90"],
        "wave1_coarse": w1_c,
        "wave1_fine": w1_f,
    }
    out_json = P3_ROOT / f"phase3_9d_summary_c{len(rc)}f{len(rf)}.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved complete Phase-3 summary -> {out_json}")

    if a.emit_wave1:
        # Emit hardened phase3_w1_tpid.job + launch_phase3_w1.sh (with MAX_D_UNBOUND=13.5 safe margin!)
        tpid_lines = [
            "#!/bin/bash",
            "#SBATCH -A GEO165",
            "#SBATCH -J dgr_p3_w1_tpid",
            f"#SBATCH -o {P3_ROOT}/logs/p3_w1_tpid-%j.out",
            "#SBATCH -t 0:45:00",
            "#SBATCH -p batch",
            "#SBATCH -N 2",
            "",
            "set -euo pipefail",
            "source /ccs/home/srvenkat/Dendro-GR/campaign-notes/env_build_frontier_hip.sh",
            "ulimit -c 0 2>/dev/null || true",
            f'PROOT="{P3_ROOT}"',
            'TPDIR="${PROOT}/tpid"',
            'mkdir -p "$TPDIR" "${PROOT}/runs" "${PROOT}/logs"',
            'TPID_BIN="${DENDRO_BUILD}/BSSN_GR/tpid"',
            f'GEN_PY="{CDIR}/make_generic9d_par.py"',
            'PY="/ccs/proj/geo165/srvenkat/envs/frontier/h5torch/bin/python3"',
            "t0=$(date +%s)",
            "CONFIGS=(",
        ]
        for c in w1_c:
            c1s = " ".join(f"{v:.6f}" for v in c["chi1"])
            c2s = " ".join(f"{v:.6f}" for v in c["chi2"])
            tpid_lines.append(f'  "{c["name"]}|{c["q"]:.2f}|{c["sep"]:.1f}|{c["pt_scale"]:.3f}|{c1s}|{c2s}"')
        tpid_lines += [
            ")",
            'for cfg in "${CONFIGS[@]}"; do',
            "  IFS='|' read -r tag q sep pt c1s c2s <<< \"$cfg\"",
            '  d="${TPDIR}/${tag}"',
            '  mkdir -p "$d/aeh" "$d/bah" "$d/cp" "$d/dat" "$d/vtu"',
            '  if [[ -f "$d/tp_${tag}_tpid_sol.bin" ]]; then continue; fi',
            '  "$PY" "$GEN_PY" --out "$d/tpid.par.toml" --q "$q" --sep "$sep" --pt-scale "$pt" \\',
            '    --chi1 $c1s --chi2 $c2s --lev-small 15 --lev-big 14 --tend 1.0 --tpid-prefix "tp_${tag}" --tpid-n 64,72,16',
            "done",
            "PIDS=()",
            'for (( i=0; i<${#CONFIGS[@]}; i+=2 )); do',
            '  tagA="${CONFIGS[$i]%%|*}"',
            '  tagB=""; if (( i + 1 < ${#CONFIGS[@]} )); then tagB="${CONFIGS[$((i+1))]%%|*}"; fi',
            '  srun --exact -N 1 -n 1 -c 56 --gpus=0 bash -lc \'',
            '    TPDIR="$1"; TPID_BIN="$2"; tagA="$3"; tagB="$4"',
            '    run_one() { local tag="$1"; local d="${TPDIR}/${tag}"; [[ -f "${d}/tp_${tag}_tpid_sol.bin" ]] && return 0; cd "$d"; OMP_NUM_THREADS=28 TP_OMP_THREADS=28 "${TPID_BIN}" tpid.par.toml 28 > tpid.log 2>&1; local rc=$?; echo "  [done] ${tag} rc=${rc}"; return $rc; }',
            '    run_one "$tagA" & p1=$!; p2=""; [[ -n "$tagB" ]] && { run_one "$tagB" & p2=$!; }',
            '    f=0; wait $p1 || f=$((f+1)); [[ -n "$p2" ]] && { wait $p2 || f=$((f+1)); }; exit $f',
            "  ' _ \"${TPDIR}\" \"${TPID_BIN}\" \"${tagA}\" \"${tagB}\" &",
            "  PIDS+=($!)",
            "done",
            'fail=0; for pid in "${PIDS[@]}"; do wait "$pid" || fail=$((fail+1)); done',
            'echo "=== Phase 3 Wave-1 TPID finished in $(($(date +%s) - t0))s (failures=${fail}) ==="',
            'exit "$fail"',
        ]
        (CDIR / "phase3_w1_tpid.job").write_text("\n".join(tpid_lines) + "\n")

        sh_lines = [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            f'CDIR="{CDIR}"',
            f'PROOT="{P3_ROOT}"',
            'TPDIR="${PROOT}/tpid"',
            'TPID_JID=$(sbatch --parsable "${CDIR}/phase3_w1_tpid.job")',
            'TPID_DEP="afterok:${TPID_JID}"',
            'echo "  [P3-W1-TPID] job = ${TPID_JID}"',
            "submit_p3_chain() {",
            '  local cname="$1" tptag="$2" q="$3" sep="$4" pts="$5" c1x="$6" c1y="$7" c1z="$8" c2x="$9" c2y="${10}" c2z="${11}" ls="${12}" lb="${13}" gwtol="${14}" wmax="${15}" nodes="${16}" np="${17}" nsegs="${18}" dep0="${19}"',
            '  local d="${PROOT}/runs/${cname}"; mkdir -p "$d"',
            '  [[ -f "$d/DONE" ]] && { echo "  [SKIP] ${cname} DONE"; return 0; }',
            '  local dep="$dep0"; local jids=()',
            '  for (( seg=1; seg<=nsegs; seg++ )); do',
            '    local da=(); [[ -n "$dep" ]] && da=(--dependency="$dep")',
            '    local wall="1:00:00"; local ckpt="2500"; (( nodes <= 2 )) && { ckpt="1000"; }',
            '    local jid=$(sbatch --parsable -N "$nodes" -t "$wall" -J "p3_${cname}_s${seg}" -o "${PROOT}/logs/${cname}_s${seg}-%j.out" "${da[@]}" \\',
            '      --export="ALL,CASE_DIR=${d},TPID_DIR=${TPDIR}/${tptag},TPID_TAG=${tptag},Q_VAL=${q},SEP_VAL=${sep},CHI1_X=${c1x},CHI1_Y=${c1y},CHI1_Z=${c1z},CHI2_X=${c2x},CHI2_Y=${c2y},CHI2_Z=${c2z},PT_SCALE=${pts},LEV_SMALL=${ls},LEV_BIG=${lb},GW_WTOL=${gwtol},WTOL_MAX=${wmax},T_END=950,CKPT_FREQ=${ckpt},NODES=${nodes},NP=${np},MAX_D_UNBOUND=13.5" \\',
            '      "${CDIR}/run_live_case.job")',
            '    jids+=("$jid"); dep="afterany:${jid}"',
            "  done",
            '  echo "  [SUBMIT] ${cname} (L${ls}_${lb}, ${nodes}N x ${nsegs}h) -> ${jids[0]}..${jids[-1]}"',
            "}",
        ]
        for c in w1_c:
            c1, c2 = c["chi1"], c["chi2"]
            sh_lines.append(
                f'submit_p3_chain "{c["name"]}" "{c["name"]}" {c["q"]:.2f} {c["sep"]:.1f} {c["pt_scale"]:.3f} '
                f'{c1[0]} {c1[1]} {c1[2]} {c2[0]} {c2[1]} {c2[2]} 15 14 1e-4 1e-4 2 16 4 "${{TPID_DEP}}"'
            )
        for f in w1_f:
            c1, c2 = f["chi1"], f["chi2"]
            dep_use = '"${TPID_DEP}"' if f["tpid_tag"].startswith("p3w1") else '""'
            sh_lines.append(
                f'submit_p3_chain "{f["name"]}" "{f["tpid_tag"]}" {f["q"]:.2f} {f["sep"]:.1f} {f["pt_scale"]:.3f} '
                f'{c1[0]} {c1[1]} {c1[2]} {c2[0]} {c2[1]} {c2[2]} 16 15 3.16e-5 5e-5 8 64 5 {dep_use}'
            )
        sh_path = CDIR / "launch_phase3_w1.sh"
        sh_path.write_text("\n".join(sh_lines) + "\n")
        sh_path.chmod(0o755)
        print(f"Emitted {CDIR / 'phase3_w1_tpid.job'} & {sh_path}!")
        if a.submit_wave1:
            tpid_jid = subprocess.check_output(["sbatch", "--parsable", str(CDIR / "phase3_w1_tpid.job")], text=True).strip()
            print(f"  [SUBMIT P3-W1-TPID] job={tpid_jid}")
            tpdir = P3_ROOT / "tpid"
            def _sub_chain(cname, tptag, q, sep, pts, c1, c2, ls, lb, gwtol, wmax, nodes, np_, nsegs, dep0):
                d = P3_ROOT / "runs" / cname
                d.mkdir(parents=True, exist_ok=True)
                if (d / "DONE").exists():
                    return
                wall = "1:00:00"
                ckpt = "1000" if nodes <= 2 else "2500"
                dep = dep0
                jids = []
                for seg in range(1, nsegs + 1):
                    cmd = ["sbatch", "--parsable", "-N", str(nodes), "-t", wall, "-J", f"p3_{cname}_s{seg}", "-o", str(P3_ROOT / "logs" / f"{cname}_s{seg}-%j.out")]
                    if dep:
                        cmd += [f"--dependency={dep}"]
                    exp = (
                        f"ALL,CASE_DIR={d},TPID_DIR={tpdir}/{tptag},TPID_TAG={tptag},"
                        f"Q_VAL={q:.2f},SEP_VAL={sep:.1f},CHI1_X={c1[0]},CHI1_Y={c1[1]},CHI1_Z={c1[2]},"
                        f"CHI2_X={c2[0]},CHI2_Y={c2[1]},CHI2_Z={c2[2]},PT_SCALE={pts:.3f},"
                        f"LEV_SMALL={ls},LEV_BIG={lb},GW_WTOL={gwtol},WTOL_MAX={wmax},"
                        f"T_END=950,CKPT_FREQ={ckpt},NODES={nodes},NP={np_},MAX_D_UNBOUND=13.5"
                    )
                    cmd += [f"--export={exp}", str(CDIR / "run_live_case.job")]
                    jid = subprocess.check_output(cmd, text=True).strip()
                    jids.append(jid)
                    dep = f"afterany:{jid}"
                print(f"  [SUBMIT] {cname:26s} (L{ls}_{lb}, {nodes}N x {nsegs}h) -> {jids[0]}..{jids[-1]}")
            for c in w1_c:
                _sub_chain(c["name"], c["name"], c["q"], c["sep"], c["pt_scale"], c["chi1"], c["chi2"], 15, 14, "1e-4", "1e-4", 2, 16, 4, f"afterok:{tpid_jid}")
            for f in w1_f:
                dep0 = f"afterok:{tpid_jid}" if f["tpid_tag"].startswith("p3w1") else ""
                _sub_chain(f["name"], f["tpid_tag"], f["q"], f["sep"], f["pt_scale"], f["chi1"], f["chi2"], 16, 15, "3.16e-5", "5e-5", 8, 64, 4, dep0)


if __name__ == "__main__":
    main()
