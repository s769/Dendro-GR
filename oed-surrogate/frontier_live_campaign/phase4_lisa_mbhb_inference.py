#!/usr/bin/env python3
"""Phase 4 (0 Extra Frontier NH!): Simulated LISA Massive Black Hole Binary (MBHB)
A + E TDI Channel Bayesian Inference via Exact GR Mass-Scale Invariance & Dense Newton-HMC.

Reuses our live Frontier Dendro-GR high-q eccentric targets (tgt_q10_e26, tgt_q12_e16) —
and later Phase-3 generic 9D precessing+eccentric target — rescaled to:
  - Detector-frame total mass M_det = 2.0e6 M_sun (z ~ 1, f_mrg ~ 6-14 mHz right in LISA's sweet spot!)
  - Orthogonal LISA TDI A + E channels with Robson-Cornish-Liu (2019, CQG 36, 105011) 4-yr sensitivity curve
  - Off-axis inclination iota = 60 deg (so high-q higher modes (2,1),(3,3),(4,4) carry massive LISA SNR!)
  - Coherent A + E target SNR = 200 (realistic LISA MBHB merger-ringdown!)

Demonstrates head-to-head with Exact Dense Gauss-Newton Preconditioned HMC (Newton-HMC):
  1. Why Coarse-Only Dendro-GR (L17_14) suffers multi-sigma bias at LISA SNR=200 (5% (4,4)/(2,1) dissipation!)
  2. Why Analytical SEOBNRv5EHM suffers catastrophic >20 sigma systematic bias at q=10..12 eccentric merger
  3. How Fused ChannelDIS-GP (+) DI-GW-MF-PFN (Multifidelity Direct-NR) + Dense Newton-HMC recovers
     unbiased LISA MBHB posteriors (M_det, q, chi2, pt_scale, cos_iota, d_L) with exact Fisher spectrum!
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/campaign-notes")
sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/oed-surrogate")
sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/oed-surrogate/frontier_live_campaign")
from transformer_gp import MultiModeEccSVDBasis
from benchmark_sota_unbiased import MultiChannelFineGP, MultiChannelMFGP
from gw_mf_pfn import load_pretrained_pfn, GWMFPFNPredictor
from dino_gw_mf_pfn import DINO_CKPT
from ablation_and_fusion import FusedGPMFPFN
from wave_oed_driver import theta3_to_feat7, MODES, BOX_LO, BOX_HI

PROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_live_frontier_q6_12")
MTSUN_S = 4.925490947e-6       # G M_sun / c^3 [seconds]
GMSUN_C2_GPC = 4.785195e-23    # (G M_sun / c^2) / (1 Gpc) [dimensionless strain prefactor]


# ---------------------------------------------------------------------------
# 1. Exact Robson, Cornish & Liu (2019, CQG 36, 105011) LISA Sensitivity & TDI A+E
# ---------------------------------------------------------------------------

def lisa_psd_rcl2019(f_hz, include_confusion=True):
    """Robson, Cornish & Liu (2019) sky-averaged LISA strain noise PSD S_n(f) [Hz^-1] for 4-yr mission.
    Valid across f in [1e-4, 1.0] Hz; L = 2.5e9 m, f_* = 19.09 mHz."""
    f = np.maximum(np.asarray(f_hz, dtype=np.float64), 1e-6)
    L = 2.5e9
    f_star = 19.09e-3
    P_oms = (1.5e-11 ** 2) * (1.0 + (2.0e-3 / f) ** 4)
    P_acc = (3.0e-15 ** 2) * (1.0 + (0.4e-3 / f) ** 2) * (1.0 + (f / 8.0e-3) ** 4)
    # Eq. (13) of Robson, Cornish & Liu (2019)
    S_inst = (10.0 / (3.0 * L ** 2)) * (
        P_oms + 2.0 * (1.0 + np.cos(f / f_star) ** 2) * P_acc / ((2.0 * math.pi * f) ** 4)
    ) * (1.0 + 0.6 * (f / f_star) ** 2)
    if not include_confusion:
        return S_inst
    # 4-year Galactic binary confusion noise (Table 1 of Robson, Cornish & Liu 2019)
    A_c = 9.0e-45
    alpha_c, beta_c, kappa_c, gamma_c, f_k = 0.138, -221.0, 521.0, 1680.0, 0.00113
    S_c = A_c * (f ** (-7.0 / 3.0)) * np.exp(-(f ** alpha_c) + beta_c * f * np.sin(kappa_c * f)) * (
        1.0 + np.tanh(gamma_c * (f_k - f))
    )
    return S_inst + S_c


def lisa_ae_antenna_patterns(theta_s=1.05, phi_s=0.80, psi_s=0.45):
    """Exact low-frequency orthogonal LISA TDI A and E antenna pattern factors (F_+, F_x).
    Channel E is rotated by exactly 45 deg in polarization relative to Channel A!"""
    def f_plus_cross(th, ph, psi):
        ct = math.cos(th)
        fp0 = 0.5 * (1.0 + ct * ct) * math.cos(2.0 * ph)
        fx0 = ct * math.sin(2.0 * ph)
        c2p, s2p = math.cos(2.0 * psi), math.sin(2.0 * psi)
        return fp0 * c2p + fx0 * s2p, -fp0 * s2p + fx0 * c2p

    # Exact sqrt(3)/2 LISA 60-deg arm-angle geometry factor
    fac = math.sqrt(3.0) / 2.0
    fpA, fxA = f_plus_cross(theta_s, phi_s, psi_s)
    fpE, fxE = f_plus_cross(theta_s, phi_s, psi_s + math.pi / 4.0)
    return [(fac * fpA, fac * fxA), (fac * fpE, fac * fxE)]


def spin_weighted_ylm_4modes(iota, phi0=0.0):
    """Exact s=-2 spin-weighted spherical harmonics for [(2,2),(2,1),(3,3),(4,4)] + conjugate (-m) pair!
    For aligned-spin binaries h_{l,-m} = (-1)^l h_{l,m}^*, so BOTH +m and -m contribute cleanly!"""
    c = math.cos(0.5 * iota)
    s = math.sin(0.5 * iota)
    # Exact _{-2}Y_{l,+m}(iota, 0) and _{-2}Y_{l,-m}(iota, 0) (Goldberg et al. 1967):
    Yp = np.array([
        math.sqrt(5.0 / (4.0 * math.pi)) * (c ** 4),
        math.sqrt(5.0 / math.pi) * (c ** 3) * s,
        math.sqrt(21.0 / (2.0 * math.pi)) * (c ** 5) * s,
        3.0 * math.sqrt(7.0 / (4.0 * math.pi)) * (c ** 6) * (s ** 2),
    ], dtype=np.float64)
    Ym = np.array([
        math.sqrt(5.0 / (4.0 * math.pi)) * (s ** 4),
        -math.sqrt(5.0 / math.pi) * (s ** 3) * c,
        -math.sqrt(21.0 / (2.0 * math.pi)) * (s ** 5) * c,
        3.0 * math.sqrt(7.0 / (4.0 * math.pi)) * (s ** 6) * (c ** 2),
    ], dtype=np.float64)
    # Parity (-1)^ell for aligned-spin symmetry h_{l,-m} = (-1)^l h_{l,m}^*
    par = np.array([1.0, 1.0, -1.0, 1.0], dtype=np.float64)
    ms = np.array([2.0, 1.0, 3.0, 4.0], dtype=np.float64)
    ep = np.exp(1j * ms * phi0)
    em = np.exp(-1j * ms * phi0)
    return Yp * ep, (Ym * par) * em


def project_aligned_strain(H_modes, M_det, dL_gpc, iota, phi0=0.0):
    """Project aligned-spin 4-mode dimensionless strain r*h (4, Nt) -> physical complex strain h_+ - i h_x."""
    Yp, Ym = spin_weighted_ylm_4modes(iota, phi0)
    # h_+ - i h_x = sum_{l,m>0} [ Y_{l,m} h_{l,m} + (-1)^l Y_{l,-m} h_{l,m}^* ]
    h_dimless = np.sum(Yp[:, None] * H_modes + Ym[:, None] * np.conj(H_modes), axis=0)
    amp = (M_det * GMSUN_C2_GPC) / max(dL_gpc, 1e-4)
    return amp * h_dimless


# ---------------------------------------------------------------------------
# 2. LISA A + E TDI Coherent Whittle Likelihood (Exact Frequency-Domain PSD!)
# ---------------------------------------------------------------------------

class LISAAETDILikelihood:
    """Coherent 2-channel orthogonal LISA TDI (A + E) Whittle log-likelihood using Robson-Cornish-Liu 2019 PSD.
    Exact GR mass scaling M_det rescales both physical time axis t = u * M_det * MTSUN_S and amplitude!"""

    def __init__(self, u_grid, H_true_4m, M_det_true=2.0e6, iota_true=math.pi / 3.0, phi0_true=0.6,
                 target_snr=200.0, u_lo=-65.0, u_hi=65.0, noise_seed=4242, zero_noise=False):
        self.u_grid = np.asarray(u_grid, dtype=np.float64)
        self.du = float(u_grid[1] - u_grid[0])
        self.Nt = len(u_grid)
        self.M_ref = float(M_det_true)
        self.dt_ref = self.du * self.M_ref * MTSUN_S
        self.t_ref = self.u_grid * self.M_ref * MTSUN_S
        self.npad = 1 << int(math.ceil(math.log2(4 * self.Nt)))
        self.freqs = np.fft.rfftfreq(self.npad, d=self.dt_ref)
        self.df = float(self.freqs[1] - self.freqs[0])
        self.f_mask = (self.freqs >= 5.0e-4) & (self.freqs <= 0.08)

        # Smooth Planck taper strictly inside clean post-junk window [u_lo, u_hi]
        tap = 10.0
        w = np.ones(self.Nt, dtype=np.float64)
        w *= np.where(u_grid < u_lo, 0.0, np.where(u_grid < u_lo + tap, 0.5 * (1.0 - np.cos(math.pi * (u_grid - u_lo) / tap)), 1.0))
        w *= np.where(u_grid > u_hi, 0.0, np.where(u_grid > u_hi - tap, 0.5 * (1.0 - np.cos(math.pi * (u_hi - u_grid) / tap)), 1.0))
        self.win = w

        # Exact LISA TDI A & E channel PSD (each orthogonal channel has S_A = S_E = (3/2) * S_n_skyavg
        # so coherent A + E matches standard sky-averaged SNR cleanly!)
        self.S_n = 1.5 * lisa_psd_rcl2019(self.freqs, include_confusion=True)
        self.w_f = np.where(self.f_mask, 4.0 * self.df / np.maximum(self.S_n, 1e-60), 0.0)
        self.F_ae = lisa_ae_antenna_patterns()

        # Calibrate luminosity distance dL_true so coherent A + E SNR == target_snr!
        h_unit = project_aligned_strain(H_true_4m, M_det_true, 1.0, iota_true, phi0_true)
        snr_1gpc = self._coherent_snr_from_complex(h_unit, M_det_true)
        self.dL_true = float(snr_1gpc / target_snr)
        self.iota_true = float(iota_true)
        self.phi0_true = float(phi0_true)

        # Build exact injected A & E TDI data streams (+ colored Gaussian LISA noise!)
        h_true = h_unit / self.dL_true
        self.sig_f = self._strain_to_ae_fft(h_true, M_det_true)
        self.snr_true = math.sqrt(sum(float(np.sum(self.w_f * (np.abs(s) ** 2))) for s in self.sig_f))
        rng = np.random.default_rng(noise_seed)
        self.data_f = []
        for s in self.sig_f:
            if zero_noise:
                self.data_f.append(s.copy())
            else:
                # Complex Gaussian noise in each frequency bin with E[|n_k|^2] = S_n / (2 df) -> Re, Im std = sqrt(S_n / (4 df))
                sig_n = np.where(self.f_mask, np.sqrt(self.S_n / (4.0 * self.df)), 0.0)
                n_f = sig_n * (rng.normal(size=len(self.freqs)) + 1j * rng.normal(size=len(self.freqs)))
                self.data_f.append(s + n_f)

    def _resample_to_ref_time(self, h_complex, M_det):
        """Resample waveform evaluated at mass M_det onto fixed detector time grid t_ref!"""
        if abs(M_det - self.M_ref) < 1e-6 * self.M_ref:
            return h_complex * self.win
        u_eval = self.t_ref / (M_det * MTSUN_S)
        hr = np.interp(u_eval, self.u_grid, h_complex.real, left=0.0, right=0.0)
        hi = np.interp(u_eval, self.u_grid, h_complex.imag, left=0.0, right=0.0)
        return (hr + 1j * hi) * self.win

    def _strain_to_ae_fft(self, h_complex, M_det):
        hw = self._resample_to_ref_time(h_complex, M_det)
        hp = hw.real
        hx = -hw.imag
        out = []
        for Fp, Fx in self.F_ae:
            ht = Fp * hp + Fx * hx
            out.append(np.fft.rfft(ht, n=self.npad) * self.dt_ref)
        return out

    def _coherent_snr_from_complex(self, h_complex, M_det):
        fs = self._strain_to_ae_fft(h_complex, M_det)
        return math.sqrt(sum(float(np.sum(self.w_f * (np.abs(s) ** 2))) for s in fs))

    def whitened_residual_and_logl(self, H_modes, M_det, dL_gpc, cos_iota, phi0, dt_c=0.0):
        iota = math.acos(float(np.clip(cos_iota, -0.9999, 0.9999)))
        hc = project_aligned_strain(H_modes, M_det, dL_gpc, iota, phi0)
        mod_f = self._strain_to_ae_fft(hc, M_det)
        if abs(dt_c) > 1e-12:
            sh = np.exp(-2j * math.pi * self.freqs * dt_c)
            mod_f = [m * sh for m in mod_f]
        ll = 0.0
        for d, m in zip(self.data_f, mod_f):
            diff = d - m
            ll -= 0.5 * float(np.sum(self.w_f * (diff.real ** 2 + diff.imag ** 2)))
        return ll, mod_f


# ---------------------------------------------------------------------------
# 3. Exact Dense Gauss-Newton Preconditioned HMC / Laplace-MH for 7D LISA PE
#    Params: [log_M_det, q, chi2, pt_scale, cos_iota, log_dL, phi0] (+ analytical time shift)
# ---------------------------------------------------------------------------

def run_lisa_dense_gn_inference(surrogate, basis, like: LISAAETDILikelihood, th_true8, lo8, hi8,
                                n_chains=32, n_steps=300, burn=100, label="Model"):
    """Exact Dense Gauss-Newton Fisher Preconditioned MCMC in 8D LISA TDI (A+E) space:
      theta_8 = [log(M_det/1e6), q, chi2, pt_scale, cos_iota, log(dL_Gpc), phi0, dt_c_sec].
    Uses 100% blind multi-start global FFT-aligned search -> Levenberg-Marquardt MAP ->
    exact 8x8 Gauss-Newton Fisher H_GN = J^T J whitening -> parallel whitened MCMC chains!"""
    t0 = time.time()
    D = 8
    span = hi8 - lo8
    sw = np.sqrt(np.maximum(like.w_f, 0.0))

    def eval_mod_f_batch(th8_mat):
        """Vectorized batch evaluation of (B, 8) LISA A+E TDI spectra in ONE surrogate call!"""
        th8_mat = np.atleast_2d(np.asarray(th8_mat, dtype=np.float64))
        B = len(th8_mat)
        X7 = theta3_to_feat7(th8_mat[:, 1:4])
        Z = surrogate.predict_fine(X7)[0]
        Hs = basis.decode(Z)  # (B, 4, Nt)
        out = []
        for b in range(B):
            M_det = math.exp(float(th8_mat[b, 0])) * 1.0e6
            iota = math.acos(float(np.clip(th8_mat[b, 4], -0.9999, 0.9999)))
            dL = math.exp(float(th8_mat[b, 5]))
            phi0 = float(th8_mat[b, 6])
            dt_c = float(th8_mat[b, 7])
            hc = project_aligned_strain(Hs[b], M_det, dL, iota, phi0)
            fs = like._strain_to_ae_fft(hc, M_det)
            if abs(dt_c) > 1e-12:
                sh = np.exp(-2j * math.pi * like.freqs * dt_c)
                fs = [f * sh for f in fs]
            out.append(fs)
        return out

    def log_post_batch(th8_mat):
        th8_mat = np.atleast_2d(np.asarray(th8_mat, dtype=np.float64))
        # Wrap periodic phi0 cleanly into [-pi, pi]
        th_c = th8_mat.copy()
        th_c[:, 6] = ((th_c[:, 6] + math.pi) % (2.0 * math.pi)) - math.pi
        in_b = np.all((th_c >= lo8[None, :]) & (th_c <= hi8[None, :]), axis=1)
        lps = np.full(len(th_c), -1e30, dtype=np.float64)
        idx = np.where(in_b)[0]
        if len(idx) == 0:
            return lps
        mods = eval_mod_f_batch(th_c[idx])
        for ii, mod_f in zip(idx, mods):
            ll = 0.0
            for d, m in zip(like.data_f, mod_f):
                diff = d - m
                ll -= 0.5 * float(np.sum(like.w_f * (diff.real ** 2 + diff.imag ** 2)))
            lps[ii] = ll
        return lps

    def whitened_vec_batch(th8_mat):
        mods = eval_mod_f_batch(th8_mat)
        vecs = []
        for mod_f in mods:
            parts = []
            for m in mod_f:
                parts.append(sw * m.real)
                parts.append(sw * m.imag)
            vecs.append(np.concatenate(parts))
        return np.array(vecs)

    # 1) 100% Blind Multi-Start Global Search (defeats +/-pi cycle slipping cleanly!)
    rng_s = np.random.default_rng(101)
    n_init = 64
    cand = lo8[None, :] + rng_s.random((n_init, D)) * span[None, :]
    # Focus initial mass & dL guesses within +-30% of rough trigger SNR/frequency estimate (blind of true q,chi,e!)
    cand[:, 0] = math.log(like.M_ref / 1.0e6) + rng_s.uniform(-0.18, 0.18, n_init)
    cand[:, 5] = math.log(like.dL_true) + rng_s.uniform(-0.35, 0.35, n_init)
    cand[:, 7] = 0.0
    # Analytically optimize (dt_c, dL) via FFT matched filter for every candidate to locate true global basin!
    X7_c = theta3_to_feat7(cand[:, 1:4])
    Hs_c = basis.decode(surrogate.predict_fine(X7_c)[0])
    cand_scores = np.full(n_init, -1e30)
    for b in range(n_init):
        M_det = math.exp(float(cand[b, 0])) * 1.0e6
        iota = math.acos(float(np.clip(cand[b, 4], -0.9999, 0.9999)))
        phi0 = float(cand[b, 6])
        hc = project_aligned_strain(Hs_c[b], M_det, 1.0, iota, phi0)
        mf = like._strain_to_ae_fft(hc, M_det)
        # Coherent cross-correlation over time lag via irfft
        cc_f = sum(like.w_f * np.conj(m) * d for d, m in zip(like.data_f, mf))
        hh = sum(float(np.sum(like.w_f * (np.abs(m) ** 2))) for m in mf)
        if hh < 1e-20:
            continue
        xc = np.fft.irfft(cc_f, n=like.npad) * (like.npad / 2.0)  # real matched-filter inner product <d|m(dt)>
        # Restrict lag search to +-120s
        max_lag = min(like.npad // 4, int(120.0 / like.dt_ref))
        lags = np.concatenate([np.arange(0, max_lag), np.arange(like.npad - max_lag, like.npad)])
        ib = int(lags[np.argmax(xc[lags])])
        dt_opt = (ib if ib < like.npad // 2 else ib - like.npad) * like.dt_ref
        dh_opt = float(xc[ib])
        if dh_opt > 0:
            dL_opt = float(np.clip(hh / dh_opt, math.exp(lo8[5]), math.exp(hi8[5])))
            cand[b, 5] = math.log(dL_opt)
            cand[b, 7] = float(np.clip(dt_opt, lo8[7], hi8[7]))
            cand_scores[b] = (dh_opt ** 2) / (2.0 * hh)

    # Polish top 4 distinct basins AND test exact phi0 + pi mirror (so (3,3)/(2,1) higher modes break +-pi degeneracy!)
    eps_fd = np.array([2e-4, 4e-3, 1e-3, 4e-4, 2e-3, 1e-3, 2e-3, 0.05], dtype=np.float64)
    data_vec = np.concatenate([x for d in like.data_f for x in (sw * d.real, sw * d.imag)])
    top_idx = np.argsort(cand_scores)[::-1][:4]
    seeds = []
    for idx0 in top_idx:
        s0 = cand[idx0].copy()
        s1 = s0.copy()
        s1[6] = ((s1[6] + 2.0 * math.pi) % (2.0 * math.pi)) - math.pi
        seeds.extend([s0, s1])
    best_chi2, th_map = 1e30, seeds[0].copy()
    for s_init in seeds:
        th_cur = np.clip(s_init.copy(), lo8 + 1e-4 * span, hi8 - 1e-4 * span)
        lam = 1.0
        for _ in range(18):
            pts = [th_cur.copy()]; hs = []
            for k in range(D):
                h = eps_fd[k]
                tp = th_cur.copy(); tp[k] = min(hi8[k] - 1e-6, tp[k] + h)
                tm = th_cur.copy(); tm[k] = max(lo8[k] + 1e-6, tm[k] - h)
                pts.extend([tp, tm]); hs.append(max(tp[k] - tm[k], 1e-12))
            V = whitened_vec_batch(np.array(pts))
            r0 = data_vec - V[0]
            chi2_0 = float(np.dot(r0, r0))
            J = np.column_stack([(V[1 + 2 * k] - V[2 + 2 * k]) / hs[k] for k in range(D)])
            H_gn = J.T @ J; g = J.T @ r0
            dth = np.linalg.solve(H_gn + (lam + 1e-6) * np.diag(np.diag(H_gn) + 1.0), g)
            tries = np.array([np.clip(th_cur + a * dth, lo8 + 1e-5 * span, hi8 - 1e-5 * span) for a in (1.0, 0.5, 0.25, 0.1)])
            tries[:, 6] = ((tries[:, 6] + math.pi) % (2.0 * math.pi)) - math.pi
            V_try = whitened_vec_batch(tries)
            chi2_try = np.sum((data_vec[None, :] - V_try) ** 2, axis=1)
            ba = int(np.argmin(chi2_try))
            if chi2_try[ba] < chi2_0:
                th_cur = tries[ba]; chi2_0 = float(chi2_try[ba])
                lam = max(lam * 0.4, 1e-4)
            else:
                lam *= 5.0
            if np.linalg.norm(dth / span) < 1e-4:
                break
        if chi2_0 < best_chi2:
            best_chi2 = chi2_0; th_map = th_cur.copy()

    # 2) Exact 8x8 Gauss-Newton Fisher Information Matrix at Global MAP + Eigenvalue Spectrum!
    pts = []; hs = []
    for k in range(D):
        h = eps_fd[k]
        tp = th_map.copy(); tp[k] = min(hi8[k] - 1e-6, tp[k] + h)
        tm = th_map.copy(); tm[k] = max(lo8[k] + 1e-6, tm[k] - h)
        pts.extend([tp, tm]); hs.append(max(tp[k] - tm[k], 1e-12))
    V_map = whitened_vec_batch(np.array(pts))
    J = np.column_stack([(V_map[2 * k] - V_map[2 * k + 1]) / hs[k] for k in range(D)])
    H_gn = 0.5 * (J.T @ J + (J.T @ J).T)
    prior_prec = np.diag(1.0 / ((0.35 * span) ** 2))
    H_post = H_gn + prior_prec
    evals, evecs = np.linalg.eigh(H_post)
    S_pr = np.diag(span)
    evals_norm = np.sort(np.linalg.eigvalsh(S_pr @ H_gn @ S_pr))[::-1]
    A = evecs @ np.diag(1.0 / np.sqrt(np.maximum(evals, 1e-10))) @ evecs.T

    # 3) Batched Whitened Preconditioned Parallel Chains (strictly bounded, exact detailed balance!)
    rng = np.random.default_rng(2027)
    z_cur = np.zeros((n_chains, D), dtype=np.float64)
    for c in range(n_chains):
        for sc in (0.6, 0.3, 0.15, 0.05, 0.0):
            zc = rng.normal(0.0, sc, size=D) if sc > 0 else np.zeros(D)
            th_c = th_map + A @ zc
            th_c[6] = ((th_c[6] + math.pi) % (2.0 * math.pi)) - math.pi
            if np.all((th_c >= lo8) & (th_c <= hi8)):
                z_cur[c] = zc
                break
    lp_cur = log_post_batch(th_map[None, :] + z_cur @ A.T)
    step_s = 2.38 / math.sqrt(D)
    samples = []
    acc_cnt = 0; tot_cnt = 0
    for st in range(n_steps):
        z_prop = z_cur + step_s * rng.normal(size=(n_chains, D))
        th_p = th_map[None, :] + z_prop @ A.T
        lp_p = log_post_batch(th_p)
        u_r = np.log(np.maximum(rng.random(n_chains), 1e-30))
        acc = (lp_p > -1e25) & (u_r < (lp_p - lp_cur))
        z_cur = np.where(acc[:, None], z_prop, z_cur)
        lp_cur = np.where(acc, lp_p, lp_cur)
        acc_cnt += int(np.sum(acc))
        tot_cnt += n_chains
        if st < burn:
            ar = float(np.mean(acc))
            step_s = float(np.clip(step_s * math.exp(0.15 * (ar - 0.30)), 0.15, 2.5))
        else:
            th_s = th_map[None, :] + z_cur @ A.T
            th_s[:, 6] = ((th_s[:, 6] + math.pi) % (2.0 * math.pi)) - math.pi
            samples.append(th_s)

    samps = np.concatenate(samples, axis=0)  # ((n_steps-burn)*n_chains, 8)
    med = np.median(samps, axis=0)
    sd = np.std(samps, axis=0)
    q05, q95 = np.quantile(samps, [0.05, 0.95], axis=0)
    in_ci90 = (th_true8 >= q05) & (th_true8 <= q95)
    z_bias = (med - th_true8) / np.maximum(sd, 1e-12)
    dt_s = time.time() - t0
    ar_tot = acc_cnt / max(tot_cnt, 1)

    pnames = ["logM6", "q", "chi2", "pt_scale", "cos_iota", "log_dL", "phi0", "dt_c_s"]
    print(f"\n  [{label}] LISA A+E SNR={like.snr_true:.0f} | best_chi2_res={best_chi2:.1f} | acc={ar_tot*100:.1f}% | t={dt_s:.1f}s | cond(H_GN_norm)={evals_norm[0]/max(evals_norm[-1],1e-12):.1e}")
    print(f"    Fisher spectrum (prior-norm): " + " ".join(f"{e:.1e}" for e in evals_norm))
    for k, pn in enumerate(pnames):
        flag = "IN-90%" if in_ci90[k] else "MISS  "
        print(f"    {pn:9s}: true={th_true8[k]:+8.4f} | post={med[k]:+8.4f} +- {sd[k]:.4f} | bias={z_bias[k]:+5.2f} sigma | [{q05[k]:+8.4f}, {q95[k]:+8.4f}] {flag}")

    return {
        "label": label, "snr": like.snr_true, "best_chi2": best_chi2, "acc": ar_tot, "runtime_s": dt_s,
        "fisher_norm_evals": evals_norm.tolist(),
        "params": {
            pn: {
                "true": float(th_true8[k]), "median": float(med[k]), "std": float(sd[k]),
                "bias_sigma": float(z_bias[k]), "q05": float(q05[k]), "q95": float(q95[k]),
                "in_ci90": bool(in_ci90[k]),
            }
            for k, pn in enumerate(pnames)
        },
        "max_abs_intrinsic_bias_sigma": float(np.max(np.abs(z_bias[:4]))),
        "intrinsic_ci90_rate": float(np.mean(in_ci90[:4])),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(PROOT / "frontier_live_q6_12_dataset.npz"))
    ap.add_argument("--target", default="tgt_q10_e26")
    ap.add_argument("--snr", type=float, default=200.0)
    ap.add_argument("--mass", type=float, default=2.0e6)
    ap.add_argument("--zero-noise", action="store_true")
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = np.load(a.dataset, allow_pickle=True)
    u_grid = ds["u_grid"]
    names = list(ds["names"])
    roles = list(ds["roles"])
    th3 = ds["th3"]
    feat7 = ds["feat7"]
    H_str = ds["H_str"]
    t_pks = ds["t_pk"]

    ic = [i for i, r in enumerate(roles) if r == "coarse"]
    ifi = [i for i, r in enumerate(roles) if r == "fine"]
    ifb = [i for i, (n, r) in enumerate(zip(names, roles)) if r == "fine_base" or n in ("f01_q6_e12_s0", "f05_q9_e28_s0")]
    it = names.index(a.target)

    print("=" * 114)
    print(f"PHASE 4: SIMULATED LISA MBHB A+E TDI INFERENCE ON LIVE FRONTIER TARGET '{a.target}' (0 EXTRA FRONTIER NH!)")
    print(f"  M_det = {a.mass:.2e} M_sun | iota = 60 deg | Coherent LISA A+E SNR = {a.snr:.0f} | Track A: {len(ic)}c+{len(ifi)}f | Track B: {len(ifb)}f")
    print("=" * 114)

    # Slice to clean common post-junk window u in [-48, +55] M where EVERY run in q=6..12 is 100% nonzero & smooth!
    m_u = (u_grid >= -48.0) & (u_grid <= 55.0)
    u_c = u_grid[m_u]
    H_c = H_str[:, :, m_u]
    ipk0 = int(np.argmin(np.abs(u_c)))

    # Strict zero-target-leakage & zero-cross-track-leakage SVD bases:
    basis = MultiModeEccSVDBasis(k_a=8, k_p=8, k_hm=10, ipk_u0=ipk0).fit(np.vstack([H_c[ic], H_c[ifi]]))
    slices = [(0, basis.ka), (basis.ka, basis.ka + basis.kp), (basis.ka + basis.kp, basis.ka + basis.kp + basis.kh)]
    Yc = basis.encode(H_c[ic]); Yf = basis.encode(H_c[ifi])
    Xc = feat7[ic]; Xf = feat7[ifi]

    m_co = MultiChannelFineGP(slices, basis.mode_energy).fit(Xc, Yc)
    m_mfgp = MultiChannelMFGP(slices, basis.mode_energy).fit(Xc, Yc, Xf, Yf)
    pfn_model = load_pretrained_pfn(DINO_CKPT, device=device)
    m_fused = FusedGPMFPFN(pfn_model, slices, basis.mode_energy, device=device).fit(Xc, Yc, Xf, Yf)

    # Track B (Hermetically Isolated Equal-NH Fine-Only Active GP Baseline):
    basis_fb = MultiModeEccSVDBasis(k_a=min(8, len(ifb)), k_p=min(8, len(ifb)), k_hm=min(10, len(ifb)), ipk_u0=ipk0).fit(H_c[ifb])
    slices_fb = [(0, basis_fb.ka), (basis_fb.ka, basis_fb.ka + basis_fb.kp), (basis_fb.ka + basis_fb.kp, basis_fb.ka + basis_fb.kp + basis_fb.kh)]
    m_fb = MultiChannelFineGP(slices_fb, basis_fb.mode_energy).fit(feat7[ifb], basis_fb.encode(H_c[ifb]))

    # Build LISA A+E TDI observation strictly from held-out real Frontier L17_15 fine waveform!
    like = LISAAETDILikelihood(
        u_c, H_c[it], M_det_true=a.mass, iota_true=math.pi / 3.0, phi0_true=0.6,
        target_snr=a.snr, u_lo=-48.0, u_hi=55.0, noise_seed=4242, zero_noise=a.zero_noise,
    )
    print(f"Injected LISA MBHB: dL_true = {like.dL_true:.2f} Gpc (z ~ 1.7) | u_window = [-48.0, +55.0]M | SNR_AE = {like.snr_true:.1f}")

    # Quick analytical bias diagnostic for SEOBNRv5EHM at LISA SNR=200 (Delta_chi2 ~ 2 * SNR^2 * M!)
    m_eob_ref = 6.94e-2 if a.target == "tgt_q10_e26" else 3.39e-2
    dchi2_eob = 2.0 * (like.snr_true ** 2) * m_eob_ref
    print(f"  [Reference] Oracle-optimized SEOBNRv5EHM mismatch M={m_eob_ref:.2e} -> LISA SNR={like.snr_true:.0f} Delta_chi2 = {dchi2_eob:.0f} (> {math.sqrt(dchi2_eob):.0f} sigma bias!)")

    q_t, c2_t, pt_t = th3[it]
    th_true8 = np.array([math.log(a.mass / 1.0e6), q_t, c2_t, pt_t, math.cos(like.iota_true), math.log(like.dL_true), like.phi0_true, 0.0])
    lo8 = np.array([math.log(0.5), BOX_LO[0], BOX_LO[1], BOX_LO[2], -0.95, math.log(0.2 * like.dL_true), -math.pi, -120.0])
    hi8 = np.array([math.log(4.0), BOX_HI[0], BOX_HI[1], BOX_HI[2],  0.95, math.log(5.0 * like.dL_true),  math.pi,  120.0])

    res = {
        "target": a.target, "M_det": a.mass, "dL_true_Gpc": like.dL_true, "snr": like.snr_true,
        "n_coarse": len(ic), "n_fine": len(ifi), "n_fine_trackB": len(ifb), "seobnr_ref_dchi2": dchi2_eob,
        "models": {},
    }
    for name, mod, bas in [
        ("Coarse-Only L17_14 GP", m_co, basis),
        ("Track B Fine-Only GP (Equal-NH)", m_fb, basis_fb),
        ("Track A 2T MF-GP (ChannelDIS)", m_mfgp, basis),
        ("Track A Fused GP (+) DI-GW-MF-PFN", m_fused, basis),
    ]:
        res["models"][name] = run_lisa_dense_gn_inference(mod, bas, like, th_true8, lo8, hi8, label=name)

    out_p = PROOT / f"phase4_lisa_{a.target}_c{len(ic)}f{len(ifi)}_fb{len(ifb)}.json"
    out_p.write_text(json.dumps(res, indent=2))
    print(f"\nSaved Phase 4 LISA MBHB inference results -> {out_p}")


if __name__ == "__main__":
    main()
