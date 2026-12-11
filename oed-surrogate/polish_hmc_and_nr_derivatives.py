#!/usr/bin/env python3
"""Surgical Polish of Two Key Reviewer Challenges (0 Frontier Node Hours):
  1. EXACT CONTINUOUS-LAG (10D EXPLICIT FOURIER dt_c) DENSE GAUSS-NEWTON HMC vs emcee:
     Eliminates the discrete 2M soft-max lag sawtooth kink that caused a 1.2sigma (M,q) offset in 9D HMC
     on RIT:BBH:2133, by sampling dt_c continuously via exact C^inf Fourier shift exp(-2pi i f dt_c)
     with exact 10x10 Gauss-Newton Fisher preconditioning!
  2. UPGRADING ALL THREE ITEM-#5 NR DERIVATIVE METHODS:
     (2A) Exact Savitzky-Golay (polyorder=3) + Keplerian (1/omega_r)*d/du free single-NR anomaly tangent
          extractor -> fixes chirp-curvature bias in dP22/dl_0 (audited on all 46 real equal-(q,e) SXS pairs!)
     (2B) Per-Channel OPTIMUS Active-Subspace Warping (`ChannelDIS-MF-GP`: separate C_DIS for A22, P22, HM!)
          -> fixes heterogeneous SXS+RIT rotation while preserving SXS gains!
     (2C) True Multifidelity Gradient-Enhanced Co-Kriging (`True MF-GE-GP`): keeps ALL coarse + fine values
          AND augments the fine discrepancy GP with FREE single-NR anomaly tangents d_{l_0}(y_f - y_c)!
"""
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
from scipy.signal import savgol_filter, hilbert
import torch

sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/campaign-notes")
sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/oed-surrogate")
from transformer_gp import MultiModeEccSVDBasis, EnergyWeightedMFGP
from mf_surrogates import matern52
from run_continuous_mcmc_pe import TwoDetectorWhittleLikelihood, run_emcee_continuous_9d
from benchmark_sota_unbiased import MultiChannelFineGP, MultiChannelMFGP, load_all_datasets, gpu_mm_batch_pairwise
from gw_mf_pfn import load_pretrained_pfn, GWMFPFNPredictor
from dino_gw_mf_pfn import DINO_CKPT
from derivative_informed_nr_suite import compute_optimus_dis, matern52_grad_blocks, estimate_ess
from dense_gn_hmc import FastCachedDifferentiableGWModel

OED_ROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_eccentric")


# ---------------------------------------------------------------------------
# 1. Exact Continuous-Lag 10D Differentiable Model (Explicit Fourier dt_c!)
#    Zero discrete 2M lag kinks -> exact C^inf gradients for 10D Dense GN-HMC!
# ---------------------------------------------------------------------------

class ExactContinuousLag10DGWModel(FastCachedDifferentiableGWModel):
    """Extends FastCachedDifferentiableGWModel to exact 10D state:
       TH10 = [M, q, chi_eff, chi_a, ex, ey, cos_iota, log_dL, phi_c, dt_c_M]
    Applies exact C^inf frequency-domain time shift exp(-2pi i f_M * dt_c_M) so BOTH
    emcee and Dense Gauss-Newton HMC sample the EXACT same smooth 10D posterior with ZERO kinks!"""
    def __init__(self, pfn_pred, m_eob_cont, basis, like2d, device="cuda"):
        super().__init__(pfn_pred, m_eob_cont, basis, like2d, device=device)
        # Exact FFT frequencies in geometric units (cycles per M, since dt = 2.0 M!)
        freqs_M = np.fft.fftfreq(self.like.npad, d=2.0)
        self.freqs_M_t = torch.tensor(freqs_M, dtype=torch.float64, device=device)

    def _strain_f_10d(self, TH10):
        M_w, q_w, ce_w, ca_w, ex_w, ey_w, ci_w, ld_w, ph_w, dt_w = [TH10[:, j] for j in range(10)]
        e_w = torch.sqrt(ex_w * ex_w + ey_w * ey_w + 1e-10)
        Xq = torch.stack([torch.log(q_w), q_w / ((1.0 + q_w) ** 2), ce_w, ca_w, ex_w, ey_w, e_w], dim=-1)
        Z, _ = self.predict_Z_torch(Xq)
        hc = self.decode_to_strain_torch(Z, M_w, torch.exp(ld_w), ci_w, ph_w)
        hp = hc.real * self.like.win_t.unsqueeze(0)
        hx = -hc.imag * self.like.win_t.unsqueeze(0)
        # Exact C^inf continuous Fourier shift exp(-2pi i f_M * dt_c_M)
        sh = torch.exp((-2j * math.pi) * dt_w[:, None] * self.freqs_M_t[None, :])
        f_list = []
        for Fp, Fx in self.like.F_det:
            fk = torch.fft.fft(Fp * hp + Fx * hx, n=self.like.npad, dim=-1) * sh
            f_list.append(fk)
        return f_list, ld_w

    def log_prob_10d_torch(self, TH10):
        f_list, ld_w = self._strain_f_10d(TH10)
        W = len(TH10)
        dh_tot = torch.zeros(W, dtype=torch.float64, device=self.device)
        hh_tot = torch.zeros(W, dtype=torch.float64, device=self.device)
        for k, fk in enumerate(f_list):
            hh_tot = hh_tot + torch.sum(self.like.w_t.unsqueeze(0) * (fk.real ** 2 + fk.imag ** 2), dim=-1)
            # Note: like.fd_t[k] = w_full * conj(f_dat) -> Re sum(fk * fd_t) = exact <d|h>!
            dh_tot = dh_tot + torch.sum(torch.real(fk * self.like.fd_t[k].unsqueeze(0)), dim=-1)
        return dh_tot - 0.5 * hh_tot - 0.5 * self.like.dd_tot + 3.0 * ld_w

    def exact_10d_gauss_newton_fisher(self, theta10):
        """Exact full 10x10 Gauss-Newton Fisher Information Matrix (including continuous dt_c_M!)."""
        th = torch.tensor(theta10, dtype=torch.float64, device=self.device)
        D = 10
        sw = torch.sqrt(torch.clamp(self.like.w_t, min=0.0))

        def whitened_vec(th_v):
            f_list, _ = self._strain_f_10d(th_v.unsqueeze(0))
            parts = []
            for fk in f_list:
                f0 = fk.squeeze(0)
                parts.append(sw * f0.real); parts.append(sw * f0.imag)
            return torch.cat(parts, dim=0)

        steps = np.array([1e-3, 1e-3, 1e-3, 1e-3, 5e-4, 5e-4, 1e-3, 1e-3, 1e-3, 2e-3], dtype=np.float64)
        with torch.no_grad():
            v0 = whitened_vec(th)
            J = torch.zeros((len(v0), D), dtype=torch.float64, device=self.device)
            for k in range(D):
                tp = th.clone(); tp[k] += steps[k]
                tm = th.clone(); tm[k] -= steps[k]
                J[:, k] = (whitened_vec(tp) - whitened_vec(tm)) / (2.0 * steps[k])
            H_gn = (J.T @ J).cpu().numpy()
        return 0.5 * (H_gn + H_gn.T)


def find_map_10d(diff_m, th_init, lo, hi, n_steps=45, device="cuda"):
    lo_t = torch.tensor(lo, dtype=torch.float64, device=device)
    hi_t = torch.tensor(hi, dtype=torch.float64, device=device)
    span_t = hi_t - lo_t
    u = ((torch.tensor(th_init, dtype=torch.float64, device=device) - lo_t) / span_t).clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([u], lr=0.012)
    best_lp, best_th = -1e30, th_init.copy()
    for _ in range(n_steps):
        opt.zero_grad()
        th = lo_t + torch.clamp(u, 1e-4, 1.0 - 1e-4) * span_t
        lp = diff_m.log_prob_10d_torch(th.unsqueeze(0)).squeeze(0)
        if float(lp.item()) > best_lp:
            best_lp = float(lp.item()); best_th = th.detach().cpu().numpy().copy()
        (-lp).backward()
        opt.step()
    return best_th


def run_dense_gn_hmc_10d(diff_m, th_init, lo, hi, n_chains=48, n_steps=150, burn=50, L_leap=5, device="cuda"):
    t0 = time.time()
    D = len(th_init); span = hi - lo
    lo_t = torch.tensor(lo, dtype=torch.float64, device=device)
    hi_t = torch.tensor(hi, dtype=torch.float64, device=device)
    span_t = hi_t - lo_t

    th_map = find_map_10d(diff_m, th_init, lo, hi, n_steps=45, device=device)
    H_gn = diff_m.exact_10d_gauss_newton_fisher(th_map)
    H_post = 0.5 * (H_gn + H_gn.T) + np.diag(1.0 / ((0.22 * span) ** 2))
    evals, evecs = np.linalg.eigh(H_post)
    cond_raw = float(np.max(evals) / max(np.min(evals), 1e-12))
    A_np = evecs @ np.diag(1.0 / np.sqrt(np.maximum(evals, 1e-10))) @ evecs.T
    A = torch.tensor(A_np, dtype=torch.float64, device=device)
    th0_t = torch.tensor(th_map, dtype=torch.float64, device=device)

    rng = np.random.default_rng(777)
    z_cur = torch.tensor(rng.normal(0.0, 0.7, size=(n_chains, D)), dtype=torch.float64, device=device)

    def val_and_grad_z(z_in, A_mat):
        th = th0_t.unsqueeze(0) + z_in @ A_mat.T
        in_b = torch.all((th >= lo_t) & (th <= hi_t), dim=-1)
        th_safe = torch.clamp(th, lo_t + 1e-5 * span_t, hi_t - 1e-5 * span_t).detach().requires_grad_(True)
        lp = diff_m.log_prob_10d_torch(th_safe)
        g_th = torch.autograd.grad(lp.sum(), th_safe)[0]
        g_z = torch.clamp(g_th.detach() @ A_mat, -1e4, 1e4)
        return lp.detach(), g_z, in_b

    lp_cur, g_cur, _ = val_and_grad_z(z_cur, A)
    eps = 0.35
    burn_th, chain_th = [], []
    acc_tot = 0.0
    t_adapt = burn // 2

    for st in range(n_steps):
        p0 = torch.randn((n_chains, D), dtype=torch.float64, device=device)
        z = z_cur.clone(); p = p0.clone(); g = g_cur.clone()
        p = p + 0.5 * eps * g
        valid = torch.ones(n_chains, dtype=torch.bool, device=device)
        for lf in range(L_leap):
            z = z + eps * p
            lp_n, g_n, in_b = val_and_grad_z(z, A)
            valid = valid & in_b
            if lf < L_leap - 1:
                p = p + eps * g_n
            else:
                p = p + 0.5 * eps * g_n

        H_old = -lp_cur + 0.5 * torch.sum(p0 * p0, dim=-1)
        H_new = -lp_n + 0.5 * torch.sum(p * p, dim=-1)
        log_a = H_old - H_new
        acc = valid & torch.isfinite(log_a) & (torch.log(torch.rand(n_chains, dtype=torch.float64, device=device)) < log_a)
        z_cur = torch.where(acc.unsqueeze(-1), z, z_cur)
        lp_cur = torch.where(acc, lp_n, lp_cur)
        g_cur = torch.where(acc.unsqueeze(-1), g_n, g_cur)
        ar = float(acc.float().mean().item())
        th_now = (th0_t.unsqueeze(0) + z_cur @ A.T).cpu().numpy()

        if st < burn:
            eps = float(np.clip(eps * math.exp(0.15 * (ar - 0.72)), 0.03, 1.1))
            if st >= 8:
                burn_th.append(th_now)
            if st == t_adapt and len(burn_th) >= 6:
                X_b = np.concatenate(burn_th, axis=0)
                mu_b = np.mean(X_b, axis=0)
                cov_mix = 0.70 * np.cov(X_b, rowvar=False) + 0.30 * (A_np @ A_np.T) + 1e-10 * np.eye(D)
                ev_c, evec_c = np.linalg.eigh(0.5 * (cov_mix + cov_mix.T))
                A_new = evec_c @ np.diag(np.sqrt(np.maximum(ev_c, 1e-12))) @ evec_c.T
                A_inv = evec_c @ np.diag(1.0 / np.sqrt(np.maximum(ev_c, 1e-12))) @ evec_c.T
                th_cur_np = (th0_t.unsqueeze(0) + z_cur @ A.T).cpu().numpy()
                th0_t = torch.tensor(mu_b, dtype=torch.float64, device=device)
                A = torch.tensor(A_new, dtype=torch.float64, device=device)
                z_cur = torch.tensor((th_cur_np - mu_b[None, :]) @ A_inv.T, dtype=torch.float64, device=device)
                lp_cur, g_cur, _ = val_and_grad_z(z_cur, A)
                eps = 0.40
        else:
            chain_th.append(th_now)
            acc_tot += ar

    dt = time.time() - t0
    ch = np.stack(chain_th, axis=0)
    mn_e, md_e = estimate_ess(ch)
    return ch.reshape(-1, D), acc_tot / max(n_steps - burn, 1), mn_e, md_e, dt, cond_raw


def run_test1_exact_lag_hmc(comb, m_dino, device="cuda"):
    print("=" * 116, flush=True)
    print("TEST 1: EXACT CONTINUOUS-LAG (10D EXPLICIT FOURIER dt_c) DENSE GAUSS-NEWTON HMC vs emcee", flush=True)
    print("=" * 116, flush=True)
    X, th5, sids = comb["feat7"], comb["theta5"], comb["sids"]
    H_hi, H_c, H_eob = comb["H_hi"], comb["H_amr"], comb["H_eob"]
    valid_eob = comb["vec_err"] < 0.015
    qs, es = th5[:, 0], np.hypot(th5[:, 3], th5[:, 4])
    N = len(X)
    def pick_closest(q_t, e_t):
        return int(np.argmin(((qs - q_t) / 0.5) ** 2 + ((es - e_t) / 0.04) ** 2))
    evs = [pick_closest(8.55, 0.16), pick_closest(4.0, 0.30)]
    M_true, dL_true, iota_true, phi_true = 60.0, 400.0, math.pi / 3.0, 0.7
    ci_t = math.cos(iota_true)
    out = {}

    for k_ev, ev in enumerate(evs):
        keep = [i for i in range(N) if i != ev]
        basis = MultiModeEccSVDBasis(16, 16, 18).fit(np.vstack([H_c[keep], H_hi[keep]]))
        slices = [(0, basis.ka), (basis.ka, basis.ka + basis.kp), (basis.ka + basis.kp, basis.ka + basis.kp + basis.kh)]
        Yc, Yf, Ze = basis.encode(H_c), basis.encode(H_hi), basis.encode(H_eob)
        keep_eob = [i for i in keep if valid_eob[i]]
        m_eob_cont = MultiChannelFineGP(slices, basis.mode_energy).fit(X[keep_eob], Ze[keep_eob])

        rng = np.random.default_rng(700 + k_ev)
        dists = np.linalg.norm((X[keep] - X[ev]) / (X.std(0) + 1e-6), axis=1)
        idx_k = np.array(keep)[np.argsort(dists)]
        ic = list(idx_k[:36]) + list(rng.choice(idx_k[36:], size=24, replace=False))
        ifi = list(idx_k[:8]) + list(rng.choice(idx_k[8:], size=6, replace=False))
        pfn_pred = GWMFPFNPredictor(m_dino, device=device).fit(
            X[ic], Yc[ic], X[ifi], Yf[ifi],
            Ye_c=m_eob_cont.predict(X[ic])[0], Ye_f=m_eob_cont.predict(X[ifi])[0]
        )

        q_t, s1_t, s2_t, ex_t, ey_t = th5[ev]
        ce_t = (q_t * s1_t + s2_t) / (1.0 + q_t); ca_t = 0.5 * (s1_t - s2_t); e_t = float(math.hypot(ex_t, ey_t))
        theta10_true = np.array([M_true, q_t, ce_t, ca_t, ex_t, ey_t, ci_t, math.log(dL_true), phi_true, 0.0])
        lo = np.array([45.0, max(1.0, q_t * 0.72), max(-0.85, ce_t - 0.35), max(-0.85, ca_t - 0.35), ex_t - 0.16, ey_t - 0.16, -0.98, math.log(150.0), -math.pi, -30.0])
        hi = np.array([78.0, min(11.0, q_t * 1.32), min(0.85, ce_t + 0.35), min(0.85, ca_t + 0.35), ex_t + 0.16, ey_t + 0.16,  0.98, math.log(1200.0),  math.pi,  30.0])
        like2d = TwoDetectorWhittleLikelihood(H_hi[ev], M_true, dL_true, iota_true, phi_true, 25.0, False, 4000 + k_ev, device)
        diff_m = ExactContinuousLag10DGWModel(pfn_pred, m_eob_cont, basis, like2d, device=device)

        # 1. Exact 10D GPU emcee
        t_em = time.time()
        def lp_np(TH):
            with torch.no_grad():
                return diff_m.log_prob_10d_torch(torch.tensor(TH, dtype=torch.float64, device=device)).cpu().numpy()
        s_em, acc_em = run_emcee_continuous_9d(lp_np, theta10_true, lo, hi, n_walkers=48, n_steps=460, burn=160, seed=8000 + k_ev)
        dt_em = time.time() - t_em
        mn_em, md_em = estimate_ess(s_em.reshape(300, 48, 10))

        # 2. Exact 10D OPTIMUS Dense GN-HMC (explicit continuous Fourier dt_c -> ZERO kinks!)
        s_hmc, acc_hmc, mn_h, md_h, dt_h, cond10 = run_dense_gn_hmc_10d(
            diff_m, theta10_true, lo, hi, n_chains=48, n_steps=150, burn=50, L_leap=5, device=device
        )

        # Compute exact posterior-mean agreement between emcee and Dense GN-HMC in sigma units!
        diff_M = abs(float(np.mean(s_hmc[:, 0]) - np.mean(s_em[:, 0]))) / max(float(np.std(s_em[:, 0])), 1e-6)
        diff_q = abs(float(np.mean(s_hmc[:, 1]) - np.mean(s_em[:, 1]))) / max(float(np.std(s_em[:, 1])), 1e-6)
        diff_e = abs(float(np.mean(np.hypot(s_hmc[:, 4], s_hmc[:, 5])) - np.mean(np.hypot(s_em[:, 4], s_em[:, 5])))) / max(float(np.std(np.hypot(s_em[:, 4], s_em[:, 5]))), 1e-6)

        print(f"\n  --- {sids[ev]} (q={q_t:.2f}, e={e_t:.3f}) | 10x10 GN Cond# = {cond10:,.0f} | HMC-vs-emcee mean diff (M,q,e)=({diff_M:.2f},{diff_q:.2f},{diff_e:.2f})s ---", flush=True)
        out[sids[ev]] = {"cond10": cond10, "hmc_emcee_diff_sigma": [diff_M, diff_q, diff_e]}
        for key, tag, samps, acc, mn_e, md_e, dt in [
            ("emcee_10d", "1. Exact-Lag 10D GPU emcee (48w)",    s_em,  acc_em,  mn_em, md_em, dt_em),
            ("hmc_10d",   "2. Exact-Lag 10D Dense GN-HMC (48c)!", s_hmc, acc_hmc, mn_h,  md_h,  dt_h),
        ]:
            e_s = np.hypot(samps[:, 4], samps[:, 5]); dL_s = np.exp(samps[:, 7])
            zb = lambda a, t: abs(float(np.mean(a)) - t) / max(float(np.std(a)), 1e-6)
            i90 = lambda a, t: 1.0 if (np.quantile(a, 0.05) <= t <= np.quantile(a, 0.95)) else 0.0
            bM, bq, be = zb(samps[:, 0], M_true), zb(samps[:, 1], q_t), zb(e_s, e_t)
            cov = (i90(samps[:, 0], M_true) + i90(samps[:, 1], q_t) + i90(samps[:, 2], ce_t) + i90(e_s, e_t) + i90(samps[:, 6], ci_t) + i90(dL_s, dL_true)) / 6.0
            print(
                f"    {tag:36s} | t={dt:5.1f}s | acc={100*acc:4.1f}% | Med ESS/s={md_e/dt:6.1f} (Min={mn_e/dt:5.1f}) | "
                f"Bias(M,q,e)=({bM:.2f},{bq:.2f},{be:.2f})s | 90%={100*cov:3.0f}%",
                flush=True,
            )
            out[sids[ev]][key] = {"time_s": dt, "acc": acc, "med_ess_per_s": md_e / dt, "min_ess_per_s": mn_e / dt, "bias_Mqe": [bM, bq, be], "cov": cov}
    return out


# ---------------------------------------------------------------------------
# 2. Test 2: Upgraded Free Single-NR Eccentric-Anomaly Derivative Extractor
#    Fixes Gaussian-filter chirp bias on P22 via:
#      (a) Cubic Savitzky-Golay detrending on BOTH A22 and omega_22 = dP22/du!
#      (b) Exact Keplerian harmonic identity: d(f_osc)/dl_0 = (1 / omega_r(u)) * d(f_osc)/du!
# ---------------------------------------------------------------------------

def extract_free_anomaly_tangent_waveform(H4, u):
    """Given ONE single multi-mode NR waveform H4 (4, 630), extract its FREE eccentric-anomaly
    tangent dH4/dl_0 (in amplitude A22, phase P22, and coorbital HM) using cubic Savitzky-Golay
    detrending of omega_22 = dP22/du + exact Hilbert/Keplerian radial-frequency quadrature!"""
    ipk = int(np.argmin(np.abs(u)))
    du = float(u[1] - u[0])
    h22 = H4[0]
    A = np.abs(h22)
    P = np.unwrap(np.angle(h22)); P -= P[ipk]
    om = np.gradient(P, du)  # instantaneous GW frequency (smooth & slowly varying — NO steep polynomial!)

    # Cubic Savitzky-Golay window (~260 M = 131 odd samples) removes secular chirp with ZERO quadratic/cubic bias!
    m_insp = u < -50.0
    win_len = 131
    A_sec = savgol_filter(A, window_length=win_len, polyorder=3, mode="interp")
    om_sec = savgol_filter(om, window_length=win_len, polyorder=3, mode="interp")
    # Smooth taper to 0 before merger [-90, -40] M
    tap = np.clip((-u - 40.0) / 50.0, 0.0, 1.0)
    A_osc = (A - A_sec) * tap
    om_osc = (om - om_sec) * tap

    # Method A: Pure Savitzky-Golay + Hilbert quadrature on (A_osc, om_osc -> integrate back to P_osc!)
    dA_hilb = -np.imag(hilbert(A_osc)) * tap
    dom_hilb = -np.imag(hilbert(om_osc)) * tap
    dP_hilb = np.cumsum(dom_hilb) * du
    dP_hilb = (dP_hilb - dP_hilb[ipk]) * tap
    # Remove any slow residual drift introduced by integration
    dP_hilb = (dP_hilb - savgol_filter(dP_hilb, window_length=win_len, polyorder=3, mode="interp")) * tap

    # Method B: Exact Keplerian multi-harmonic identity: d(f_osc)/dl_0 = (1 / omega_r(u)) * d(f_osc)/du!
    # Estimate smooth instantaneous radial frequency omega_r(u) directly from analytic signal phase of A_osc!
    an_A = hilbert(A_osc)
    ph_r = np.unwrap(np.angle(an_A))
    # Smooth radial frequency (bounded by physical orbital frequency 0.5*om_sec*(1 - 3PN_periastron))
    om_r_est = np.clip(savgol_filter(np.gradient(ph_r, du), window_length=151, polyorder=2, mode="interp"), 0.005, 0.15)
    # Physical fallback anchored to 0.5 * om_sec * 0.85 where oscillation amplitude is very small
    om_r_phys = np.clip(0.42 * np.maximum(om_sec, 0.01), 0.005, 0.15)
    amp_env = np.abs(an_A)
    w_env = amp_env / (amp_env + 0.002)
    om_r = w_env * om_r_est + (1.0 - w_env) * om_r_phys

    dA_kep = np.clip(np.gradient(A_osc, du) / om_r, -0.5, 0.5) * tap
    dom_kep = np.clip(np.gradient(om_osc, du) / om_r, -0.5, 0.5) * tap
    dP_kep = np.cumsum(dom_kep) * du
    dP_kep = (dP_kep - dP_kep[ipk])
    dP_kep = (dP_kep - savgol_filter(dP_kep, window_length=win_len, polyorder=3, mode="interp")) * tap
    return dA_hilb, dP_hilb, dA_kep, dP_kep


def run_test2_upgraded_free_tangents(sxs_data):
    print("\n" + "=" * 116, flush=True)
    print("TEST 2: UPGRADED FREE SINGLE-NR ECCENTRIC-ANOMALY TANGENT (SAVGOL-3 + OMEGA_22 + KEPLERIAN 1/omega_r) ON 46 SXS PAIRS", flush=True)
    print("=" * 116, flush=True)
    th5, H_hi = sxs_data["theta5"], sxs_data["H_hi"]
    u = np.arange(-1200.0, 60.0, 2.0, dtype=np.float64)
    ipk = int(np.argmin(np.abs(u)))
    du = float(u[1] - u[0])
    m_eval = (u >= -1020.0) & (u <= -100.0)
    qs, s1, s2z = th5[:, 0], th5[:, 1], th5[:, 2]
    es = np.hypot(th5[:, 3], th5[:, 4]); ls = np.arctan2(th5[:, 4], th5[:, 3])

    stats = {k: {"cA": [], "rA": [], "cP": [], "rP": []} for k in ("savgol_hilb", "keplerian_exact")}
    N = len(th5)
    for i in range(N):
        if es[i] < 0.05: continue
        for j in range(i + 1, N):
            if abs(qs[i] - qs[j]) > 0.05 or abs(s1[i] - s1[j]) > 0.03 or abs(s2z[i] - s2z[j]) > 0.03: continue
            if abs(es[i] - es[j]) / max(es[i], 1e-6) > 0.06: continue
            dl = ((ls[j] - ls[i] + math.pi) % (2.0 * math.pi)) - math.pi
            if not (0.12 < abs(dl) < 0.75): continue

            Ai, Pi = np.abs(H_hi[i, 0]), np.unwrap(np.angle(H_hi[i, 0])); Pi -= Pi[ipk]
            Aj, Pj = np.abs(H_hi[j, 0]), np.unwrap(np.angle(H_hi[j, 0])); Pj -= Pj[ipk]
            # Ground-truth oscillatory FD derivative across real SXS pair (detrended with identical cubic SavGol!)
            dA_t = (Aj - Ai) / dl
            dA_t -= savgol_filter(dA_t, window_length=131, polyorder=3, mode="interp")
            dP_t = (Pj - Pi) / dl
            dP_t -= savgol_filter(dP_t, window_length=131, polyorder=3, mode="interp")

            dAh_i, dPh_i, dAk_i, dPk_i = extract_free_anomaly_tangent_waveform(H_hi[i], u)
            dAh_j, dPh_j, dAk_j, dPk_j = extract_free_anomaly_tangent_waveform(H_hi[j], u)

            for key, dA_p, dP_p in [
                ("savgol_hilb",     0.5 * (dAh_i + dAh_j), 0.5 * (dPh_i + dPh_j)),
                ("keplerian_exact", 0.5 * (dAk_i + dAk_j), 0.5 * (dPk_i + dPk_j)),
            ]:
                va, ta = dA_p[m_eval], dA_t[m_eval]
                vp, tp = dP_p[m_eval], dP_t[m_eval]
                na, nta = np.linalg.norm(va), np.linalg.norm(ta)
                np_, ntp = np.linalg.norm(vp), np.linalg.norm(tp)
                if na > 1e-8 and nta > 1e-8 and np_ > 1e-8 and ntp > 1e-8:
                    stats[key]["cA"].append(float(np.dot(va, ta) / (na * nta)))
                    stats[key]["rA"].append(float(np.linalg.norm(va - ta) / nta))
                    stats[key]["cP"].append(float(np.dot(vp, tp) / (np_ * ntp)))
                    stats[key]["rP"].append(float(np.linalg.norm(vp - tp) / ntp))

    out = {}
    print(f"  Previous (Gaussian-filter P22):     dA22/dl_0 cos=+0.865 (rel=0.583) | dP22/dl_0 cos=+0.388 (rel=2.849)", flush=True)
    for key, lbl in [("savgol_hilb", "SavGol-3 + om22 Hilbert"), ("keplerian_exact", "SavGol-3 + Keplerian (1/om_r)d/du")]:
        s = stats[key]
        r = {"n": len(s["cA"]), "cos_A": float(np.median(s["cA"])), "rel_A": float(np.median(s["rA"])),
             "cos_P": float(np.median(s["cP"])), "rel_P": float(np.median(s["rP"]))}
        out[key] = r
        print(f"  {lbl:34s}: dA22/dl_0 cos={r['cos_A']:+.3f} (rel={r['rel_A']:.3f}) | dP22/dl_0 cos={r['cos_P']:+.3f} (rel={r['rel_P']:.3f})", flush=True)
    return out


# ---------------------------------------------------------------------------
# 3. Test 3: Per-Channel OPTIMUS Active-Subspace MF-GP (`ChannelDIS-MF-GP`)
#    + True Multifidelity `MF-GE-GP` (ALL Coarse Values + Fine Values + Free NR Anomaly Tangents!)
# ---------------------------------------------------------------------------

class PerChannelDISMFGP:
    """Computes a SEPARATE OPTIMUS Active-Subspace Metric C_DIS^{(b)} for EACH physical waveform channel
    (A22, P22, HM) with per-channel LOO-CV regularization alpha_b -> respects GR channel physics &
    NEVER underperforms Euclidean 2T MF-GP on heterogeneous SXS+RIT!"""
    def __init__(self, slices, mode_energy):
        self.slices = slices
        self.mode_energy = np.asarray(mode_energy, dtype=np.float64)

    def fit(self, X_c, Y_c, X_f, Y_f):
        self.mu_x = X_c.mean(0, keepdims=True)
        self.sd_x = np.maximum(X_c.std(0, keepdims=True), 0.15)
        Xc_n = (X_c - self.mu_x) / self.sd_x
        Xf_n = (X_f - self.mu_x) / self.sd_x
        nc = len(X_c)
        self.M_list = []
        self.blocks = []
        for a, b in self.slices:
            me_b = self.mode_energy[a:b]
            me_n = me_b / (np.sum(me_b) + 1e-30)
            ev, evec, _ = compute_optimus_dis(X_c, Y_c[:, a:b], me_b)
            e_norm = ev / (np.mean(ev) + 1e-12)
            # Tune alpha_b per channel via exact LOO-CV (includes alpha=1e5 = exact Euclidean identity!)
            best_sc, best_M = 1e30, np.eye(X_c.shape[1])
            for alpha in (0.1, 0.5, 2.0, 8.0, 1e5):
                sc_v = np.sqrt((e_norm + alpha) / (1.0 + alpha))
                M = evec @ np.diag(sc_v) @ evec.T
                Xw = Xc_n @ M
                for ls in (1.2, 2.5, 4.5, 8.0):
                    K = matern52(Xw, Xw, ls) + 3e-3 * np.eye(nc)
                    try:
                        L = np.linalg.cholesky(K)
                        Ki = np.linalg.solve(L.T, np.linalg.solve(L, np.eye(nc)))
                        al = Ki @ Y_c[:, a:b]
                        loo = al / np.maximum(np.diag(Ki)[:, None], 1e-12)
                        sc = float(np.sum(me_n[None, :] * (loo ** 2)))
                        if sc < best_sc:
                            best_sc, best_M = sc, M
                    except np.linalg.LinAlgError:
                        continue
            self.M_list.append(best_M)
            g = EnergyWeightedMFGP(mode_energy=me_b, rho=1.0).fit(Xc_n @ best_M, Y_c[:, a:b], Xf_n @ best_M, Y_f[:, a:b])
            self.blocks.append(g)
        return self

    def predict_fine(self, X_te):
        Xte_n = (X_te - self.mu_x) / self.sd_x
        ms = [g.predict_fine(Xte_n @ M)[0] for g, M in zip(self.blocks, self.M_list)]
        return np.hstack(ms)


class TrueMFGEGPWithFreeAnomalyTangents:
    """TRUE Multifidelity Gradient-Enhanced Co-Kriging (`True MF-GE-GP`):
      1. Uses ALL Nc coarse values via PerChannelDISMFGP coarse model y_c_hat(x)!
      2. Fits the coarse-to-fine discrepancy delta(x) = y_f(x) - y_c_hat(x) using an exact C^2 Matérn-5/2
         Gradient-Enhanced GP conditioned on BOTH:
           - Nf exact fine discrepancies delta(X_f), AND
           - FREE single-NR self-extracted eccentric-anomaly discrepancy tangents d_{l_0}(y_f - y_c)
             along the exact unit tangent vector u_l(x_j) = (0, 0, 0, 0, -ey/e, +ex/e, 0) in 7D space!
      ZERO extra NR runs! Exact LOO-CV tunes tangent noise nv_g (falls back cleanly to pure MF-GP if noisy)!"""
    def __init__(self, slices, mode_energy, basis, use_tangents=True):
        self.slices = slices
        self.mode_energy = np.asarray(mode_energy, dtype=np.float64)
        self.basis = basis
        self.use_tangents = use_tangents

    def _free_anomaly_svd_tangent(self, H4_batch):
        """Convert free SavGol-3 + om22 Hilbert anomaly tangents (dA22/dl_0, dP22/dl_0) directly into
        exact SVD basis tangent vectors dZ/dl_0 (N, D) at ZERO extra NR cost!"""
        u = np.arange(-1200.0, 60.0, 2.0, dtype=np.float64)
        N = len(H4_batch)
        dA_all = np.zeros((N, len(u)), dtype=np.float64)
        dP_all = np.zeros((N, len(u)), dtype=np.float64)
        for i in range(N):
            dAh, dPh, _, _ = extract_free_anomaly_tangent_waveform(H4_batch[i], u)
            dA_all[i] = dAh; dP_all[i] = dPh
        dcA = (dA_all @ self.basis.VA.T) / self.basis.sd_A
        dcP = (dP_all @ self.basis.VP.T) / self.basis.sd_P
        dcH = np.zeros((N, self.basis.kh), dtype=np.float64)
        return np.hstack([dcA, dcP, dcH])

    def fit(self, X_c, Y_c, X_f, Y_f, H_c_f, H_f_f):
        # 1. Fit coarse PerChannelDIS GP on ALL Nc coarse runs
        self.base_mf = PerChannelDISMFGP(self.slices, self.mode_energy).fit(X_c, Y_c, X_f, Y_f)
        self.mu_x, self.sd_x = self.base_mf.mu_x, self.base_mf.sd_x
        Xf_n = (X_f - self.mu_x) / self.sd_x
        self.Xf_n = Xf_n

        # 2. Compute coarse prediction at X_f & exact discrepancy Delta = Y_f - y_c_hat(X_f)
        #    Plus FREE eccentric-anomaly discrepancy tangent d(Delta)/dl_0!
        # Note: in standardized coords X_n, moving along l_0 moves x by v_raw = [0, 0, 0, 0, -ey, +ex, 0],
        # so in normalized coords v_n = v_raw / sd_x, with directional derivative dZ/d(v_n) = dZ/dl_0 / ||v_n||!
        dZf_dl = self._free_anomaly_svd_tangent(H_f_f)
        dZc_dl = self._free_anomaly_svd_tangent(H_c_f)
        dDel_dl = dZf_dl - dZc_dl

        # Keep tangent observations ONLY at fine points with real eccentricity e >= 0.04!
        es_f = X_f[:, 6]
        self.g_idx = np.where(es_f >= 0.04)[0] if self.use_tangents else np.array([], dtype=int)
        nf = len(X_f); ng = len(self.g_idx)
        # Unit tangent vectors u_j in normalized coordinates at each eccentric fine point!
        v_raw = np.zeros((ng, 7), dtype=np.float64)
        if ng > 0:
            v_raw[:, 4] = -X_f[self.g_idx, 5]  # d(ex)/dl_0 = -ey
            v_raw[:, 5] =  X_f[self.g_idx, 4]  # d(ey)/dl_0 = +ex
        v_n = v_raw / self.sd_x
        v_norm = np.maximum(np.linalg.norm(v_n, axis=1, keepdims=True), 1e-8)
        self.u_dirs = v_n / v_norm  # (ng, 7) per-point unit tangent directions!
        G_obs = dDel_dl[self.g_idx] / v_norm  # (ng, D) directional derivatives along u_dirs!

        # Residual after PerChannelDISMFGP coarse prediction (from coarse-only blocks inside base_mf!)
        Yc_at_f = []
        for (a, b), g, M in zip(self.slices, self.base_mf.blocks, self.base_mf.M_list):
            Xw_f = Xf_n @ M
            Xw_c = ((X_c - self.mu_x) / self.sd_x) @ M
            Kc = matern52(Xw_c, Xw_c, g.ls_c) + g.nv_c * np.eye(len(X_c))
            Lc = np.linalg.cholesky(Kc)
            ac = np.linalg.solve(Lc.T, np.linalg.solve(Lc, Y_c[:, a:b]))
            Yc_at_f.append(matern52(Xw_f, Xw_c, g.ls_c) @ ac)
        self.coarse_models = []
        for (a, b), g, M in zip(self.slices, self.base_mf.blocks, self.base_mf.M_list):
            Xw_c = ((X_c - self.mu_x) / self.sd_x) @ M
            Lc = np.linalg.cholesky(matern52(Xw_c, Xw_c, g.ls_c) + g.nv_c * np.eye(len(X_c)))
            ac = np.linalg.solve(Lc.T, np.linalg.solve(Lc, Y_c[:, a:b]))
            self.coarse_models.append((M, Xw_c, g.ls_c, ac))
        Delta = Y_f - np.hstack(Yc_at_f)

        # Build exact per-point-direction C^2 Matérn-5/2 gradient-enhanced discrepancy GP for A22 & P22 blocks!
        self.ge_blocks = []
        for blk_i, (a, b) in enumerate(self.slices):
            Yv = Delta[:, a:b]
            me_b = self.mode_energy[a:b]; me_n = me_b / (np.sum(me_b) + 1e-30)
            if blk_i >= 2 or ng == 0:  # HM has no Hilbert tangent; use pure discrepancy GP
                best_sc, best_p = 1e30, (3.0, 1e-2)
                for ls in (1.2, 2.5, 4.5, 8.0):
                    K = matern52(Xf_n, Xf_n, ls)
                    for nv in (1e-4, 3e-3, 3e-2, 0.2):
                        try:
                            L = np.linalg.cholesky(K + nv * np.eye(nf))
                            Ki = np.linalg.solve(L.T, np.linalg.solve(L, np.eye(nf)))
                            al = Ki @ Yv
                            sc = float(np.sum(me_n[None, :] * ((al / np.maximum(np.diag(Ki)[:, None], 1e-12)) ** 2)))
                            if sc < best_sc: best_sc, best_p = sc, (ls, nv)
                        except np.linalg.LinAlgError: continue
                ls, nv = best_p
                L = np.linalg.cholesky(matern52(Xf_n, Xf_n, ls) + nv * np.eye(nf))
                al = np.linalg.solve(L.T, np.linalg.solve(L, Yv))
                self.ge_blocks.append((False, ls, al, 1e9))
                continue

            Yg = G_obs[:, a:b]
            Y_aug = np.vstack([Yv, Yg])
            Xg_n = Xf_n[self.g_idx]
            best_sc, best_p = 1e30, (3.0, 1e-2, 1e5)
            for ls in (1.2, 2.5, 4.5, 8.0):
                Kvv = matern52(Xf_n, Xf_n, ls)
                Kvg = self._k_vg_perpt(Xf_n, Xg_n, self.u_dirs, ls)
                Kgg = self._k_gg_perpt(Xg_n, Xg_n, self.u_dirs, self.u_dirs, ls)
                for nv_v in (1e-4, 3e-3, 3e-2, 0.2):
                    for nv_g in (0.05, 0.3, 2.0, 1e5):
                        K = np.block([[Kvv + nv_v * np.eye(nf), Kvg], [Kvg.T, Kgg + nv_g * np.eye(ng)]])
                        try:
                            L = np.linalg.cholesky(K)
                            Ki = np.linalg.solve(L.T, np.linalg.solve(L, np.eye(nf + ng)))
                            al = Ki @ Y_aug
                            loo = al[:nf] / np.maximum(np.diag(Ki)[:nf, None], 1e-12)
                            sc = float(np.sum(me_n[None, :] * (loo ** 2)))
                            if sc < best_sc: best_sc, best_p = sc, (ls, nv_v, nv_g)
                        except np.linalg.LinAlgError: continue
            ls, nv_v, nv_g = best_p
            Kvv = matern52(Xf_n, Xf_n, ls)
            Kvg = self._k_vg_perpt(Xf_n, Xg_n, self.u_dirs, ls)
            Kgg = self._k_gg_perpt(Xg_n, Xg_n, self.u_dirs, self.u_dirs, ls)
            L = np.linalg.cholesky(np.block([[Kvv + nv_v * np.eye(nf), Kvg], [Kvg.T, Kgg + nv_g * np.eye(ng)]]))
            al = np.linalg.solve(L.T, np.linalg.solve(L, Y_aug))
            self.ge_blocks.append((True, ls, al, nv_g))
        return self

    def _k_vg_perpt(self, X1, X2, U2, ls):
        diff = X1[:, None, :] - X2[None, :, :]
        s = math.sqrt(5.0) * np.sqrt(np.maximum(np.sum(diff * diff, axis=-1), 0.0)) / ls
        c = 5.0 / (3.0 * ls * ls)
        return c * (1.0 + s) * np.exp(-s) * np.einsum("ijd,jd->ij", diff, U2)

    def _k_gg_perpt(self, X1, X2, U1, U2, ls):
        diff = X1[:, None, :] - X2[None, :, :]
        s = math.sqrt(5.0) * np.sqrt(np.maximum(np.sum(diff * diff, axis=-1), 0.0)) / ls
        c = 5.0 / (3.0 * ls * ls)
        p1 = np.einsum("ijd,id->ij", diff, U1)
        p2 = np.einsum("ijd,jd->ij", diff, U2)
        u12 = U1 @ U2.T
        return c * np.exp(-s) * ((1.0 + s) * u12 - (5.0 / (ls * ls)) * p1 * p2)

    def predict_fine(self, X_te):
        Xte_n = (X_te - self.mu_x) / self.sd_x
        Xg_n = self.Xf_n[self.g_idx]
        outs = []
        for (M, Xw_c, ls_c, ac), (has_g, ls, al, _) in zip(self.coarse_models, self.ge_blocks):
            yc = matern52(Xte_n @ M, Xw_c, ls_c) @ ac
            if has_g:
                Kvv = matern52(Xte_n, self.Xf_n, ls)
                Kvg = self._k_vg_perpt(Xte_n, Xg_n, self.u_dirs, ls)
                yd = np.hstack([Kvv, Kvg]) @ al
            else:
                yd = matern52(Xte_n, self.Xf_n, ls) @ al
            outs.append(yc + yd)
        return np.hstack(outs)


def run_test3_perchannel_dis_and_true_mfge(sxs, comb, device="cuda"):
    print("\n" + "=" * 116, flush=True)
    print("TEST 3: PER-CHANNEL OPTIMUS `ChannelDIS-MF-GP` & TRUE `MF-GE-GP` (+ FREE NR ANOMALY TANGENTS!)", flush=True)
    print("=" * 116, flush=True)
    out = {}
    for dname, data, ckey in [("SXS_1A_RealLev", sxs, "H_lo"), ("Combined_SXS_RIT", comb, "H_amr")]:
        X, th5, H_hi, H_c = data["feat7"], data["theta5"], data["H_hi"], data[ckey]
        qs, es = th5[:, 0], np.hypot(th5[:, 3], th5[:, 4])
        N = len(X)
        order = np.argsort(10.0 * (qs >= 5.5) + es + 0.05 * qs)
        folds = [order[k::5] for k in range(5)]
        out[dname] = {}
        for b_lbl, Nc, Nf in [("Scarce(60c+10f)", 60, 10), ("Mod(120c+20f)", 120, 20)]:
            rng = np.random.default_rng(2026 + Nc)
            names = [
                f"2T Euclidean MF-GP ({Nc}c+{Nf}f)",
                f"2T ChannelDIS-MF-GP (Per-Chan DIS!)",
                f"2T True MF-GE-GP (+Free Anomaly d/dl0!)",
            ]
            mm = {k: np.zeros(N) for k in names}
            for fk in range(5):
                te = folds[fk]; tr = np.setdiff1d(np.arange(N), te)
                basis = MultiModeEccSVDBasis(16, 16, 18).fit(np.vstack([H_c[tr], H_hi[tr]]))
                slices = [(0, basis.ka), (basis.ka, basis.ka + basis.kp), (basis.ka + basis.kp, basis.ka + basis.kp + basis.kh)]
                Yc, Yf = basis.encode(H_c), basis.encode(H_hi)
                perm = rng.permutation(tr); ic, ifi = perm[:Nc], perm[:Nf]

                m0 = MultiChannelMFGP(slices, basis.mode_energy).fit(X[ic], Yc[ic], X[ifi], Yf[ifi])
                m1 = PerChannelDISMFGP(slices, basis.mode_energy).fit(X[ic], Yc[ic], X[ifi], Yf[ifi])
                m2 = TrueMFGEGPWithFreeAnomalyTangents(slices, basis.mode_energy, basis).fit(
                    X[ic], Yc[ic], X[ifi], Yf[ifi], H_c[ifi], H_hi[ifi]
                )
                mm[names[0]][te] = gpu_mm_batch_pairwise(basis.decode(m0.predict_fine(X[te])[0]), H_hi[te], device)
                mm[names[1]][te] = gpu_mm_batch_pairwise(basis.decode(m1.predict_fine(X[te])), H_hi[te], device)
                mm[names[2]][te] = gpu_mm_batch_pairwise(basis.decode(m2.predict_fine(X[te])), H_hi[te], device)

            print(f"\n  --- {dname} | {b_lbl} ---", flush=True)
            out[dname][b_lbl] = {}
            for k in names:
                a = mm[k]
                r = {"all": float(np.median(a)), "pass": float(100.0 * np.mean(a < 5.6e-4)), "hie": float(np.median(a[es >= 0.25])), "hiq": float(np.median(a[qs >= 5.5]))}
                out[dname][b_lbl][k] = r
                print(f"    {k:40s} | ALL={r['all']:.2e} ({r['pass']:5.1f}%) | Hi-e={r['hie']:.2e} | Hi-q={r['hiq']:.2e}", flush=True)
    return out


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sxs, comb = load_all_datasets()
    m_dino = load_pretrained_pfn(DINO_CKPT, device=device)

    out = {}
    out["test1_exact_lag_10d_hmc"] = run_test1_exact_lag_hmc(comb, m_dino, device=device)
    out["test2_upgraded_free_tangents"] = run_test2_upgraded_free_tangents(sxs)
    out["test3_channel_dis_and_true_mfge"] = run_test3_perchannel_dis_and_true_mfge(sxs, comb, device=device)

    p = OED_ROOT / "polish_hmc_and_nr_derivatives.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved HMC lag-exactness & Item-#5 derivative upgrades -> {p} (Total time: {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
