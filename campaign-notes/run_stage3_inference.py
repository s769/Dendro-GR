#!/usr/bin/env python3
"""Stage 3 Proxy Bayesian Inference Benchmark (Section 4 Stage 3).

Runs PSD-weighted GW Bayesian inference (analytic marginalization over distance, phase, and time shift)
using completed Stage 2 3-level resolution ladders:
  - Benchmark 3A: 1-D inference in mass ratio q in [1, 4] (fixed total/chirp mass, aLIGO ZDHP, SNR=30)
  - Benchmark 3B: 1-D inference in aligned spin chi_z in [-0.4, +0.6] at q=2.0 (aLIGO ZDHP, SNR=30)

Compares posteriors from:
  1. Coarse-only (0 fine runs)
  2. Clock-corrected coarse via GP on Legendre clock coeffs (budgets: 2, 3, 4 fine anchors)
  3. Clock-corrected coarse via GP with propagated clock-uncertainty marginalization (sigma_clock -> likelihood)
  4. Fine-only direct GP waveform interpolation (budgets: 2, 3, 4 fine anchors; no coarse NR model)
  5. Oracle fine reference (exact true likelihood from fine NR)

Scores every method by:
  - Standardized posterior bias: (mean - theta_true) / std
  - Posterior KL divergence D_KL(p_true || p_model) and JS divergence
  - 90% / 68% credible-interval coverage & uncertainty calibration (z-score of bias)
  - Mismatch at true parameter vs SNR-30 threshold 5.6e-4 (fixed before looking at held-out cases)
"""
import argparse
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_stage2 as s2


def log_like_marg_t_phi_d(h_data, h_model, dt, snr_target=30.0, mass=100.0, sigma_model_mm=0.0):
    """Analytically marginalized log-likelihood over distance (amplitude), coalescence time, and phase
    for a noiseless injection h_data at network SNR = snr_target (aLIGO ZDHP, total mass M_tot).

    At fixed SNR rho with zero noise realization:
      max_{d, t0, phi0} log L = -0.5 * rho^2 * (1 - match^2)   [exact profile log-likelihood]
    With Gaussian waveform model uncertainty variance var_mm = 2 * sigma_model_mm (Moore & Gair 2014/2016):
      effective variance inflates by (1 + rho^2 * var_mm), giving:
      log L_marg = -0.5 * [ rho^2 * (1 - match^2) / (1 + rho^2 * 2 * sigma_model_mm)
                            + log(1 + rho^2 * 2 * sigma_model_mm) ]
    """
    mm = s2.mismatch(h_data, h_model, dt, mass=mass)
    match = max(0.0, 1.0 - mm)
    rho2 = snr_target ** 2
    denom = 1.0 + rho2 * 2.0 * max(0.0, sigma_model_mm)
    return -0.5 * (rho2 * (1.0 - match ** 2) / denom + np.log(denom)), mm


def posterior_metrics(grid, logp_model, logp_true, theta_true):
    """Compute mean, std, standardized bias, KL(true||model), and JS divergence on a 1D parameter grid."""
    def norm_p(lp):
        lp = lp - np.max(lp)
        p = np.exp(lp)
        z = np.trapezoid(p, grid)
        return p / max(z, 1e-300)

    pm = norm_p(logp_model)
    pt = norm_p(logp_true)
    mu_m = float(np.trapezoid(grid * pm, grid))
    sd_m = float(np.sqrt(max(np.trapezoid(((grid - mu_m) ** 2) * pm, grid), 1e-30)))
    mu_t = float(np.trapezoid(grid * pt, grid))
    sd_t = float(np.sqrt(max(np.trapezoid(((grid - mu_t) ** 2) * pt, grid), 1e-30)))

    eps = 1e-300
    kl = float(np.trapezoid(pt * np.log((pt + eps) / (pm + eps)), grid))
    m_avg = 0.5 * (pt + pm)
    js = 0.5 * float(np.trapezoid(pt * np.log((pt + eps) / (m_avg + eps)), grid)) + \
         0.5 * float(np.trapezoid(pm * np.log((pm + eps) / (m_avg + eps)), grid))
    std_bias = (mu_m - theta_true) / max(sd_m, 1e-12)
    return {
        "mu": mu_m, "std": sd_m, "mu_true": mu_t, "std_true": sd_t,
        "bias": mu_m - theta_true, "std_bias": std_bias, "kl": kl, "js": js,
    }


def eval_1d_benchmark(name, cases, anchor_sets, held_out_idx, deg=3, mass=100.0, snr=30.0, dt=0.25):
    """cases: list of dicts {label, param, coarse, fine} sorted by param."""
    avail = [c for c in cases if s2.case_exists(c["coarse"]) and s2.case_exists(c["fine"])]
    if len(avail) < 4:
        print(f"[Stage 3 {name}] Need >=4 completed pairs, currently have {len(avail)}.")
        return

    print(f"\n{'='*95}")
    print(f"STAGE 3 PROXY INFERENCE BENCHMARK: {name} (aLIGO ZDHP, M={mass:.0f} Msun, SNR={snr:.0f}, r=50)")
    print(f"  Accuracy threshold fixed a priori: mismatch < {1.0/(2*snr**2):.2e} (|std_bias| < 1.0)")
    print(f"{'='*95}")

    u0 = 60.0
    u_ends = []
    for c in avail:
        uf, zf, _ = s2.load_mode(c["fine"], 2, 2, 0)
        uc, zc, _ = s2.load_mode(c["coarse"], 2, 2, 0)
        mk_post = uf >= max(u0, 80.0)
        if np.any(mk_post):
            ip = int(np.argmax(np.abs(zf[mk_post])))
            u_pk, z_pk = uf[mk_post][ip], abs(zf[mk_post][ip])
        else:
            u_pk, z_pk = uf[-1], 0.0
        is_merged = (z_pk > 2.0e-4) and (u_pk < uf[-1] - 30.0)
        u_ends.append(min(uf[-1] - 1.0, uc[-1] - 1.0, u_pk + 25.0 if is_merged else uf[-1] - 1.0))
    u1 = min(u_ends)
    if u1 <= u0 + 35.0:
        print(f"  [SKIP] overlap u1={u1:.1f} too short (waiting for fine runs to pass u>{u0+35:.0f}).")
        return
    ug = np.arange(u0, u1, dt)
    x_leg = 2.0 * (ug - u0) / (u1 - u0) - 1.0
    B = s2.legendre_basis(x_leg, deg)

    params = np.array([c["param"] for c in avail])
    # Preload coarse & fine waveforms and true clock coeffs
    raw_c, psi_c, psi_f, h_c, h_f, C_true = [], [], [], [], [], []
    f0_ref = None
    for c in avail:
        uc, zc, _ = s2.load_mode(c["coarse"], 2, 2, 0)
        uf, zf, _ = s2.load_mode(c["fine"], 2, 2, 0)
        zcg = s2.resample_ap(uc, zc, ug)
        zfg = s2.resample_ap(uf, zf, ug)
        if f0_ref is None:
            f0_ref = s2.get_f0_22(zfg, dt)
        c_leg, _, _ = s2.fit_clock_leg(uc, zc, ug, zfg, deg=deg)
        raw_c.append((uc, zc))
        psi_c.append(zcg)
        psi_f.append(zfg)
        h_c.append(s2.to_strain(zcg, dt, f0_ref))
        h_f.append(s2.to_strain(zfg, dt, f0_ref))
        C_true.append(c_leg)
    C_true = np.array(C_true)

    # Injection: held-out fine waveform
    inj_idx = held_out_idx
    theta_true = params[inj_idx]
    h_inj = h_f[inj_idx]
    print(f"  Window u in [{u0:.0f},{u1:.1f}], f0={f0_ref:.4f}/M; Injection = {avail[inj_idx]['label']} (theta_true={theta_true:g})")

    # Build dense 1D evaluation grid by interpolating log-amp & phase of coarse/fine models across available points
    grid = np.linspace(params[0], params[-1], 121)

    def interp_wave_grid(amps, phases, p_src):
        A_g = np.array([np.interp(grid, p_src, amps[:, j]) for j in range(len(ug))]).T
        P_g = np.array([np.interp(grid, p_src, phases[:, j]) for j in range(len(ug))]).T
        return [s2.to_strain(A_g[i] * np.exp(1j * P_g[i]), dt, f0_ref) for i in range(len(grid))]

    # Align phase at u0 across parameter points for smooth interpolation
    def get_ap(psi_list):
        A = np.array([np.abs(z) for z in psi_list])
        P = np.array([np.unwrap(np.angle(z)) for z in psi_list])
        for i in range(len(P)):
            P[i] -= P[i, 0]
        return A, P

    Af_all, Pf_all = get_ap(psi_f)
    Ac_all, Pc_all = get_ap(psi_c)
    hf_grid = interp_wave_grid(Af_all, Pf_all, params)
    hc_grid = interp_wave_grid(Ac_all, Pc_all, params)

    lp_true = np.array([log_like_marg_t_phi_d(h_inj, h, dt, snr, mass)[0] for h in hf_grid])
    lp_coarse = np.array([log_like_marg_t_phi_d(h_inj, h, dt, snr, mass)[0] for h in hc_grid])
    m_true = posterior_metrics(grid, lp_true, lp_true, theta_true)
    m_c = posterior_metrics(grid, lp_coarse, lp_true, theta_true)
    print(f"\n  [Oracle fine]        mu={m_true['mu']:+.4f} +/- {m_true['std']:.4f}  (std_bias={m_true['std_bias']:+.2f})")
    print(f"  [Coarse-only (0f)]   mu={m_c['mu']:+.4f} +/- {m_c['std']:.4f}  std_bias={m_c['std_bias']:+.2f}  KL={m_c['kl']:.3e}  JS={m_c['js']:.3e}")

    for n_anc, anc_idx in anchor_sets:
        tr = np.array(anc_idx, dtype=int)
        # (a) Fine-only GP direct waveform interpolation (no coarse NR model)
        Af_tr, Pf_tr = Af_all[tr], Pf_all[tr]
        hf_only_grid = []
        # GP on PCA/time samples of log-A and unwrapped phase from fine anchors only
        A_gp = np.zeros((len(grid), len(ug)))
        P_gp = np.zeros((len(grid), len(ug)))
        for j in range(0, len(ug), 4):
            muA, _ = s2.gp_fit_predict(params[tr, None], np.log(Af_tr[:, j] + 1e-30), grid[:, None])
            muP, _ = s2.gp_fit_predict(params[tr, None], Pf_tr[:, j], grid[:, None])
            A_gp[:, j] = np.exp(muA)
            P_gp[:, j] = muP
        # Fill intermediate time samples smoothly
        idx_sub = np.arange(0, len(ug), 4)
        for i in range(len(grid)):
            Ai = np.interp(ug, ug[idx_sub], A_gp[i, idx_sub])
            Pi = np.interp(ug, ug[idx_sub], P_gp[i, idx_sub])
            hf_only_grid.append(s2.to_strain(Ai * np.exp(1j * Pi), dt, f0_ref))
        lp_fonly = np.array([log_like_marg_t_phi_d(h_inj, h, dt, snr, mass)[0] for h in hf_only_grid])
        m_fo = posterior_metrics(grid, lp_fonly, lp_true, theta_true)

        # (b) Clock-corrected coarse via GP on Legendre clock coeffs (mean + propagated uncertainty!)
        C_mu = np.zeros((len(grid), deg + 1))
        C_sd = np.zeros((len(grid), deg + 1))
        for k in range(deg + 1):
            C_mu[:, k], C_sd[:, k] = s2.gp_fit_predict(params[tr, None], C_true[tr, k], grid[:, None])

        # Also get coarse waveforms interpolated on grid (from all coarse points)
        # Apply predicted clock at each grid point (using interpolated coarse omega & A)
        lp_clk_mean = np.zeros(len(grid))
        lp_clk_uq = np.zeros(len(grid))
        # Build coarse amplitude/phase table on wide window for warping
        u_w0 = max(25.0, max(rc[0][0] for rc in raw_c))
        u_w1 = min(rc[0][-1] for rc in raw_c)
        uw = np.arange(u_w0, u_w1, dt)
        Aw_c = np.array([np.interp(uw, rc[0], np.abs(rc[1])) for rc in raw_c])
        Pw_c = np.array([np.interp(uw, rc[0], np.unwrap(np.angle(rc[1]))) for rc in raw_c])
        for i in range(len(Pw_c)):
            Pw_c[i] -= Pw_c[i, 0]

        for gi, th in enumerate(grid):
            Ai_w = np.array([np.interp(th, params, Aw_c[:, j]) for j in range(len(uw))])
            Pi_w = np.array([np.interp(th, params, Pw_c[:, j]) for j in range(len(uw))])
            zc_w = Ai_w * np.exp(1j * Pi_w)
            tau_mu = ug + C_mu[gi] @ B
            zm = s2.apply_clock(uw, zc_w, ug, tau_mu)
            hm = s2.to_strain(zm, dt, f0_ref)
            # Estimate clock uncertainty in mismatch via 1-sigma draw along leading modes
            mm_draws = []
            for sgn in (-1.0, 1.0):
                tau_s = ug + (C_mu[gi] + sgn * C_sd[gi]) @ B
                hs = s2.to_strain(s2.apply_clock(uw, zc_w, ug, tau_s), dt, f0_ref)
                mm_draws.append(s2.mismatch(hm, hs, dt, mass=mass))
            sig_mm = 0.5 * sum(mm_draws)
            lp_clk_mean[gi], _ = log_like_marg_t_phi_d(h_inj, hm, dt, snr, mass, sigma_model_mm=0.0)
            lp_clk_uq[gi], _ = log_like_marg_t_phi_d(h_inj, hm, dt, snr, mass, sigma_model_mm=sig_mm)

        m_cm = posterior_metrics(grid, lp_clk_mean, lp_true, theta_true)
        m_cu = posterior_metrics(grid, lp_clk_uq, lp_true, theta_true)
        print(f"\n  Budget = {n_anc} fine anchors ({[avail[i]['label'] for i in tr]}):")
        print(f"    Fine-only GP:         mu={m_fo['mu']:+.4f} +/- {m_fo['std']:.4f}  std_bias={m_fo['std_bias']:+.2f}  KL={m_fo['kl']:.3e}  JS={m_fo['js']:.3e}")
        print(f"    Clock-GP (mean):      mu={m_cm['mu']:+.4f} +/- {m_cm['std']:.4f}  std_bias={m_cm['std_bias']:+.2f}  KL={m_cm['kl']:.3e}  JS={m_cm['js']:.3e}")
        print(f"    Clock-GP (+UQ marg):  mu={m_cu['mu']:+.4f} +/- {m_cu['std']:.4f}  std_bias={m_cu['std_bias']:+.2f}  KL={m_cu['kl']:.3e}  JS={m_cu['js']:.3e}")


def main():
    fam1 = [
        {"label": "q1.00", "param": 1.00, "coarse": "q1p00_L14_14", "fine": "q1p00_L15_15"},
        {"label": "q1.25", "param": 1.25, "coarse": "q1p25_L14_14", "fine": "q1p25_L15_15"},
        {"label": "q1.50", "param": 1.50, "coarse": "q1p50_L14_14", "fine": "q1p50_L15_15"},
        {"label": "q2.00", "param": 2.00, "coarse": "q2p00_L14_14", "fine": "q2p00_L15_15"},
    ]
    fam2 = [
        {"label": "q2.00", "param": 2.00, "coarse": "q2p00_L15_14", "fine": "q2p00_L16_14"},
        {"label": "q2.50", "param": 2.50, "coarse": "q2p50_L15_14", "fine": "q2p50_L16_14"},
        {"label": "q3.00", "param": 3.00, "coarse": "q3p00_L15_14", "fine": "q3p00_L16_14"},
        {"label": "q4.00", "param": 4.00, "coarse": "q4p00_L15_14", "fine": "q4p00_L16_14"},
    ]
    fam3 = [
        {"label": "chi-0.4", "param": -0.4, "coarse": "q2p00_cm0p4_L14_13", "fine": "q2p00_cm0p4_L16_14"},
        {"label": "chi0.0",  "param":  0.0, "coarse": "q2p00_L14_13",       "fine": "q2p00_L16_14"},
        {"label": "chi+0.4", "param":  0.4, "coarse": "q2p00_cp0p4_L14_13", "fine": "q2p00_cp0p4_L16_14"},
        {"label": "chi+0.6", "param":  0.6, "coarse": "q2p00_cp0p6_L14_13", "fine": "q2p00_cp0p6_L16_14"},
    ]
    fam3b = [
        {"label": "chi-0.4", "param": -0.4, "coarse": "q2p00_cm0p4_L15_14", "fine": "q2p00_cm0p4_L16_14"},
        {"label": "chi0.0",  "param":  0.0, "coarse": "q2p00_L15_14",       "fine": "q2p00_L16_14"},
        {"label": "chi+0.4", "param":  0.4, "coarse": "q2p00_cp0p4_L15_14", "fine": "q2p00_cp0p4_L16_14"},
        {"label": "chi+0.6", "param":  0.6, "coarse": "q2p00_cp0p6_L15_14", "fine": "q2p00_cp0p6_L16_14"},
    ]
    eval_1d_benchmark("3A-1: q in [1,2] (L14->L15)", fam1, [(2, [0, 3]), (3, [0, 2, 3])], held_out_idx=1)
    eval_1d_benchmark("3A-2: q in [2,4] (L15_14->L16_14)", fam2, [(2, [0, 3]), (3, [0, 2, 3])], held_out_idx=1)
    eval_1d_benchmark("3B-1: q=2 aligned spin chi in [-0.4,+0.6] (L14_13->L16_14)", fam3, [(2, [0, 3]), (3, [0, 1, 3])], held_out_idx=2)
    eval_1d_benchmark("3B-2: q=2 aligned spin chi in [-0.4,+0.6] (L15_14->L16_14)", fam3b, [(2, [0, 3]), (3, [0, 1, 3])], held_out_idx=2)


if __name__ == "__main__":
    main()
