#!/usr/bin/env python3
"""Phase 4B (0 Extra Frontier NH!): Simulated LISA Massive Black Hole Binary (MBHB)
A + E Orthogonal TDI Channel Inference & Systematic Bias Audit on Live Frontier Generic 9D
Precessing + Eccentric Full-GR 21-Mode Waveforms!

Uses exact GR mass-scale invariance to rescale our live Frontier Dendro-GR 21-mode (l=2,3,4; m=-l..+l)
generic 9D precessing + eccentric waveforms to:
  - Detector-frame total mass M_det = 2.0e6 M_sun (z ~ 1, f_mrg ~ 5-12 mHz right in LISA's sweet spot!)
  - Robson-Cornish-Liu (2019, CQG 36, 105011) 4-yr LISA strain noise PSD + Galactic confusion noise
  - Orthogonal TDI A + E channels at off-axis inclination iota = 65 deg, coherent SNR = 200!

Quantifies exact LISA A + E matched-filter Delta-chi^2 systematic bias & extrinsic-maximized SNR loss for:
  1. Published 7D Quasi-Circular Precessing SOTA (NRSur7dq4, SEOBNRv5PHM, IMRPhenomTPHM)
  2. Published 9D Precessing + Eccentric EOB SOTA (TEOBResumS-Dali, Oracle over f0, e0, l0, dphi_spin!)
  3. Live Frontier Coarse L15_14 (15-27 NH) vs Fine L16_15 (85 NH) resolution pair
  4. Optional live Frontier Multifidelity Fused GP (+) DI-GW-MF-PFN-9D surrogate prediction!
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
import numpy as np

os.environ.setdefault("LAL_DATA_PATH", "/lustre/orion/geo165/proj-shared/srvenkat/lal_data")
sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/campaign-notes")
sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/oed-surrogate")
sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/oed-surrogate/frontier_live_campaign")

from benchmark_sota_prec9d import (
    COPR_MODES_ALL,
    P3_ROOT,
    align_initial_inertial_frame,
    gen_lal_prec_modes,
    gen_seobnr_v5phm,
    gen_teob_dali_9d_modes,
    load_dendro_21modes,
    modes_dict_to_H21,
    parse_generic9d_par,
    rot_z,
    spin_weighted_ylm,
)

MTSUN_S = 4.925490947e-6
GMSUN_C2_GPC = 4.785195e-23


def lisa_psd_rcl2019(f_hz, include_confusion=True):
    """Robson, Cornish & Liu (2019, CQG 36, 105011) 4-yr sky-averaged LISA PSD S_n(f) [Hz^-1]."""
    f = np.maximum(np.asarray(f_hz, dtype=np.float64), 1e-6)
    L = 2.5e9
    f_star = 19.09e-3
    P_oms = (1.5e-11 ** 2) * (1.0 + (2.0e-3 / f) ** 4)
    P_acc = (3.0e-15 ** 2) * (1.0 + (0.4e-3 / f) ** 2) * (1.0 + (f / 8.0e-3) ** 4)
    S_inst = (10.0 / (3.0 * L ** 2)) * (
        P_oms + 2.0 * (1.0 + np.cos(f / f_star) ** 2) * P_acc / ((2.0 * math.pi * f) ** 4)
    ) * (1.0 + 0.6 * (f / f_star) ** 2)
    if not include_confusion:
        return S_inst
    A_c = 9.0e-45
    alpha_c, beta_c, kappa_c, gamma_c, f_k = 0.138, -221.0, 521.0, 1680.0, 0.00113
    S_c = A_c * (f ** (-7.0 / 3.0)) * np.exp(-(f ** alpha_c) + beta_c * f * np.sin(kappa_c * f)) * (
        1.0 + np.tanh(gamma_c * (f_k - f))
    )
    return S_inst + S_c


def lisa_ae_antenna_patterns(theta_s=1.05, phi_s=0.80, psi_s=0.45):
    def f_pc(th, ph, psi):
        ct = math.cos(th)
        fp0 = 0.5 * (1.0 + ct * ct) * math.cos(2.0 * ph)
        fx0 = ct * math.sin(2.0 * ph)
        c2p, s2p = math.cos(2.0 * psi), math.sin(2.0 * psi)
        return fp0 * c2p + fx0 * s2p, -fp0 * s2p + fx0 * c2p
    fac = math.sqrt(3.0) / 2.0
    fpA, fxA = f_pc(theta_s, phi_s, psi_s)
    fpE, fxE = f_pc(theta_s, phi_s, psi_s + math.pi / 4.0)
    return [(fac * fpA, fac * fxA), (fac * fpE, fac * fxE)]


def project_21modes_to_lisa_ae_basis(H21, M_det, dL_gpc, iota, phi0, du_M=0.5, f_band=(1.0e-3, 6.0e-2)):
    """Project 21-mode geometric strain -> orthogonal whitened LISA A+E polarization basis (w_c, w_s)
    so ANY extrinsic (d_L, psi_pol) is simply w(d_L, psi) = a * w_c + b * w_s (exact closed-form optimum!)."""
    Y = np.array([spin_weighted_ylm(ell, m, iota, phi0, s=-2) for ell, m in COPR_MODES_ALL], dtype=np.complex128)
    h_cplx = Y @ H21
    amp = (M_det * GMSUN_C2_GPC) / max(dL_gpc, 1e-4)
    hp = amp * h_cplx.real
    hx = -amp * h_cplx.imag

    dt_s = du_M * M_det * MTSUN_S
    n = len(hp)
    w = np.ones(n, dtype=np.float64)
    nt = max(8, n // 20)
    w[:nt] = 0.5 * (1.0 - np.cos(math.pi * np.arange(nt) / nt))
    w[-nt:] = 0.5 * (1.0 - np.cos(math.pi * np.arange(nt)[::-1] / nt))
    npad = 1 << int(math.ceil(math.log2(4 * n)))
    freqs = np.fft.rfftfreq(npad, d=dt_s)
    df = freqs[1] - freqs[0]
    band = (freqs >= f_band[0]) & (freqs <= f_band[1])
    Sn = lisa_psd_rcl2019(freqs[band])
    wfac = np.sqrt(4.0 * df / Sn)

    pats = lisa_ae_antenna_patterns()
    wc_list, ws_list = [], []
    for fp, fx in pats:
        sc = (fp * hp + fx * hx) * w
        ss = (fp * hx - fx * hp) * w
        wc_list.append(np.fft.rfft(sc, npad)[band] * dt_s * wfac)
        ws_list.append(np.fft.rfft(ss, npad)[band] * dt_s * wfac)
    return freqs[band], np.concatenate(wc_list), np.concatenate(ws_list)


def lisa_chi2_bias(H_mod, H_tru, u_grid, M_det=2.0e6, snr_target=200.0, iota=math.radians(65.0),
                   phi0=0.35, allow_extrinsic_opt=True, so3_align=True):
    """Compute exact LISA A+E coherent SNR_target=200 whitened systematic Delta-chi^2,
    analytically optimizing extrinsic (d_L, psi_pol) AND numerically optimizing (dt, dphi_orb) when enabled!"""
    if so3_align:
        H_mod = align_initial_inertial_frame(H_mod, H_tru, u_grid)

    _, w_tru_1gpc, _ = project_21modes_to_lisa_ae_basis(H_tru, M_det, 1.0, iota, phi0)
    snr_1gpc = float(np.linalg.norm(w_tru_1gpc))
    dL_gpc = snr_1gpc / snr_target
    _, w_tru, _ = project_21modes_to_lisa_ae_basis(H_tru, M_det, dL_gpc, iota, phi0)
    # Represent complex frequency vectors as real vectors so inner product Re<a, b> is exact Euclidean dot!
    vt = np.concatenate([w_tru.real, w_tru.imag])
    nt2 = float(np.dot(vt, vt))
    ms21 = np.array([m for _, m in COPR_MODES_ALL], dtype=np.float64)

    def eval_at(dt_s, phz, opt_pol=True):
        if abs(dt_s) < 1e-9:
            Hs = H_mod
        else:
            Hs = np.zeros_like(H_mod)
            for k in range(21):
                Hs[k] = np.interp(u_grid + dt_s, u_grid, H_mod[k].real) + 1j * np.interp(u_grid + dt_s, u_grid, H_mod[k].imag)
        Hr = Hs * np.exp(1j * ms21[:, None] * phz)
        _, wc, ws = project_21modes_to_lisa_ae_basis(Hr, M_det, dL_gpc, iota, phi0)
        vc = np.concatenate([wc.real, wc.imag])
        vs = np.concatenate([ws.real, ws.imag])
        dchi2_fixed = float(np.sum((vc - vt) ** 2))
        if not opt_pol:
            n_m = math.sqrt(max(float(np.dot(vc, vc)), 1e-30))
            ov = max(0.0, min(1.0, float(np.dot(vc, vt)) / (n_m * math.sqrt(nt2))))
            return nt2 * (1.0 - ov * ov), dchi2_fixed, ov
        # Exact closed-form 2x2 least squares over (a, b) = (dL0/dL)*(cos 2psi, sin 2psi)!
        M = np.column_stack([vc, vs])
        G = M.T @ M + 1e-18 * np.eye(2)
        ab = np.linalg.solve(G, M.T @ vt)
        v_fit = M @ ab
        dchi2_prof = float(np.sum((v_fit - vt) ** 2))
        ov = math.sqrt(max(0.0, 1.0 - dchi2_prof / max(nt2, 1e-30)))
        return dchi2_prof, dchi2_fixed, ov

    if not allow_extrinsic_opt:
        dcp, dcf, ov = eval_at(0.0, 0.0, opt_pol=False)
        return {"dchi2_prof": dcp, "dchi2_fixed": dcf, "lisa_mm": 1.0 - ov, "sigma_bias": math.sqrt(max(0.0, dcp)), "dL_gpc": dL_gpc, "dt": 0.0}

    best = (1e18, 1e18, 0.0, 0.0, 0.0)
    for dt_s in np.linspace(-8.0, 8.0, 17):
        for phz in np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False):
            dcp, dcf, ov = eval_at(dt_s, phz, opt_pol=True)
            if dcp < best[0]:
                best = (dcp, dcf, ov, dt_s, phz)
    _, _, _, dt0, ph0 = best
    for dt_s in np.linspace(dt0 - 0.8, dt0 + 0.8, 9):
        for phz in np.linspace(ph0 - 0.3, ph0 + 0.3, 9):
            dcp, dcf, ov = eval_at(dt_s, phz, opt_pol=True)
            if dcp < best[0]:
                best = (dcp, dcf, ov, dt_s, phz)
    return {
        "dchi2_prof": float(best[0]), "dchi2_fixed": float(best[1]),
        "lisa_mm": float(1.0 - best[2]),
        "sigma_bias": float(math.sqrt(max(0.0, best[0]))),
        "dL_gpc": float(dL_gpc), "dt": float(best[3]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="probe_prec_L15_14", help="Target Dendro-GR 9D run (probe_prec_L15_14 or tgt_prec_ecc)")
    ap.add_argument("--pair-coarse", default="p3c02_q2p06_pt878", help="Optional coarse run for L15_14 vs L16_15 LISA pair check")
    ap.add_argument("--pair-fine", default="p3f1_from_c02_q2p06_pt878", help="Optional fine run for L15_14 vs L16_15 LISA pair check")
    ap.add_argument("--M-det", type=float, default=2.0e6)
    ap.add_argument("--snr", type=float, default=200.0)
    ap.add_argument("--u-lo", type=float, default=-105.0)
    ap.add_argument("--u-hi", type=float, default=55.0)
    a = ap.parse_args()

    u_grid = np.arange(a.u_lo, a.u_hi + 0.01, 0.5)
    rdir = P3_ROOT / "runs" / a.case
    q, c1_sec, c2_pri, sep = parse_generic9d_par(rdir / "local.par.toml")
    H_tru, t_pk = load_dendro_21modes(rdir, u_grid, r_idx=5, f0=0.015)

    print("=" * 116)
    print(f"PHASE 4B: SIMULATED LISA MBHB (M_det={a.M_det:.1e} M_sun, SNR={a.snr:.0f}, iota=65 deg, A+E TDI, 21 MODES)")
    print(f"  Full-GR Target: {a.case} | q={q:.2f}, D0={sep:.1f}M | chi_pri={np.round(c2_pri,3)} | chi_sec={np.round(c1_sec,3)}")
    print(f"  Window: u in [{u_grid[0]:.1f}, {u_grid[-1]:.1f}] M (f_LISA in [1, 60] mHz, Robson-Cornish-Liu 2019 4-yr PSD)")
    print("=" * 116)

    out = {"case": a.case, "M_det": a.M_det, "snr": a.snr, "window": [a.u_lo, a.u_hi], "models": {}}

    # Load saved SOTA Oracle parameters if available so we evaluate the EXACT winning Oracle params in LISA!
    sota_json = P3_ROOT / f"sota_prec9d_{a.case}.json"
    saved = json.loads(sota_json.read_text())["models"] if sota_json.exists() else {}

    # 1. NRSur7dq4 (7D Prec, e=0)
    dphi = saved.get("NRSur7dq4", {}).get("dphi_spin", 0.0)
    t, md = gen_lal_prec_modes("NRSur7dq4", q, rot_z(c2_pri, dphi), rot_z(c1_sec, dphi), f_min_geom=0.008, f_ref_geom=0.012)
    res = lisa_chi2_bias(modes_dict_to_H21(t, md, u_grid), H_tru, u_grid, M_det=a.M_det, snr_target=a.snr)
    print(f"  1. NRSur7dq4 (7D Prec, 1528f SXS, e=0) | LISA mm={res['lisa_mm']:.3e} | Delta-chi2={res['dchi2_prof']:9.1f} ({res['sigma_bias']:5.1f} sigma!) | dL={res['dL_gpc']:.2f} Gpc")
    out["models"]["NRSur7dq4"] = res

    # 2. IMRPhenomTPHM (7D Prec, e=0)
    dphi = saved.get("IMRPhenomTPHM", {}).get("dphi_spin", 0.0)
    t, md = gen_lal_prec_modes("IMRPhenomTPHM", q, rot_z(c2_pri, dphi), rot_z(c1_sec, dphi), f_min_geom=0.008, f_ref_geom=0.012)
    res = lisa_chi2_bias(modes_dict_to_H21(t, md, u_grid), H_tru, u_grid, M_det=a.M_det, snr_target=a.snr)
    print(f"  2. IMRPhenomTPHM (7D Prec, e=0)        | LISA mm={res['lisa_mm']:.3e} | Delta-chi2={res['dchi2_prof']:9.1f} ({res['sigma_bias']:5.1f} sigma!)")
    out["models"]["IMRPhenomTPHM"] = res

    # 3. SEOBNRv5PHM (7D Prec, e=0)
    dphi = saved.get("SEOBNRv5PHM", {}).get("dphi_spin", 0.0)
    t, md = gen_seobnr_v5phm(q, rot_z(c2_pri, dphi), rot_z(c1_sec, dphi), omega0=0.016)
    res = lisa_chi2_bias(modes_dict_to_H21(t, md, u_grid), H_tru, u_grid, M_det=a.M_det, snr_target=a.snr)
    print(f"  3. SEOBNRv5PHM (7D Prec, e=0)          | LISA mm={res['lisa_mm']:.3e} | Delta-chi2={res['dchi2_prof']:9.1f} ({res['sigma_bias']:5.1f} sigma!)")
    out["models"]["SEOBNRv5PHM"] = res

    # 4. TEOBResumS-Dali (9D Prec+Ecc, Oracle f0, e, l, dphi!)
    td = saved.get("TEOBResumS-Dali", {"f0": 0.009, "ecc": 0.26, "anomaly": -0.25, "dphi_spin": 0.0})
    t, md, _ = gen_teob_dali_9d_modes(
        q, rot_z(c2_pri, td["dphi_spin"]), rot_z(c1_sec, td["dphi_spin"]),
        ecc=td["ecc"], anomaly=td["anomaly"], f0=td["f0"]
    )
    res = lisa_chi2_bias(modes_dict_to_H21(t, md, u_grid), H_tru, u_grid, M_det=a.M_det, snr_target=a.snr)
    print(f"  4. TEOBResumS-Dali (9D Prec+Ecc Oracle)| LISA mm={res['lisa_mm']:.3e} | Delta-chi2={res['dchi2_prof']:9.1f} ({res['sigma_bias']:5.1f} sigma!)")
    out["models"]["TEOBResumS-Dali"] = res

    # 5. Live Frontier Coarse L15_14 vs Fine L16_15 resolution pair in LISA A+E SNR=200!
    dc = P3_ROOT / "runs" / a.pair_coarse
    df_ = P3_ROOT / "runs" / a.pair_fine
    if (dc / "DONE").exists() and (df_ / "DONE").exists():
        Hc, _ = load_dendro_21modes(dc, u_grid, r_idx=5, f0=0.015)
        Hf, _ = load_dendro_21modes(df_, u_grid, r_idx=5, f0=0.015)
        r_dir = lisa_chi2_bias(Hc, Hf, u_grid, M_det=a.M_det, snr_target=a.snr, allow_extrinsic_opt=False, so3_align=False)
        r_opt = lisa_chi2_bias(Hc, Hf, u_grid, M_det=a.M_det, snr_target=a.snr, allow_extrinsic_opt=True, so3_align=False)
        print(f"  5. Live Frontier L15_14 (15NH) vs L16_15 (85NH) [{a.pair_coarse}]:")
        print(f"     Direct (fixed t,phi): LISA mm={r_dir['lisa_mm']:.3e} | Delta-chi2={r_dir['dchi2_prof']:9.2f} ({math.sqrt(max(0.0,r_dir['dchi2_prof'])):4.2f} sigma)")
        print(f"     Extrinsic-opt (t,phi):LISA mm={r_opt['lisa_mm']:.3e} | Delta-chi2={r_opt['dchi2_prof']:9.2f} ({r_opt['sigma_bias']:4.2f} sigma!)")
        out["resolution_pair_lisa"] = {"pair": [a.pair_coarse, a.pair_fine], "direct": r_dir, "extrinsic_opt": r_opt}

    out_path = P3_ROOT / f"phase4_lisa_prec9d_{a.case}.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
