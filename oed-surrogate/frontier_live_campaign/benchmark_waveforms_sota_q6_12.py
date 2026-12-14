#!/usr/bin/env python3
"""Unbiased Analytical & Surrogate SOTA Waveform Benchmark on Live Frontier q=6..12 Targets
(Runs in /ccs/proj/geo165/srvenkat/envs/gw-sota with LAL_DATA_PATH set to downloaded NRSur files).

Compares ALL published SOTA waveform families fairly on the EXACT SAME post-junk common window
u in [-48, +58] M (sub-sample |h22| peak aligned, canonical Z2 odd-m phase aligned, with fair
oracle optimization of initial eccentricity/anomaly for eccentric models and exact (dt, dphi)
alignment for every model) against held-out full-GR Frontier Dendro-GR L17_15 fine targets:
  - Sanity anchor: c01_q6_e12_s0 (q=6, chi2=0, pt=0.94, low-e)
  - Held-out target 1: tgt_q10_e26 (q=10, chi2=+0.20, pt=0.86, e~0.26)
  - Held-out target 2: tgt_q12_e16 (q=12, chi2=0.00, pt=0.92, e~0.16)

Evaluated SOTA families:
  1. SEOBNRv5EHM    (Eccentric aligned-spin EOB, 2025 SOTA; calibrated q<=10)
  2. TEOBResumS-Dali (Eccentric aligned-spin EOB, 2024/2025 SOTA)
  3. SEOBNRv5HM     (Quasi-circular aligned-spin EOB, e=0)
  4. IMRPhenomTHM   (Quasi-circular TD Phenomenological HM, e=0)
  5. IMRPhenomXHM   (Quasi-circular FD Phenomenological HM, e=0)
  6. NRHybSur3dq8   (Quasi-circular NR Surrogate, e=0, valid q<=8 only)

Also caches Tier-0 SEOBNRv5EHM and TEOBResumS-Dali waveforms on all dataset runs so
benchmark_direct_nr_baselines.py can test Hybrid (Analytical-EOB + Fine-NR) at equal fine NH!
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

import lal
import lalsimulation as lalsim
from pyseobnr.generate_waveform import generate_modes_opt
import EOBRun_module

PROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_live_frontier_q6_12")
MODES = [(2, 2), (2, 1), (3, 3), (4, 4)]
MS = np.array([2.0, 1.0, 3.0, 4.0], dtype=np.float64)


# ---------------------------------------------------------------------------
# Common Alignment & Exact Multi-Mode Metrics (identical to wave_oed_driver.py)
# ---------------------------------------------------------------------------

def align_to_common_grid(t_raw, modes_dict, u_grid):
    """Sub-sample |h22| peak align to u=0, canonical Z2 odd-m phase align, interpolate onto u_grid."""
    h22 = np.asarray(modes_dict[(2, 2)], dtype=np.complex128)
    amp22 = np.abs(h22)
    ipk = int(np.argmax(amp22))
    # Quadratic sub-sample peak refinement
    if 0 < ipk < len(amp22) - 1:
        y0, y1, y2 = amp22[ipk - 1], amp22[ipk], amp22[ipk + 1]
        den = y0 - 2.0 * y1 + y2
        delta = 0.5 * (y0 - y2) / den if abs(den) > 1e-30 else 0.0
        delta = float(np.clip(delta, -0.5, 0.5))
        dt_loc = float(t_raw[ipk + 1] - t_raw[ipk])
        t_pk = float(t_raw[ipk]) + delta * dt_loc
    else:
        t_pk = float(t_raw[ipk])

    u_raw = t_raw - t_pk
    if u_raw[0] > u_grid[0] + 1.0 or u_raw[-1] < u_grid[-1] - 1.0:
        return None  # waveform too short for common window

    H = np.zeros((4, len(u_grid)), dtype=np.complex128)
    for k, lm in enumerate(MODES):
        z = np.asarray(modes_dict[lm], dtype=np.complex128)
        H[k] = np.interp(u_grid, u_raw, z.real) + 1j * np.interp(u_grid, u_raw, z.imag)

    # Canonical orbital phase alignment at u=0 (exact same rule as wave_oed_driver.py!)
    i0 = int(np.argmin(np.abs(u_grid)))
    phi_orb = 0.5 * float(np.angle(H[0, i0]))
    for k, (ell, m) in enumerate(MODES):
        H[k] *= np.exp(-1j * m * phi_orb)
    # Break Z2 (phi_orb -> phi_orb + pi) ambiguity using Im(h_{2,1}(0)) >= 0
    if H[1, i0].imag < 0.0:
        for k, (ell, m) in enumerate(MODES):
            if m % 2 == 1:
                H[k] = -H[k]
    return H


def eval_mismatch_aligned(H_model, H_true, u_grid, allow_dt_dphi=True):
    """Compute fair (dt, dphi)-optimized 4-mode inclination-averaged mismatch 4M(pi/3),
    per-mode mismatch, amplitude error dA%, and per-mode relL2%."""
    du = float(u_grid[1] - u_grid[0])

    def eval_shift(dt_s):
        if abs(dt_s) < 1e-9:
            Hs = H_model
        else:
            Hs = np.zeros_like(H_model)
            for k in range(4):
                Hs[k] = (
                    np.interp(u_grid + dt_s, u_grid, H_model[k].real)
                    + 1j * np.interp(u_grid + dt_s, u_grid, H_model[k].imag)
                )
        # Try both orbital phase branches (phi_orb and phi_orb + pi) via 1D fine search on phi_orb
        best_mm = 1e9
        best_H = Hs
        # Quick analytic estimate from (2,2) inner product
        ov22 = np.vdot(Hs[0], H_true[0])
        phi0_est = 0.5 * float(np.angle(ov22))
        cands = [phi0_est, phi0_est + math.pi]
        # Refine phi_orb with a tiny local grid around both Z2 branches
        c = math.cos(math.pi / 6.0); s = math.sin(math.pi / 6.0)
        Y = np.array([
            math.sqrt(5.0 / (4.0 * math.pi)) * (c ** 4),
            math.sqrt(5.0 / math.pi) * (c ** 3) * s,
            math.sqrt(21.0 / (2.0 * math.pi)) * (c ** 5) * s,
            3.0 * math.sqrt(7.0 / (4.0 * math.pi)) * (c ** 6) * (s ** 2),
        ])
        for ph_base in cands:
            for dph in np.linspace(-0.25, 0.25, 11):
                ph = ph_base + dph
                Hr = Hs * np.exp(1j * MS[:, None] * ph)
                mm_phis = []
                for p0 in np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False):
                    w = Y * np.exp(1j * MS * p0)
                    ht = np.sum(w[:, None] * H_true, axis=0)
                    hp = np.sum(w[:, None] * Hr, axis=0)
                    nt = float(np.linalg.norm(ht)); np_ = float(np.linalg.norm(hp))
                    if nt < 1e-30 or np_ < 1e-30:
                        mm_phis.append(1.0)
                    else:
                        ov = float(np.real(np.vdot(hp, ht)) / (np_ * nt))
                        mm_phis.append(max(0.0, 1.0 - min(1.0, ov)))
                mm4 = float(np.mean(mm_phis))
                if mm4 < best_mm:
                    best_mm = mm4
                    best_H = Hr
        return best_mm, best_H

    if allow_dt_dphi:
        best_mm = 1e9; best_H = H_model; best_dt = 0.0
        for dt_s in np.linspace(-3.0, 3.0, 25):
            mm, Hr = eval_shift(dt_s)
            if mm < best_mm:
                best_mm, best_H, best_dt = mm, Hr, dt_s
        # Fine sub-sample polish around best_dt
        for dt_s in np.linspace(best_dt - 0.3, best_dt + 0.3, 13):
            mm, Hr = eval_shift(dt_s)
            if mm < best_mm:
                best_mm, best_H, best_dt = mm, Hr, dt_s
    else:
        best_mm, best_H = eval_shift(0.0)
        best_dt = 0.0

    per_mode = {}
    rel_l2 = {}
    for k, (ell, m) in enumerate(MODES):
        nt = float(np.linalg.norm(H_true[k]))
        np_ = float(np.linalg.norm(best_H[k]))
        ov = float(abs(np.vdot(best_H[k], H_true[k])) / max(np_ * nt, 1e-30))
        per_mode[f"{ell}{m}"] = max(0.0, 1.0 - min(1.0, ov))
        rel_l2[f"{ell}{m}"] = float(np.linalg.norm(best_H[k] - H_true[k]) / max(nt, 1e-30))

    dA_pct = 100.0 * (float(np.linalg.norm(best_H[0])) / max(float(np.linalg.norm(H_true[0])), 1e-30) - 1.0)
    return {
        "mm4": best_mm, "per_mode": per_mode, "rel_l2": rel_l2,
        "dA22_pct": dA_pct, "best_dt": float(best_dt), "H_aligned": best_H,
    }


# ---------------------------------------------------------------------------
# Waveform Generators (Exact Dimensionless Geometric r*h_{lm}/M!)
# ---------------------------------------------------------------------------

def gen_seobnr_v5(q, chi2, ecc=0.0, rel_anom=0.0, omega0=0.018, eccentric=True):
    """SEOBNRv5EHM (eccentric=True) or SEOBNRv5HM (eccentric=False) dimensionless modes r*h_{lm}/M."""
    app = "SEOBNRv5EHM" if eccentric else "SEOBNRv5HM"
    kw = dict(approximant=app, settings={"lmax": 4})
    if eccentric:
        kw["eccentricity"] = float(ecc)
        kw["rel_anomaly"] = float(rel_anom)
    t, hlm = generate_modes_opt(float(q), float(chi2), 0.0, float(omega0), **kw)
    # Note: pyseobnr convention is q = m1/m2 >= 1 so primary spin is chi1_pyseobnr = chi2_dendro!
    out = {}
    for lm in MODES:
        k_s = f"{lm[0]},{lm[1]}"
        out[lm] = np.asarray(hlm[k_s] if k_s in hlm else hlm[lm], dtype=np.complex128)
    return np.asarray(t, dtype=np.float64), out


def gen_teobresums_dali(q, chi2, ecc=0.0, f0=0.008, ecc_freq=0):
    """TEOBResumS-Dali dimensionless modes r*h_{lm}/M (note TEOBResumS outputs h_{lm}/nu -> multiply by nu!)."""
    nu = float(q) / ((1.0 + float(q)) ** 2)
    pars = {
        "M": 1.0, "q": float(q),
        "chi1": float(chi2), "chi2": 0.0,  # primary spin = chi2_dendro!
        "ecc": float(ecc), "ecc_freq": int(ecc_freq),
        "domain": 0, "arg_out": "yes",
        "use_mode_lm": [0, 1, 4, 8],  # (2,1)=0, (2,2)=1, (3,3)=4, (4,4)=8
        "initial_frequency": float(f0),
        "use_geometric_units": "yes",
        "interp_uniform_grid": "yes", "dt": 0.5,
    }
    t, hp, hc, hlm, dyn = EOBRun_module.EOBRunPy(pars)
    # TEOBResumS stores hlm[k] = (A/nu, phi) with h_{lm} = nu * A * exp(-i * phi)
    kmap = {(2, 1): "0", (2, 2): "1", (3, 3): "4", (4, 4): "8"}
    out = {}
    for lm, ks in kmap.items():
        amp, ph = np.asarray(hlm[ks][0], dtype=np.float64), np.asarray(hlm[ks][1], dtype=np.float64)
        out[lm] = nu * amp * np.exp(-1j * ph)
    return np.asarray(t, dtype=np.float64), out


def gen_lal_td_modes(app_name, q, chi2, f_min_geom=0.006):
    """Generate dimensionless geometric r*h_{lm}/M from LALSuite TD mode models
    (IMRPhenomTHM, NRHybSur3dq8, NRSur7dq4, SEOBNRv4HM) using M_tot = 100 M_sun."""
    M_tot = 100.0
    t_scale = M_tot * lal.MTSUN_SI
    d_scale = 1e6 * lal.PC_SI
    amp_scale = d_scale / (M_tot * lal.MRSUN_SI)  # converts physical h -> dimensionless r*h/M!
    m1 = (q / (1.0 + q)) * M_tot * lal.MSUN_SI
    m2 = (1.0 / (1.0 + q)) * M_tot * lal.MSUN_SI
    dt_s = 0.5 * t_scale
    f_min_hz = f_min_geom / t_scale
    app = lalsim.GetApproximantFromString(app_name)
    hlm = lalsim.SimInspiralChooseTDModes(
        0.0, dt_s, m1, m2, 0.0, 0.0, float(chi2), 0.0, 0.0, 0.0,
        f_min_hz, f_min_hz, d_scale, lal.CreateDict(), 4, app
    )
    out = {}
    t_arr = None
    cur = hlm
    while cur is not None:
        lm = (int(cur.l), int(cur.m))
        if lm in MODES:
            # LAL SimInspiralChooseTDModes uses h_+ - i h_x = -sum Y_{lm} h_{lm} (overall -1 vs SXS/Dendro!)
            arr = -np.asarray(cur.mode.data.data, dtype=np.complex128) * amp_scale
            out[lm] = arr
            if t_arr is None:
                t_arr = np.arange(len(arr), dtype=np.float64) * 0.5
        cur = cur.next
    return t_arr, out


def gen_imrphenom_xhm(q, chi2, f_min_geom=0.010):
    """Generate dimensionless geometric r*h_{lm}/M from IMRPhenomXHM via wrap-free tapered FDModes + IFFT."""
    M_tot = 100.0
    t_scale = M_tot * lal.MTSUN_SI
    d_scale = 1e6 * lal.PC_SI
    amp_scale = d_scale / (M_tot * lal.MRSUN_SI)
    m1 = (q / (1.0 + q)) * M_tot * lal.MSUN_SI
    m2 = (1.0 / (1.0 + q)) * M_tot * lal.MSUN_SI
    dt_s = 0.5 * t_scale
    n_t = 32768  # 16,384 M buffer >> ~1,500 M inspiral from f_min_geom=0.010 -> ZERO wrap-around!
    df_hz = 1.0 / (n_t * dt_s)
    f_min_hz = f_min_geom / t_scale
    f_max_hz = 0.5 / dt_s

    out = {}
    hlm_fd = lalsim.SimInspiralChooseFDModes(
        m1, m2, 0.0, 0.0, float(chi2), 0.0, 0.0, 0.0,
        df_hz, f_min_hz, f_max_hz, f_min_hz, 0.0, d_scale, 0.0, lal.CreateDict(), lalsim.IMRPhenomXHM
    )
    cur = hlm_fd
    while cur is not None:
        lm = (int(cur.l), int(cur.m))
        if lm in MODES:
            # SimInspiralChooseFDModes returns two-sided fftshifted spectrum on [-f_Nyq, +f_Nyq] (len = n_t + 1, DC at n_t//2)!
            fd = np.asarray(cur.mode.data.data, dtype=np.complex128)[:-1]
            freqs = (np.arange(len(fd)) - len(fd) // 2) * df_hz
            f_edge = 0.5 * lm[1] * f_min_hz
            tap = np.clip((np.abs(freqs) - f_edge) / (0.25 * f_edge), 0.0, 1.0)
            fd = fd * (0.5 * (1.0 - np.cos(math.pi * tap)))
            ht = -np.fft.ifft(np.fft.ifftshift(fd)) * (len(fd) * df_hz) * amp_scale
            ht = np.roll(ht, len(ht) // 2)
            out[lm] = ht
        cur = cur.next
    t_arr = np.arange(n_t, dtype=np.float64) * 0.5
    return t_arr, out


def check_conjugate_convention(gen_fn, H_ref, u_grid, label):
    """Auto-check whether a generator uses h_{lm} or conj(h_{lm}) (LAL vs SXS/Dendro sign convention!)
    on the c01 sanity anchor so NO model is ever penalized by a trivial complex-conjugation convention!"""
    t, md = gen_fn()
    H0 = align_to_common_grid(t, md, u_grid)
    Hc = align_to_common_grid(t, {k: np.conj(v) for k, v in md.items()}, u_grid)
    r0 = eval_mismatch_aligned(H0, H_ref, u_grid)
    rc = eval_mismatch_aligned(Hc, H_ref, u_grid)
    use_conj = rc["mm4"] < r0["mm4"]
    best = rc if use_conj else r0
    print(f"  [CONVENTION-CHECK {label:16s}] normal mm4={r0['mm4']:.3e} vs conj mm4={rc['mm4']:.3e} -> use_conj={use_conj} (22={best['per_mode']['22']:.3e})")
    return use_conj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(PROOT / "frontier_live_q6_12_dataset.npz"))
    ap.add_argument("--build-eob-cache", action="store_true", help="Also build Tier-0 SEOBNRv5EHM & TEOBResumS-Dali cache for all runs")
    a = ap.parse_args()

    t0 = time.time()
    ds = np.load(a.dataset, allow_pickle=True)
    u_grid = ds["u_grid"]
    names = list(ds["names"])
    th3 = ds["th3"]
    H_str = ds["H_str"]

    print("=" * 116)
    print("UNBIASED ANALYTICAL & SURROGATE SOTA WAVEFORM BENCHMARK ON LIVE FRONTIER q=6..12 TARGETS")
    print(f"  Window: u in [{u_grid[0]:.1f}, {u_grid[-1]:.1f}] M (Nt={len(u_grid)}) | Exact held-out Dendro-GR L17_15 fine truth")
    print("=" * 116)

    # 1. Verify exact sign/conjugation convention of EVERY external model on low-e sanity anchor c01_q6_e12_s0!
    i_c01 = names.index("c01_q6_e12_s0")
    H_c01 = H_str[i_c01]
    q0, c0, pt0 = th3[i_c01]
    conv = {}
    conv["SEOBNRv5EHM"] = check_conjugate_convention(lambda: gen_seobnr_v5(q0, c0, 0.08, 0.0, 0.018, True), H_c01, u_grid, "SEOBNRv5EHM")
    conv["TEOBResumS-Dali"] = check_conjugate_convention(lambda: gen_teobresums_dali(q0, c0, 0.08, 0.008, 0), H_c01, u_grid, "TEOBResumS-Dali")
    conv["SEOBNRv5HM"] = check_conjugate_convention(lambda: gen_seobnr_v5(q0, c0, 0.0, 0.0, 0.018, False), H_c01, u_grid, "SEOBNRv5HM")
    conv["IMRPhenomTHM"] = check_conjugate_convention(lambda: gen_lal_td_modes("IMRPhenomTHM", q0, c0, 0.006), H_c01, u_grid, "IMRPhenomTHM")
    conv["IMRPhenomXHM"] = check_conjugate_convention(lambda: gen_imrphenom_xhm(q0, c0, 0.010), H_c01, u_grid, "IMRPhenomXHM")
    conv["NRHybSur3dq8"] = check_conjugate_convention(lambda: gen_lal_td_modes("NRHybSur3dq8", q0, c0, 0.006), H_c01, u_grid, "NRHybSur3dq8")

    def maybe_conj(md, key):
        return {k: np.conj(v) for k, v in md.items()} if conv[key] else md

    eval_cases = ["c01_q6_e12_s0", "tgt_q10_e26", "tgt_q12_e16"]
    results = {"u_window": [float(u_grid[0]), float(u_grid[-1])], "conventions": conv, "cases": {}}

    for cname in eval_cases:
        idx = names.index(cname)
        q, c2, pt = [float(x) for x in th3[idx]]
        H_true = H_str[idx]
        e_est = max(0.02, 1.0 - pt * pt)
        print(f"\n--- Target: {cname} (q={q:.2f}, chi2={c2:+.2f}, pt={pt:.3f}, e_est~{e_est:.2f}) ---")
        cres = {"q": q, "chi2": c2, "pt_scale": pt, "models": {}}

        # A. Quasi-circular SOTA (e=0): SEOBNRv5HM, IMRPhenomTHM, IMRPhenomXHM, NRHybSur3dq8
        qc_specs = [
            ("SEOBNRv5HM (e=0)", "SEOBNRv5HM", lambda: gen_seobnr_v5(q, c2, 0.0, 0.0, 0.016, False)),
            ("IMRPhenomTHM (e=0)", "IMRPhenomTHM", lambda: gen_lal_td_modes("IMRPhenomTHM", q, c2, 0.005)),
            ("IMRPhenomXHM (e=0)", "IMRPhenomXHM", lambda: gen_imrphenom_xhm(q, c2, 0.010)),
            ("NRHybSur3dq8 (e=0, q<=8)", "NRHybSur3dq8", lambda: gen_lal_td_modes("NRHybSur3dq8", q, c2, 0.006)),
        ]
        for label, key, fn in qc_specs:
            try:
                t_m, md = fn()
                H_m = align_to_common_grid(t_m, maybe_conj(md, key), u_grid)
                if H_m is None:
                    raise RuntimeError("Waveform too short for common window")
                r = eval_mismatch_aligned(H_m, H_true, u_grid, allow_dt_dphi=True)
                cres["models"][label] = {k: v for k, v in r.items() if k != "H_aligned"}
                cres["models"][label]["status"] = "ok"
                print(
                    f"  {label:28s} | 4M={r['mm4']:.3e} | dA={r['dA22_pct']:+5.1f}% | "
                    f"(22)={r['per_mode']['22']:.3e} (21)={r['per_mode']['21']:.3e} "
                    f"(33)={r['per_mode']['33']:.3e} (44)={r['per_mode']['44']:.3e}"
                )
            except Exception as exc:
                cres["models"][label] = {"status": "failed_domain_wall", "error": str(exc)[:180]}
                print(f"  {label:28s} | DOMAIN WALL / FAIL: {str(exc)[:90]}")

        # B. Eccentric SOTA #1: SEOBNRv5EHM (fair oracle grid over (ecc, rel_anomaly, omega0)!)
        best_v5e = None; n_tot = 0; n_fail = 0
        e_grid = np.linspace(max(0.02, e_est - 0.14), min(0.45, e_est + 0.16), 7)
        l_grid = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
        for om0 in (0.016, 0.022):
            for ecc_v in e_grid:
                for lam_v in l_grid:
                    n_tot += 1
                    try:
                        t_m, md = gen_seobnr_v5(q, c2, ecc_v, lam_v, om0, True)
                        H_m = align_to_common_grid(t_m, maybe_conj(md, "SEOBNRv5EHM"), u_grid)
                        if H_m is None:
                            n_fail += 1; continue
                        r = eval_mismatch_aligned(H_m, H_true, u_grid, allow_dt_dphi=True)
                        if best_v5e is None or r["mm4"] < best_v5e["mm4"]:
                            best_v5e = {k: v for k, v in r.items() if k != "H_aligned"}
                            best_v5e["oracle_params"] = {"ecc": float(ecc_v), "rel_anom": float(lam_v), "omega0": float(om0)}
                    except Exception:
                        n_fail += 1
        if best_v5e is not None:
            best_v5e["status"] = "ok"
            best_v5e["aborts"] = f"{n_fail}/{n_tot}"
            cres["models"]["SEOBNRv5EHM (Oracle)"] = best_v5e
            print(
                f"  {'SEOBNRv5EHM (Oracle)':28s} | 4M={best_v5e['mm4']:.3e} | dA={best_v5e['dA22_pct']:+5.1f}% | "
                f"(22)={best_v5e['per_mode']['22']:.3e} (21)={best_v5e['per_mode']['21']:.3e} "
                f"(33)={best_v5e['per_mode']['33']:.3e} (44)={best_v5e['per_mode']['44']:.3e} | aborts={n_fail}/{n_tot}"
            )

        # C. Eccentric SOTA #2: TEOBResumS-Dali (fair oracle grid over (ecc, f0, ecc_freq)!)
        best_dali = None; n_tot_d = 0; n_fail_d = 0
        e_grid_d = np.linspace(max(0.02, e_est - 0.14), min(0.45, e_est + 0.18), 9)
        f_grid_d = np.linspace(0.0055, 0.0125, 8)
        for ef in (0, 1):  # apastron vs periastron initialization!
            for ecc_v in e_grid_d:
                for f0_v in f_grid_d:
                    n_tot_d += 1
                    try:
                        t_m, md = gen_teobresums_dali(q, c2, ecc_v, f0_v, ecc_freq=ef)
                        H_m = align_to_common_grid(t_m, maybe_conj(md, "TEOBResumS-Dali"), u_grid)
                        if H_m is None:
                            n_fail_d += 1; continue
                        r = eval_mismatch_aligned(H_m, H_true, u_grid, allow_dt_dphi=True)
                        if best_dali is None or r["mm4"] < best_dali["mm4"]:
                            best_dali = {k: v for k, v in r.items() if k != "H_aligned"}
                            best_dali["oracle_params"] = {"ecc": float(ecc_v), "f0": float(f0_v), "ecc_freq": int(ef)}
                    except Exception:
                        n_fail_d += 1
        if best_dali is not None:
            best_dali["status"] = "ok"
            best_dali["aborts"] = f"{n_fail_d}/{n_tot_d}"
            cres["models"]["TEOBResumS-Dali (Oracle)"] = best_dali
            print(
                f"  {'TEOBResumS-Dali (Oracle)':28s} | 4M={best_dali['mm4']:.3e} | dA={best_dali['dA22_pct']:+5.1f}% | "
                f"(22)={best_dali['per_mode']['22']:.3e} (21)={best_dali['per_mode']['21']:.3e} "
                f"(33)={best_dali['per_mode']['33']:.3e} (44)={best_dali['per_mode']['44']:.3e} | aborts={n_fail_d}/{n_tot_d}"
            )
        results["cases"][cname] = cres

    out_json = PROOT / "frontier_sota_waveforms_q6_12.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nSaved Analytical SOTA Waveform Benchmark -> {out_json} ({time.time()-t0:.1f}s)")

    # Optional: build deterministic Tier-0 analytical EOB cache for ALL dataset points (zero target leakage!)
    # Maps physical Dendro initial data (q, chi2, pt_scale) -> smooth deterministic EOB parameters:
    #   e0 = clip(1 - pt_scale^2, 0.01, 0.35), rel_anom = pi (apocenter!), fixed omega0=0.018 / f0=0.008!
    # Also includes quasi-circular SEOBNRv5HM & IMRPhenomTHM (which NEVER abort!) so Hybrid EOB+Fine-NR
    # gets the cleanest possible smooth Tier-0 baseline!
    if a.build_eob_cache:
        print("\nBuilding deterministic zero-leakage Tier-0 Analytical cache on all dataset runs...")
        H_v5ehm = np.zeros_like(H_str)
        H_dali = np.zeros_like(H_str)
        H_v5hm = np.zeros_like(H_str)
        ok_v5ehm = np.zeros(len(names), dtype=bool)
        ok_dali = np.zeros(len(names), dtype=bool)
        for i, nm in enumerate(names):
            q, c2, pt = [float(x) for x in th3[i]]
            e0 = float(np.clip(1.0 - pt * pt, 0.01, 0.35))
            # 1. SEOBNRv5HM (smooth QC anchor)
            t_m, md = gen_seobnr_v5(q, c2, 0.0, 0.0, 0.016, False)
            H_v5hm[i] = align_to_common_grid(t_m, maybe_conj(md, "SEOBNRv5HM"), u_grid)
            # 2. SEOBNRv5EHM (deterministic apocenter e0, fallback to smaller e0 if integrator aborts)
            for e_try in (e0, 0.8 * e0, 0.5 * e0, 0.01):
                try:
                    t_m, md = gen_seobnr_v5(q, c2, e_try, math.pi, 0.018, True)
                    Hm = align_to_common_grid(t_m, maybe_conj(md, "SEOBNRv5EHM"), u_grid)
                    if Hm is not None:
                        H_v5ehm[i] = Hm
                        ok_v5ehm[i] = (e_try == e0)
                        break
                except Exception:
                    continue
            # 3. TEOBResumS-Dali (deterministic apastron e0)
            for e_try in (e0, 0.8 * e0, 0.5 * e0, 0.01):
                try:
                    t_m, md = gen_teobresums_dali(q, c2, e_try, 0.008, ecc_freq=0)
                    Hm = align_to_common_grid(t_m, maybe_conj(md, "TEOBResumS-Dali"), u_grid)
                    if Hm is not None:
                        H_dali[i] = Hm
                        ok_dali[i] = (e_try == e0)
                        break
                except Exception:
                    continue
            print(f"  [{i+1:2d}/{len(names)}] {nm:24s} | ok_v5ehm={ok_v5ehm[i]} ok_dali={ok_dali[i]}")
        cache_p = PROOT / "frontier_eob_tier0_cache.npz"
        np.savez(
            cache_p, names=np.array(names), u_grid=u_grid, th3=th3,
            H_v5ehm=H_v5ehm, H_dali=H_dali, H_v5hm=H_v5hm,
            ok_v5ehm=ok_v5ehm, ok_dali=ok_dali,
        )
        print(f"Saved Tier-0 EOB cache -> {cache_p}")


if __name__ == "__main__":
    main()
