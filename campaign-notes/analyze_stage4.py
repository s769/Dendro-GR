#!/usr/bin/env python3
"""Stage 4 Analysis & Proxy Bayesian Inference Suite.

Evaluates:
  - Experiment 4A: Fixed-R_AMR (1.0, 1.0) A/B test on D = 8.0 M across q in {1.00, 1.25, 1.38, 1.50} (L14->L15)
    directly compared against Stage 2 Free-AMR (R_AMR = 2 m_i).
  - Experiment 4B: Through-Merger IMR D = 6.5 M (inspiral + plunge + merger + ringdown):
      * 4B-q1:   q in {1.00, 1.25, 1.38, 1.50}, fixed R_AMR=(1.0, 1.0), L14->L15
      * 4B-spin: q = 2.00, chi_z in {-0.4, 0.0, +0.4, +0.6}, fixed R_AMR=(0.6667, 1.3333), L15_14->L16_14
      * 4B-q2:   q in {1.50, 2.00, 2.50, 3.00}, fixed R_AMR=(0.6667, 1.3333), L15_14->L16_14
  - Gate H1 IMR: single (2,2) clock collapse across (2,2), (3,3), (4,4), (2,1), (3,2), (2,0) & r->inf.
  - Gate H2 IMR: Clock-GP (coarse-peak-normalized Legendre clock) vs Raw Coarse vs Direct Fine-only GP
    vs Peak-Aligned Fine-only GP (NRSur-style shifted time u - u_peak(theta) + GP on u_peak(theta)).
  - Stage 3 IMR Proxy Bayesian Inference (aLIGO ZDHP, M=100 Msun, SNR=30, r=50):
    Oracle Fine vs Coarse-only vs Direct Fine-only GP vs Peak-Aligned Fine-only GP vs Clock-GP (mean & +UQ).
"""
import argparse
import sys
from pathlib import Path
import numpy as np

REPO = Path("/ccs/home/srvenkat/Dendro-GR")
sys.path.insert(0, str(REPO / "campaign-notes"))

import analyze_stage2 as s2
import run_stage3_inference as s3

S4_RUNS = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/stage4/runs")
S2_RUNS = s2.S2_RUNS


def resolve_run_dir(name):
    p4 = S4_RUNS / name
    if p4.exists():
        return p4
    p2 = S2_RUNS / name
    if p2.exists():
        return p2
    return None


def load_mode_s4(name, l, m, ridx=0, areal=False):
    d = resolve_run_dir(name)
    if d is None:
        return None, None
    f = d / f"dat/dgr_GW_l{l}_m{m}.dat"
    if not f.exists():
        return None, None
    res = s2._parse_gw_lines(f.read_text().splitlines(), ridx, areal=areal)
    u, z = res[0], res[1]
    if u is None:
        return None, None
    ok = np.isfinite(u) & np.isfinite(z.real) & np.isfinite(z.imag) & (np.abs(z) < 1.0)
    return u[ok], z[ok]


def load_bh_sep_s4(name):
    d = resolve_run_dir(name)
    if d is None:
        return None, None
    f = d / "dat/dgr_BHLocations.dat"
    if not f.exists():
        return None, None
    by_t = {}
    for line in f.read_text().splitlines()[1:]:
        p = line.split()
        if len(p) < 8:
            continue
        try:
            t_val = float(p[1])
            sep = float(np.hypot(float(p[2]) - float(p[5]), float(p[3]) - float(p[6])))
            by_t[round(t_val, 8)] = (t_val, sep)
        except ValueError:
            continue
    if not by_t:
        return None, None
    vals = [by_t[k] for k in sorted(by_t)]
    return np.array([v[0] for v in vals]), np.array([v[1] for v in vals])


def find_merger_peak(u, z, u_min=80.0, amp_thresh=3.0e-4):
    """Find physical merger peak |psi4_22| for u >= u_min (r=50 peak ~ 6e-4..1.2e-3)."""
    m = u >= u_min
    if not np.any(m):
        return None, 0.0
    um, am = u[m], np.abs(z[m])
    idx = int(np.argmax(am))
    if am[idx] < amp_thresh or idx >= len(um) - 5:
        return None, float(am[idx])
    if 0 < idx < len(um) - 1:
        y0, y1, y2 = am[idx - 1], am[idx], am[idx + 1]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-30:
            delta = 0.5 * (y0 - y2) / denom
            u_pk = float(um[idx] + np.clip(delta, -0.5, 0.5) * (um[1] - um[0]))
            return u_pk, float(y1)
    return float(um[idx]), float(am[idx])


def estimate_ecc_s4(name, t_lo=40.0, t_hi=120.0):
    t, r = load_bh_sep_s4(name)
    if t is None or len(t) < 20:
        return np.nan
    m = (t >= t_lo) & (t <= min(t_hi, t[-1] - 2.0)) & (r > 3.0)
    if np.sum(m) < 20:
        return np.nan
    ts, rs = t[m], r[m]
    dr = np.gradient(rs, ts)
    coef = np.polyfit(ts, dr, min(3, len(ts) - 1))
    res = dr - np.polyval(coef, ts)
    omega = (np.mean(rs) + 1.0) ** (-1.5)
    return float(np.sqrt(2.0) * np.std(res) / (omega * np.mean(rs)))


def fit_clock_imr(uc, zc, ug, zfg, deg=3, amp_weight=0.15, weighted=True):
    """Amplitude-weighted phase-pinned coordinate-time warp for full IMR waveforms."""
    u0, u1 = ug[0], ug[-1]
    x = 2.0 * (ug - u0) / (u1 - u0) - 1.0
    Ac = np.abs(zc)
    pc = np.unwrap(np.angle(zc))
    Afg = np.abs(zfg)
    pfg = np.unwrap(np.angle(zfg))
    pc0 = np.interp(u0, uc, pc)
    pc = pc - 2.0 * np.pi * np.round((pc0 - pfg[0]) / (2.0 * np.pi))

    if weighted:
        amax = float(np.max(Afg)) + 1e-30
        w = np.clip(np.sqrt(Afg / amax), 0.15, 1.0)
        w = np.where(Afg < 0.02 * amax, np.maximum(Afg / (0.02 * amax) * 0.15, 0.01), w)
    else:
        w = np.ones_like(ug)

    c_prev = None
    for d in range(1, deg + 1):
        B = s2.legendre_basis(x, d)

        def resid(c):
            tau = ug + c @ B
            dtau = np.gradient(tau, ug)
            mono_pen = 50.0 * np.maximum(0.1 - dtau, 0.0)
            ph = np.interp(tau, uc, pc)
            A = np.interp(tau, uc, Ac)
            dp = w * (ph - pfg)
            da = amp_weight * w * (np.log(A + 1e-300) - np.log(Afg + 1e-300))
            return np.concatenate([dp, da, mono_pen])

        c0 = np.zeros(d + 1)
        if c_prev is not None:
            c0[: len(c_prev)] = c_prev
        c_prev = s2.least_squares(resid, c0)

    B = s2.legendre_basis(x, deg)
    tau = ug + c_prev @ B
    zm = s2.apply_clock(uc, zc, ug, tau, m_is_zero=False)
    return c_prev, tau, zm


def extrapolate_1_over_r_s4(name, l, m, r_indices, ug, deg=1):
    zs, r_inv = [], []
    for ri in r_indices:
        u, z = load_mode_s4(name, l, m, ridx=ri, areal=True)
        if u is None or u[-1] < ug[-1]:
            return None
        zs.append(s2.resample_ap(u, z, ug))
        r_inv.append(1.0 / s2.RAD[ri])
    zs, r_inv = np.array(zs), np.array(r_inv)
    A = np.abs(zs)
    ph = np.unwrap(np.angle(zs), axis=1)
    for k in range(1, len(r_inv)):
        ph[k] -= 2.0 * np.pi * np.round(np.mean(ph[k] - ph[0]) / (2.0 * np.pi))
    V = np.vander(r_inv, deg + 1, increasing=True)
    pinv0 = np.linalg.pinv(V)[0]
    return (pinv0 @ A) * np.exp(1j * (pinv0 @ ph))


def eval_family_4a(dt=0.25):
    print("\n" + "=" * 96)
    print("EXPERIMENT 4A — FIXED-R_AMR (1.0, 1.0) vs FREE-AMR (2 m_i) ON D = 8.0 M (L14 -> L15)")
    print("=" * 96)
    items = [
        (1.00, "q1p00_L14_14", "q1p00_L15_15"),
        (1.25, "4A_q1p25_L14_14", "4A_q1p25_L15_15"),
        (1.38, "4A_q1p38_L14_14", "4A_q1p38_L15_15"),
        (1.50, "4A_q1p50_L14_14", "4A_q1p50_L15_15"),
    ]
    data = []
    u1_common = 1e9
    for theta, c_name, f_name in items:
        uc, zc = load_mode_s4(c_name, 2, 2, ridx=0)
        uf, zf = load_mode_s4(f_name, 2, 2, ridx=0)
        if uc is None or uf is None:
            print(f"  [MISSING] q={theta:.2f}: {c_name} / {f_name}")
            continue
        u1_common = min(u1_common, min(uc[-1], uf[-1]) - 1.0)
        data.append((theta, c_name, f_name, uc, zc, uf, zf))

    if len(data) < 3 or u1_common < 110.0:
        print(f"  [INCOMPLETE] Need >=3 pairs with u1 >= 110 M (have {len(data)}, u1={u1_common:.1f})")
        return

    ug = np.arange(60.0, u1_common, dt)
    print(f"Common inspiral window r=50: u in [60.0, {ug[-1]:.1f}] M ({len(data)} points)")
    coeffs, zc_g, zf_g = [], [], []
    print(f"{'q':>5s} {'dx1/m1':>7s} {'e_c':>6s} {'e_f':>6s} {'c0':>9s} {'c1':>9s} {'c2':>9s} {'c3':>9s} {'raw_flat':>10s} {'clk_flat':>10s} {'clk_M100':>10s}")
    for theta, c_name, f_name, uc, zc, uf, zf in data:
        zfg = s2.resample_ap(uf, zf, ug)
        zcg = s2.resample_ap(uc, zc, ug)
        c, tau, zm = s2.fit_clock_leg(uc, zc, ug, zfg, deg=3)
        f0 = s2.get_f0_22(zfg, dt)
        hf, hc, hm = s2.to_strain(zfg, dt, f0), s2.to_strain(zcg, dt, f0), s2.to_strain(zm, dt, f0)
        m1 = 1.0 / (1.0 + theta)
        dx1_m1 = (800.0 / (2 ** 14 * 6.0)) / m1
        ec, ef = estimate_ecc_s4(c_name), estimate_ecc_s4(f_name)
        print(
            f"{theta:5.2f} {dx1_m1:7.4f} {ec:6.4f} {ef:6.4f} "
            f"{c[0]:+9.4f} {c[1]:+9.4f} {c[2]:+9.4f} {c[3]:+9.4f} "
            f"{s2.mismatch(hc, hf, dt):10.3e} {s2.mismatch(hm, hf, dt):10.3e} {s2.mismatch(hm, hf, dt, 100.0):10.3e}"
        )
        coeffs.append(c); zc_g.append(zcg); zf_g.append(zfg)

    coeffs = np.array(coeffs)
    thetas = np.array([d[0] for d in data])
    if len(data) == 4:
        for hold_idx in [1, 2]:
            anc = [i for i in range(4) if i != hold_idx]
            X_tr, X_te = thetas[anc][:, None], thetas[[hold_idx]][:, None]
            x_u = 2.0 * (ug - ug[0]) / (ug[-1] - ug[0]) - 1.0
            B3 = s2.legendre_basis(x_u, 3)
            c_pred, c_std = [], []
            for k in range(4):
                m, s = s2.gp_fit_predict(X_tr, coeffs[anc, k], X_te)
                c_pred.append(m[0]); c_std.append(s[0])
            c_pred, c_std = np.array(c_pred), np.array(c_std)
            z_sc = np.abs(c_pred - coeffs[hold_idx]) / np.maximum(c_std, 1e-9)
            _, _, _, uc, zc, uf, zf = data[hold_idx]
            zfg, zcg = zf_g[hold_idx], zc_g[hold_idx]
            f0 = s2.get_f0_22(zfg, dt)
            hf, hc = s2.to_strain(zfg, dt, f0), s2.to_strain(zcg, dt, f0)
            h_clk_gp = s2.to_strain(s2.apply_clock(uc, zc, ug, ug + c_pred @ B3), dt, f0)

            A_tr = np.array([np.abs(zf_g[i]) for i in anc])
            P_tr = np.array([np.unwrap(np.angle(zf_g[i])) for i in anc])
            for k in range(1, len(anc)):
                P_tr[k] -= 2.0 * np.pi * np.round((P_tr[k, 0] - P_tr[0, 0]) / (2.0 * np.pi))
            A_gp = np.array([s2.gp_fit_predict(X_tr, A_tr[:, j], X_te)[0][0] for j in range(len(ug))])
            P_gp = np.array([s2.gp_fit_predict(X_tr, P_tr[:, j], X_te)[0][0] for j in range(len(ug))])
            h_fgp = s2.to_strain(A_gp * np.exp(1j * P_gp), dt, f0)

            print(
                f"  Held-out q={thetas[hold_idx]:.2f} (anchors {[round(float(x),2) for x in thetas[anc]]}): "
                f"raw={s2.mismatch(hc, hf, dt):.3e}/{s2.mismatch(hc, hf, dt, 100.0):.3e} | "
                f"FineGP={s2.mismatch(h_fgp, hf, dt):.3e}/{s2.mismatch(h_fgp, hf, dt, 100.0):.3e} | "
                f"ClkGP={s2.mismatch(h_clk_gp, hf, dt):.3e}/{s2.mismatch(h_clk_gp, hf, dt, 100.0):.3e} | "
                f"max|z|={np.max(z_sc):.2f}"
            )


def eval_imr_family(family_name, items, lev_small_coarse, hold_indices=(1, 2), dt=0.25):
    print("\n" + "=" * 96)
    print(f"EXPERIMENT 4B IMR — {family_name}")
    print("=" * 96)
    loaded = []
    for theta, q_val, c_name, f_name in items:
        uc, zc = load_mode_s4(c_name, 2, 2, ridx=0)
        uf, zf = load_mode_s4(f_name, 2, 2, ridx=0)
        if uc is None or uf is None:
            print(f"  [MISSING] theta={theta:+.2f}: {c_name} / {f_name}")
            continue
        upk_c, apk_c = find_merger_peak(uc, zc)
        upk_f, apk_f = find_merger_peak(uf, zf)
        tb_c, rb_c = load_bh_sep_s4(c_name)
        tb_f, rb_f = load_bh_sep_s4(f_name)
        tm_c = tb_c[np.where(rb_c <= 0.1)[0][0]] if (rb_c is not None and np.any(rb_c <= 0.1)) else np.nan
        tm_f = tb_f[np.where(rb_f <= 0.1)[0][0]] if (rb_f is not None and np.any(rb_f <= 0.1)) else np.nan
        loaded.append({
            "theta": theta, "q": q_val, "c_name": c_name, "f_name": f_name,
            "uc": uc, "zc": zc, "uf": uf, "zf": zf,
            "upk_c": upk_c, "apk_c": apk_c, "upk_f": upk_f, "apk_f": apk_f,
            "tm_c": tm_c, "tm_f": tm_f,
        })

    if not loaded:
        return

    print("\n--- Gate H1 IMR (Single (2,2) clock across inspiral + plunge + merger + ringdown) ---")
    print(f"{'theta':>6s} {'dx1/m1':>7s} {'t_mrg_f':>7s} {'u_pk_f':>7s} {'d_upk':>7s} {'win_u':>13s} {'(2,2)raw->clk':>19s} {'(2,2)M100':>10s} {'(3,3)raw->clk':>19s} {'(4,4)raw->clk':>19s} {'r->inf raw->clk':>19s}")
    imr_ready = []
    for d in loaded:
        m1 = 1.0 / (1.0 + d["q"])
        dx1_m1 = (800.0 / (2 ** lev_small_coarse * 6.0)) / m1
        if d["upk_c"] is None or d["upk_f"] is None:
            print(f"{d['theta']:+6.2f} {dx1_m1:7.4f} {d['tm_f']:7.1f}  [NO MERGER PEAK YET: uc_end={d['uc'][-1]:.1f}, uf_end={d['uf'][-1]:.1f}]")
            continue
        u_end = min(
            d["uc"][-1] - max(0.0, d["upk_c"] - d["upk_f"]) - 2.0,
            d["uf"][-1] - 1.5,
            d["upk_f"] + 50.0,
        )
        ug = np.arange(60.0, u_end, dt)
        zfg = s2.resample_ap(d["uf"], d["zf"], ug)
        zcg = s2.resample_ap(d["uc"], d["zc"], ug)
        c_imr, tau_imr, zm_imr = fit_clock_imr(d["uc"], d["zc"], ug, zfg, deg=3)
        f0 = s2.get_f0_22(zfg, dt)
        hf, hc, hm = s2.to_strain(zfg, dt, f0), s2.to_strain(zcg, dt, f0), s2.to_strain(zm_imr, dt, f0)
        m22_r, m22_c, m22_a = s2.mismatch(hc, hf, dt), s2.mismatch(hm, hf, dt), s2.mismatch(hm, hf, dt, 100.0)

        def mode_pair(l, m):
            ucm, zcm = load_mode_s4(d["c_name"], l, m, ridx=0)
            ufm, zfm = load_mode_s4(d["f_name"], l, m, ridx=0)
            if ucm is None or ufm is None or ucm[-1] < ug[-1] or ufm[-1] < ug[-1]:
                return None
            zfm_g = s2.resample_ap(ufm, zfm, ug)
            zcm_g = s2.resample_ap(ucm, zcm, ug)
            if np.max(np.abs(zfm_g)) < 1e-7:
                return None
            zm_g = s2.apply_clock(ucm, zcm, ug, tau_imr, m_is_zero=(m == 0))
            f0m = f0 * max(1, abs(m)) / 2.0
            return (
                s2.mismatch(s2.to_strain(zcm_g, dt, f0m), s2.to_strain(zfm_g, dt, f0m), dt),
                s2.mismatch(s2.to_strain(zm_g, dt, f0m), s2.to_strain(zfm_g, dt, f0m), dt),
            )

        r33, r44 = mode_pair(3, 3), mode_pair(4, 4)
        ug_inf = np.arange(60.0, min(ug[-1], d["uc"][-1] - 52.0, d["uf"][-1] - 52.0), dt)
        rinf_str = "n/a"
        if len(ug_inf) > 120:
            zc_inf = extrapolate_1_over_r_s4(d["c_name"], 2, 2, [0, 1, 2, 3, 4, 5], ug_inf, deg=1)
            zf_inf = extrapolate_1_over_r_s4(d["f_name"], 2, 2, [0, 1, 2, 3, 4, 5], ug_inf, deg=1)
            if zc_inf is not None and zf_inf is not None:
                _, _, zm_inf = fit_clock_imr(ug_inf, zc_inf, ug_inf, zf_inf, deg=3)
                f0i = s2.get_f0_22(zf_inf, dt)
                rinf_str = f"{s2.mismatch(s2.to_strain(zc_inf, dt, f0i), s2.to_strain(zf_inf, dt, f0i), dt):.2e}->{s2.mismatch(s2.to_strain(zm_inf, dt, f0i), s2.to_strain(zf_inf, dt, f0i), dt):.2e}"

        s33 = f"{r33[0]:.2e}->{r33[1]:.2e}" if r33 else "symm/n/a"
        s44 = f"{r44[0]:.2e}->{r44[1]:.2e}" if r44 else "n/a"
        print(
            f"{d['theta']:+6.2f} {dx1_m1:7.4f} {d['tm_f']:7.1f} {d['upk_f']:7.1f} {d['upk_c']-d['upk_f']:+7.2f} "
            f"[60,{ug[-1]:5.1f}] {m22_r:.2e}->{m22_c:.2e} {m22_a:10.3e} {s33:>19s} {s44:>19s} {rinf_str:>19s}"
        )
        d["c_imr"] = c_imr
        imr_ready.append(d)

    if len(imr_ready) < 3:
        print(f"  [SKIP H2/S3] Need >=3 merged pairs, have {len(imr_ready)}")
        return

    print("\n--- Gate H2 IMR: Raw Coarse vs Direct FineGP vs Peak-Aligned FineGP vs Clock-GP ---")
    d_rd = min(min(d["uc"][-1] - d["upk_c"], d["uf"][-1] - d["upk_f"]) - 2.0 for d in imr_ready)
    d_rd = max(10.0, min(50.0, d_rd))
    pre_span = min(d["upk_f"] - 60.0 for d in imr_ready)
    print(f"Common post-peak ringdown d_rd = {d_rd:.1f} M, common pre-peak span = {pre_span:.1f} M")

    thetas = np.array([d["theta"] for d in imr_ready])
    upk_f_arr = np.array([d["upk_f"] for d in imr_ready])
    c_norm, c_const = [], []
    for d in imr_ready:
        ug_i = np.arange(60.0, min(d["upk_c"] + d_rd, d["uf"][-1] - 1.0, d["uc"][-1] - 1.0), dt)
        zfg_i = s2.resample_ap(d["uf"], d["zf"], ug_i)
        c3, _, _ = fit_clock_imr(d["uc"], d["zc"], ug_i, zfg_i, deg=3)
        c1, _, _ = fit_clock_imr(d["uc"], d["zc"], ug_i, zfg_i, deg=1)
        c_norm.append(c3); c_const.append(c1)
    c_norm, c_const = np.array(c_norm), np.array(c_const)

    print("Normalized IMR clock coefficients (x=-1 @ u=60, x=+1 @ u_pk_c + d_rd):")
    for i, d in enumerate(imr_ready):
        print(f"  theta={d['theta']:+5.2f} (u_pk_f={d['upk_f']:6.1f}, du_pk={d['upk_c']-d['upk_f']:+6.2f}): c=[{c_norm[i,0]:+.4f}, {c_norm[i,1]:+.4f}, {c_norm[i,2]:+.4f}, {c_norm[i,3]:+.4f}]")

    utilde = np.arange(-pre_span, d_rd, dt)
    A_pa, P_pa = [], []
    for d in imr_ready:
        z_pa = s2.resample_ap(d["uf"] - d["upk_f"], d["zf"], utilde)
        A_pa.append(np.abs(z_pa))
        ph = np.unwrap(np.angle(z_pa))
        ph -= np.interp(0.0, utilde, ph)
        P_pa.append(ph)
    A_pa, P_pa = np.array(A_pa), np.array(P_pa)

    u_dir_end = min(d["uf"][-1] - 1.0 for d in imr_ready)
    ug_dir = np.arange(60.0, u_dir_end, dt)
    A_dir, P_dir = [], []
    for d in imr_ready:
        zd = s2.resample_ap(d["uf"], d["zf"], ug_dir)
        A_dir.append(np.abs(zd))
        P_dir.append(np.unwrap(np.angle(zd)))
    A_dir, P_dir = np.array(A_dir), np.array(P_dir)
    for k in range(1, len(P_dir)):
        P_dir[k] -= 2.0 * np.pi * np.round((P_dir[k, 0] - P_dir[0, 0]) / (2.0 * np.pi))

    for hold_idx in hold_indices:
        if hold_idx >= len(imr_ready):
            continue
        anc = [i for i in range(len(imr_ready)) if i != hold_idx]
        d = imr_ready[hold_idx]
        X_tr, X_te = thetas[anc][:, None], thetas[[hold_idx]][:, None]

        ug_ev = np.arange(60.0, min(d["upk_f"] + d_rd, d["uf"][-1] - 1.0, d["uc"][-1] - 1.0), dt)
        zfg_ev = s2.resample_ap(d["uf"], d["zf"], ug_ev)
        zcg_ev = s2.resample_ap(d["uc"], d["zc"], ug_ev)
        f0 = s2.get_f0_22(zfg_ev, dt)
        hf, hc = s2.to_strain(zfg_ev, dt, f0), s2.to_strain(zcg_ev, dt, f0)

        u_end_c = min(d["upk_c"] + d_rd, d["uc"][-1] - 1.0)
        x_ev = 2.0 * (ug_ev - 60.0) / (u_end_c - 60.0) - 1.0
        B3, B1 = s2.legendre_basis(x_ev, 3), s2.legendre_basis(x_ev, 1)
        c3_pred, c3_std = [], []
        for k in range(4):
            m, s = s2.gp_fit_predict(X_tr, c_norm[anc, k], X_te)
            c3_pred.append(m[0]); c3_std.append(s[0])
        c3_pred, c3_std = np.array(c3_pred), np.array(c3_std)
        c1_pred = np.array([s2.gp_fit_predict(X_tr, c_const[anc, k], X_te)[0][0] for k in range(2)])
        h_clk3 = s2.to_strain(s2.apply_clock(d["uc"], d["zc"], ug_ev, ug_ev + c3_pred @ B3), dt, f0)
        h_clk1 = s2.to_strain(s2.apply_clock(d["uc"], d["zc"], ug_ev, ug_ev + c1_pred @ B1), dt, f0)
        z_sc = np.abs(c3_pred - c_norm[hold_idx]) / np.maximum(c3_std, 1e-9)

        ug_d_ev = ug_ev[ug_ev <= ug_dir[-1]]
        hf_d = s2.to_strain(s2.resample_ap(d["uf"], d["zf"], ug_d_ev), dt, f0)
        A_d_gp = np.array([s2.gp_fit_predict(X_tr, A_dir[anc, j], X_te)[0][0] for j in range(len(ug_dir))])
        P_d_gp = np.array([s2.gp_fit_predict(X_tr, P_dir[anc, j], X_te)[0][0] for j in range(len(ug_dir))])
        h_dir_gp = s2.to_strain(s2.resample_ap(ug_dir, A_d_gp * np.exp(1j * P_d_gp), ug_d_ev), dt, f0)

        upk_pred = s2.gp_fit_predict(X_tr, upk_f_arr[anc], X_te)[0][0]
        A_pa_gp = np.array([s2.gp_fit_predict(X_tr, A_pa[anc, j], X_te)[0][0] for j in range(len(utilde))])
        P_pa_gp = np.array([s2.gp_fit_predict(X_tr, P_pa[anc, j], X_te)[0][0] for j in range(len(utilde))])
        u_pa_grid = utilde + upk_pred
        ug_pa_ev = np.arange(max(ug_ev[0], u_pa_grid[0]), min(ug_ev[-1], u_pa_grid[-1]), dt)
        hf_pa = s2.to_strain(s2.resample_ap(d["uf"], d["zf"], ug_pa_ev), dt, f0)
        h_pa_gp = s2.to_strain(s2.resample_ap(u_pa_grid, A_pa_gp * np.exp(1j * P_pa_gp), ug_pa_ev), dt, f0)

        print(f"  Held-out theta={d['theta']:+.2f} (anchors {[round(float(x),2) for x in thetas[anc]]}, u_pk_true={d['upk_f']:.1f}, u_pk_GP={upk_pred:.1f}):")
        print(f"    Raw Coarse          : flat={s2.mismatch(hc, hf, dt):.3e} | aLIGO M100={s2.mismatch(hc, hf, dt, 100.0):.3e}")
        print(f"    Direct Fine-only GP : flat={s2.mismatch(h_dir_gp, hf_d, dt):.3e} | aLIGO M100={s2.mismatch(h_dir_gp, hf_d, dt, 100.0):.3e}")
        print(f"    Peak-Aligned FineGP : flat={s2.mismatch(h_pa_gp, hf_pa, dt):.3e} | aLIGO M100={s2.mismatch(h_pa_gp, hf_pa, dt, 100.0):.3e}")
        print(f"    Const-Rate Clock-GP : flat={s2.mismatch(h_clk1, hf, dt):.3e} | aLIGO M100={s2.mismatch(h_clk1, hf, dt, 100.0):.3e}")
        print(f"    Cubic Leg Clock-GP  : flat={s2.mismatch(h_clk3, hf, dt):.3e} | aLIGO M100={s2.mismatch(h_clk3, hf, dt, 100.0):.3e} (max|z|={np.max(z_sc):.2f})")

    hold_idx = hold_indices[-1] if hold_indices[-1] < len(imr_ready) else 1
    if len(imr_ready) >= 4:
        print(f"\n--- Stage 3 IMR Proxy Bayesian Inference ({family_name}, inj theta={thetas[hold_idx]:+.2f}, aLIGO M100, SNR=30) ---")
        theta_grid = np.linspace(thetas[0], thetas[-1], 81)
        d_inj = imr_ready[hold_idx]
        z_data = s2.resample_ap(d_inj["uf"] - d_inj["upk_f"], d_inj["zf"], utilde)
        f0_inj = s2.get_f0_22(z_data, dt)
        h_data = s2.to_strain(z_data, dt, f0_inj)

        A_c_pa, P_c_pa = [], []
        for d in imr_ready:
            zc_pa = s2.resample_ap(d["uc"] - d["upk_c"], d["zc"], utilde)
            A_c_pa.append(np.abs(zc_pa))
            ph = np.unwrap(np.angle(zc_pa))
            ph -= np.interp(0.0, utilde, ph)
            P_c_pa.append(ph)
        A_c_pa, P_c_pa = np.array(A_c_pa), np.array(P_c_pa)

        X_all, X_g = thetas[:, None], theta_grid[:, None]
        A_or = np.column_stack([s2.gp_fit_predict(X_all, A_pa[:, j], X_g)[0] for j in range(len(utilde))])
        P_or = np.column_stack([s2.gp_fit_predict(X_all, P_pa[:, j], X_g)[0] for j in range(len(utilde))])
        A_co = np.column_stack([s2.gp_fit_predict(X_all, A_c_pa[:, j], X_g)[0] for j in range(len(utilde))])
        P_co = np.column_stack([s2.gp_fit_predict(X_all, P_c_pa[:, j], X_g)[0] for j in range(len(utilde))])

        lp_oracle = np.array([s3.log_like_marg_t_phi_d(h_data, s2.to_strain(A_or[g] * np.exp(1j * P_or[g]), dt, f0_inj), dt, 30.0, 100.0)[0] for g in range(len(theta_grid))])
        lp_coarse = np.array([s3.log_like_marg_t_phi_d(h_data, s2.to_strain(A_co[g] * np.exp(1j * P_co[g]), dt, f0_inj), dt, 30.0, 100.0)[0] for g in range(len(theta_grid))])

        def show_row(lbl, lp):
            pm = s3.posterior_metrics(theta_grid, lp, lp_oracle, thetas[hold_idx])
            print(f"  {lbl:34s} | {pm['mu']:+8.4f} +/- {pm['std']:6.4f} | bias={pm['std_bias']:+6.2f}s | D_KL={pm['kl']:9.3e} | JS={pm['js']:9.3e}")

        show_row("Oracle fine (4f peak-aligned)", lp_oracle)
        show_row("Coarse-only (0f)", lp_coarse)

        c_pa_all = np.array([
            fit_clock_imr(utilde, A_c_pa[i] * np.exp(1j * P_c_pa[i]), utilde, A_pa[i] * np.exp(1j * P_pa[i]), deg=3)[0]
            for i in range(len(imr_ready))
        ])
        x_ut = 2.0 * (utilde - utilde[0]) / (utilde[-1] - utilde[0]) - 1.0
        B3_ut = s2.legendre_basis(x_ut, 3)

        for tag, anc in [("2f", [0, len(imr_ready) - 1]), ("3f", [i for i in range(len(imr_ready)) if i != hold_idx])]:
            X_tr = thetas[anc][:, None]
            A_f = np.column_stack([s2.gp_fit_predict(X_tr, A_pa[anc, j], X_g)[0] for j in range(len(utilde))])
            P_f = np.column_stack([s2.gp_fit_predict(X_tr, P_pa[anc, j], X_g)[0] for j in range(len(utilde))])
            lp_fgp = np.array([s3.log_like_marg_t_phi_d(h_data, s2.to_strain(A_f[g] * np.exp(1j * P_f[g]), dt, f0_inj), dt, 30.0, 100.0)[0] for g in range(len(theta_grid))])
            show_row(f"Peak-Aligned Fine-only GP ({tag})", lp_fgp)

            c_m = np.zeros((len(theta_grid), 4))
            c_s = np.zeros((len(theta_grid), 4))
            for k in range(4):
                c_m[:, k], c_s[:, k] = s2.gp_fit_predict(X_tr, c_pa_all[anc, k], X_g)
            lp_cm, lp_cuq = np.zeros(len(theta_grid)), np.zeros(len(theta_grid))
            for g in range(len(theta_grid)):
                zc_g = A_co[g] * np.exp(1j * P_co[g])
                hm = s2.to_strain(s2.apply_clock(utilde, zc_g, utilde, utilde + c_m[g] @ B3_ut), dt, f0_inj)
                lp_cm[g] = s3.log_like_marg_t_phi_d(h_data, hm, dt, 30.0, 100.0)[0]
                mms = []
                for k in range(4):
                    dc = np.zeros(4); dc[k] = c_s[g, k]
                    for sgn in (-1.0, 1.0):
                        hp = s2.to_strain(s2.apply_clock(utilde, zc_g, utilde, utilde + (c_m[g] + sgn * dc) @ B3_ut), dt, f0_inj)
                        mms.append(s2.mismatch(hm, hp, dt, 100.0))
                sig_mm = float(np.sqrt(np.mean(np.square(mms)))) if mms else 0.0
                lp_cuq[g] = s3.log_like_marg_t_phi_d(h_data, hm, dt, 30.0, 100.0, sigma_model_mm=sig_mm)[0]
            show_row(f"Clock-GP mean ({tag})", lp_cm)
            show_row(f"Clock-GP + UQ ({tag})", lp_cuq)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["all", "4A", "4B-q1", "4B-spin", "4B-q2"], default="all")
    a = ap.parse_args()

    if a.only in ("all", "4A"):
        eval_family_4a()
    if a.only in ("all", "4B-q1"):
        eval_imr_family(
            "4B-q1: Mass Ratio q in [1.00, 1.50] (D=6.5 M, Fixed R_AMR=(1.0,1.0), L14->L15)",
            [
                (1.00, 1.00, "4B_q1p00_L14_14", "4B_q1p00_L15_15"),
                (1.25, 1.25, "4B_q1p25_L14_14", "4B_q1p25_L15_15"),
                (1.38, 1.38, "4B_q1p38_L14_14", "4B_q1p38_L15_15"),
                (1.50, 1.50, "4B_q1p50_L14_14", "4B_q1p50_L15_15"),
            ],
            lev_small_coarse=14,
            hold_indices=(1, 2),
        )
    if a.only in ("all", "4B-spin"):
        eval_imr_family(
            "4B-spin: Aligned Spin q=2.00 chi_z in [-0.4, +0.6] (D=6.5 M, Fixed R_AMR=(0.6667,1.3333), L15_14->L16_14)",
            [
                (-0.4, 2.00, "4B_q2p00_cm0p4_L15_14", "4B_q2p00_cm0p4_L16_14"),
                (0.0,  2.00, "4B_q2p00_L15_14",       "4B_q2p00_L16_14"),
                (+0.4, 2.00, "4B_q2p00_cp0p4_L15_14", "4B_q2p00_cp0p4_L16_14"),
                (+0.6, 2.00, "4B_q2p00_cp0p6_L15_14", "4B_q2p00_cp0p6_L16_14"),
            ],
            lev_small_coarse=15,
            hold_indices=(1, 2),
        )
    if a.only in ("all", "4B-q2"):
        eval_imr_family(
            "4B-q2: Mass Ratio q in [1.50, 3.00] (D=6.5 M, Fixed R_AMR=(0.6667,1.3333), L15_14->L16_14)",
            [
                (1.50, 1.50, "4B_q1p50_L15_14", "4B_q1p50_L16_14"),
                (2.00, 2.00, "4B_q2p00_L15_14", "4B_q2p00_L16_14"),
                (2.50, 2.50, "4B_q2p50_L15_14", "4B_q2p50_L16_14"),
                (3.00, 3.00, "4B_q3p00_L15_14", "4B_q3p00_L16_14"),
            ],
            lev_small_coarse=15,
            hold_indices=(1, 2),
        )


if __name__ == "__main__":
    main()
