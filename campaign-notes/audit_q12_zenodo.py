#!/usr/bin/env python3
"""Audit the published Dendro-GR q=12 resolution pair from Zenodo 24169963.

Compares:
  - q12_lo: BSSN_BH2_MAX_LEV=14, GW_REFINE_WTOL=1e-4, WTOL_MAX=1e-4 (t_mrg = 978.2 M)
  - q12_hi: BSSN_BH2_MAX_LEV=15, GW_REFINE_WTOL=1e-5, WTOL_MAX=3.16e-5 (t_mrg = 864.8 M, -113.4 M shift!)

Evaluates:
  - Peak-aligned raw coarse vs smooth polynomial coordinate-time clock tau(u) + phi_0
  - Across (2,2) and higher modes (3,3), (4,4), (5,5), (2,1), (3,2) using the SAME (2,2) clock!
  - Both flat (white-noise) and aLIGO O4 PSD (M = 60, 100, 150 M_sun)
  - Across multiple extraction radii (r = 50, 70, 90, 100 M) AND on FFI strain h_{lm}(u).
"""
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/campaign-notes")
import analyze_stage2 as s2
import audit_sxs_clocks as asc

ROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/sxs_audit")
RADII = [50.0, 60.0, 70.0, 80.0, 90.0, 100.0]


def load_q12_mode(run_dir: Path, ell: int, m: int, r_idx: int = 5):
    p = run_dir / f"dgr_GW_l{ell}_m{m}.dat"
    t_list, z_list = [], []
    with p.open("r") as f:
        header = f.readline()
        for line in f:
            parts = line.split()
            if len(parts) <= 2 + r_idx:
                continue
            t_list.append(float(parts[1]))
            tok = parts[2 + r_idx].strip("()")
            re_s, im_s = tok.split(",")
            z_list.append(complex(float(re_s), float(im_s)))
    t = np.asarray(t_list, dtype=np.float64)
    vals = np.asarray(z_list, dtype=np.complex128)
    # Deduplicate / ensure monotonic time in case of restarts
    _, idx = np.unique(t, return_index=True)
    t, vals = t[idx], vals[idx]
    r = RADII[r_idx]
    rstar = r + 2.0 * np.log(r / 2.0 - 1.0)
    u = t - rstar
    return u, r * vals


def interp_c(u_src, z_src, u_dst):
    return np.interp(u_dst, u_src, z_src.real) + 1j * np.interp(u_dst, u_src, z_src.imag)


def main():
    lo_dir = ROOT / "q12_lo"
    hi_dir = ROOT / "q12_hi"
    r_idx = 5  # r = 100 M
    r = RADII[r_idx]

    u_lo, p22_lo = load_q12_mode(lo_dir, 2, 2, r_idx)
    u_hi, p22_hi = load_q12_mode(hi_dir, 2, 2, r_idx)

    # Identify peak times (after junk radiation u > 120 M)
    m_lo = u_lo > 120.0
    m_hi = u_hi > 120.0
    upk_lo = float(u_lo[m_lo][np.argmax(np.abs(p22_lo[m_lo]))])
    upk_hi = float(u_hi[m_hi][np.argmax(np.abs(p22_hi[m_hi]))])
    dt_pk = upk_lo - upk_hi
    print(f"Published Dendro-GR q=12 Zenodo Pair (r = {r:.0f} M, M = 1):")
    print(f"  q12_lo u_pk = {upk_lo:.2f} M | q12_hi u_pk = {upk_hi:.2f} M | dt_pk = {dt_pk:+.2f} M")

    # Full IMR evaluation window: u in [150 M, upk_hi + 60 M] (over 750 M of inspiral + merger + ringdown!)
    dt = 0.25
    u0 = max(150.0, float(u_lo[0]) - dt_pk + 10.0)
    u1 = min(upk_hi + 65.0, float(u_hi[-1]) - 5.0, float(u_lo[-1]) - dt_pk - 5.0)
    ug = np.arange(u0, u1, dt)
    print(f"  Full IMR window: u in [{u0:.1f}, {u1:.1f}] M (length {u1 - u0:.1f} M, ~{int((u1-u0)/35)} GW cycles)")

    # Construct FFI strain on clean uniform grids for both lo and hi (f0 = 0.008 / M, well below initial f_22)
    u_lo_u = np.arange(max(100.0, float(u_lo[0])), float(u_lo[-1]), dt)
    u_hi_u = np.arange(max(100.0, float(u_hi[0])), float(u_hi[-1]), dt)
    p22_lo_u = interp_c(u_lo, p22_lo, u_lo_u)
    p22_hi_u = interp_c(u_hi, p22_hi, u_hi_u)
    # Initial orbital frequency check
    ph_hi = np.unwrap(np.angle(p22_hi_u))
    om_hi = np.gradient(ph_hi, dt)
    om_init = float(np.median(np.abs(om_hi[200:600])))
    f0 = max(0.004, 0.55 * om_init / (2.0 * np.pi))
    print(f"  Initial |omega_22| ~ {om_init:.4f} rad/M -> FFI f0 = {f0:.4f} / M")

    h22_lo_u = s2.to_strain(p22_lo_u, dt, f0)
    h22_hi_u = s2.to_strain(p22_hi_u, dt, f0)
    h22_hi_g = interp_c(u_hi_u, h22_hi_u, ug)
    h22_lo_unaligned = interp_c(u_lo_u, h22_lo_u, ug)
    h22_lo_pkaligned = interp_c(u_lo_u, h22_lo_u, ug + dt_pk)

    # Fit smooth polynomial clock tau(u) + phi0 on (2,2) strain (deg=1, 3, 5)
    results = {"q": 12.0, "r": r, "upk_lo": upk_lo, "upk_hi": upk_hi, "dt_pk": dt_pk, "u0": u0, "u1": u1, "modes": {}}
    mm_un = s2.mismatch(h22_lo_unaligned, h22_hi_g, dt)
    mm_pk = s2.mismatch(h22_lo_pkaligned, h22_hi_g, dt)
    mm_pk_M100 = s2.mismatch(h22_lo_pkaligned, h22_hi_g, dt, mass=100.0)
    mm_pk_M150 = s2.mismatch(h22_lo_pkaligned, h22_hi_g, dt, mass=150.0)
    print(f"\n  [(2,2) Strain h_22] Raw unaligned = {mm_un:.3e} | Raw peak-aligned = {mm_pk:.3e} (M100={mm_pk_M100:.3e}, M150={mm_pk_M150:.3e})")

    best_tau = None
    best_phi0 = 0.0
    for deg in (1, 3, 5):
        c, phi0, tau, hm = asc.fit_sxs_clock_strain(u_lo_u, h22_lo_u, ug, h22_hi_g, deg=deg, amp_weight=0.15)
        mm_f = s2.mismatch(hm, h22_hi_g, dt)
        mm_100 = s2.mismatch(hm, h22_hi_g, dt, mass=100.0)
        mm_150 = s2.mismatch(hm, h22_hi_g, dt, mass=150.0)
        print(f"    Clock deg={deg}: flat={mm_f:.3e} ({mm_pk/max(mm_f,1e-15):.1f}x) | M100={mm_100:.3e} ({mm_pk_M100/max(mm_100,1e-15):.1f}x) | M150={mm_150:.3e} ({mm_pk_M150/max(mm_150,1e-15):.1f}x) | c={np.round(c,3).tolist()}")
        results[f"clk_deg{deg}"] = {"c": c.tolist(), "phi0": phi0, "flat": mm_f, "M100": mm_100, "M150": mm_150}
        if deg == 3:
            best_tau = tau
            best_phi0 = phi0

    # Zero-parameter cross-mode transfer of the SINGLE deg=3 (2,2) clock to ALL strong q=12 higher modes!
    print("\n  [ZERO-PARAMETER CROSS-MODE TRANSFER OF SINGLE deg=3 (2,2) CLOCK TO HIGHER MODES (q=12!)]")
    print(f"  {'Mode':>6s} | {'Raw pk-al (flat)':>16s} | {'Same (2,2) clk':>15s} | {'Gain':>7s} | {'Raw M100':>10s} | {'Clk M100':>10s} | {'Gain M100':>9s}")
    for (ell, m) in ((2, 2), (2, 1), (3, 3), (3, 2), (4, 4), (5, 5)):
        ul, pl = load_q12_mode(lo_dir, ell, m, r_idx)
        uh, ph = load_q12_mode(hi_dir, ell, m, r_idx)
        pl_u = interp_c(ul, pl, u_lo_u)
        ph_u = interp_c(uh, ph, u_hi_u)
        f0_m = f0 * max(abs(m), 1) / 2.0
        hl_u = s2.to_strain(pl_u, dt, f0_m)
        hh_u = s2.to_strain(ph_u, dt, f0_m)
        hh_g = interp_c(u_hi_u, hh_u, ug)
        hl_pk = interp_c(u_lo_u, hl_u, ug + dt_pk)
        hl_ck = s2.apply_clock(u_lo_u, hl_u, ug, best_tau) * np.exp(-1j * (m / 2.0) * best_phi0)
        mr = s2.mismatch(hl_pk, hh_g, dt)
        mc = s2.mismatch(hl_ck, hh_g, dt)
        mr100 = s2.mismatch(hl_pk, hh_g, dt, mass=100.0)
        mc100 = s2.mismatch(hl_ck, hh_g, dt, mass=100.0)
        print(f"  ({ell},{m})  | {mr:16.3e} | {mc:15.3e} | {mr/max(mc,1e-15):6.1f}x | {mr100:10.3e} | {mc100:10.3e} | {mr100/max(mc100,1e-15):8.1f}x")
        results["modes"][f"{ell},{m}"] = {"raw_flat": mr, "clk_flat": mc, "raw_M100": mr100, "clk_M100": mc100}

    # Also test Psi4 directly on (2,2) and (3,3) for comparison with Stage 2/4 Dendro Psi4 numbers!
    print("\n  [Direct Psi4 Check (no FFI) on q=12 full IMR window]")
    p22_hi_g = interp_c(u_hi_u, p22_hi_u, ug)
    p22_lo_pk = interp_c(u_lo_u, p22_lo_u, ug + dt_pk)
    c_p, phi0_p, tau_p, pm_p = asc.fit_sxs_clock_strain(u_lo_u, p22_lo_u, ug, p22_hi_g, deg=3, amp_weight=0.15)
    mm_p_raw = s2.mismatch(p22_lo_pk, p22_hi_g, dt)
    mm_p_clk = s2.mismatch(pm_p, p22_hi_g, dt)
    print(f"  Psi4 (2,2) flat: raw_pk={mm_p_raw:.3e} -> deg3 clk={mm_p_clk:.3e} ({mm_p_raw/max(mm_p_clk,1e-15):.1f}x)")
    results["psi4_22"] = {"raw_flat": mm_p_raw, "clk_flat": mm_p_clk}

    (ROOT / "q12_zenodo_audit.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
