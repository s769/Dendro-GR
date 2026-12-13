#!/usr/bin/env python3
"""Generate Dendro-GR parameter files for FULLY GENERIC 9D Precessing + Eccentric BBHs
(arbitrary 3D tilted spins chi1=(c1x,c1y,c1z), chi2=(c2x,c2y,c2z), arbitrary sep D0, eccentric pt_scale).

Convention (matching Dendro-GR BSSN_GR/src/grUtils.cpp:540-547):
  - q = m2 / m1 >= 1, BH1 = lighter secondary (m1 = 1/(1+q)), BH2 = heavier primary (m2 = q/(1+q))
  - S_i = m_i^2 * |chi_i|, SPIN_THETA = acos(chi_iz / |chi_i|), SPIN_PHI = atan2(chi_iy, chi_ix)
  - Uses full 3D Kidder/Tichy-Marronetti 2PN (P_r, P_t) calibrated continuously to shipped Dendro-GR anchors
  - Uses elevated TPID_NPOINTS_PHI=16 for non-axisymmetric 3D tilted spins and enforces dx1/m1 <= 0.020!
"""
import argparse
import math
import re
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/campaign-notes")
sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/oed-surrogate")
import make_stage2_par as m2
import make_highq_par as mhq


def tm_3d_pt_pr(q, D, chi1_vec, chi2_vec):
    """Kidder (1995) / Tichy-Marronetti (2011) 2PN quasi-circular (P_r, P_t) for arbitrary 3D spin vectors."""
    m1 = 1.0 / (1.0 + q)
    m2_ = q / (1.0 + q)
    nu = m1 * m2_
    gmd = 1.0 / D
    c1 = np.asarray(chi1_vec, dtype=np.float64)
    c2 = np.asarray(chi2_vec, dtype=np.float64)
    s1z, s2z = float(c1[2]), float(c2[2])
    s12_dot = float(np.dot(c1, c2))
    ss_fac = s12_dot - 3.0 * s1z * s2z
    t0 = nu * math.sqrt(D) * (
        1.0
        + 2.0 * gmd
        - 0.25 * (s1z * (8.0 * m1 ** 2 + 7.0 * nu) + s2z * (8.0 * m2_ ** 2 + 7.0 * nu)) * (gmd ** 1.5)
        + (0.5 * (5.0 - 9.0 * nu) - 0.75 * nu * ss_fac) * (gmd ** 2)
    )
    t1 = -0.25 * nu * math.sqrt(D) * s1z * (4.0 * m1 ** 2 + nu) * (gmd ** 1.5)
    t2 = -0.25 * nu * math.sqrt(D) * s2z * (4.0 * m2_ ** 2 + nu) * (gmd ** 1.5)
    pt = float((t0 + t1 + t2) / D)
    rdot = -(64.0 / 5.0) * nu * (gmd ** 3) * (
        1.0
        - ((1751.0 + 588.0 * nu) / 336.0) * gmd
        - ((7.0 / 12.0) * (s1z * (19.0 * m1 ** 2 + 15.0 * nu) + s2z * (19.0 * m2_ ** 2 + 15.0 * nu)) - 4.0 * math.pi) * (gmd ** 1.5)
        - (5.0 / 48.0) * nu * (59.0 * s12_dot - 173.0 * s1z * s2z) * (gmd ** 2)
    )
    return float(nu * rdot), pt


def vec_to_spherical(v):
    mag = float(np.linalg.norm(v))
    if mag < 1e-12:
        return 0.0, 0.0, 0.0
    th = math.acos(float(np.clip(v[2] / mag, -1.0, 1.0)))
    ph = math.atan2(float(v[1]), float(v[0]))
    if ph < 0.0:
        ph += 2.0 * math.pi
    return mag, th, ph


def write_generic9d_par(
    out_path, q, chi1_vec, chi2_vec, pt_scale=0.90, sep=10.5,
    lev_small=15, lev_big=14, gw_wtol=1e-4, wtol_max=1e-4,
    tend=750.0, tpid_prefix="tp_prec9d", tpid_dir=None,
    tpid_n=(64, 72, 16), remesh_freq=50, checkpt_freq=2500,
):
    m2._C_PT = mhq._C_PT
    m2._C_PR = mhq._C_PR
    m2._C_OFF = mhq._C_OFF

    m1 = 1.0 / (1.0 + q)
    m2_ = q / (1.0 + q)
    nu = m1 * m2_
    dm = m2_ - m1

    # Resolution safety audit (hard Dendro-GR advection threshold: dx1 / m1 <= 0.0203!)
    # q1.par.toml uses domain [-400, 400] (width 800) and BSSN_ELE_ORDER = 6 -> dx = 800 / (6 * 2^L)
    dx1 = 800.0 / (6.0 * (1 << lev_small))
    dx_over_m1 = dx1 / m1
    if dx_over_m1 > 0.0203:
        raise ValueError(f"UNSAFE resolution: dx1/m1 = {dx_over_m1:.4f} > 0.0203 for q={q}, L_small={lev_small}!")

    P_t_ref8 = nu * float(np.polyval(mhq._C_PT, nu))
    P_r_ref8 = (nu ** 2) * float(np.polyval(mhq._C_PR, nu))
    off_x = 0.0 if abs(dm) < 1e-12 else 0.5 * sep * dm * float(np.polyval(mhq._C_OFF, nu))
    pr8_tm, pt8_tm = tm_3d_pt_pr(q, 8.0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    prD_tm, ptD_tm = tm_3d_pt_pr(q, sep, chi1_vec, chi2_vec)
    P_t = ptD_tm * (P_t_ref8 / pt8_tm) * float(pt_scale)
    P_r = prD_tm * (P_r_ref8 / pr8_tm)

    target_mp, target_mm = m1, m2_
    if tpid_dir is not None:
        tdir = Path(tpid_dir)
        tlog = (tdir / "tpid.log").read_text()
        tpar = (tdir / "tpid.par.toml").read_text()
        ms = re.findall(r"Bare masses:\s*mp=([0-9.eE+-]+),\s*mm=([0-9.eE+-]+)", tlog)
        if not ms:
            raise RuntimeError(f"Could not find solved bare masses in {tdir}/tpid.log")
        target_mp, target_mm = float(ms[-1][0]), float(ms[-1][1])
        tpid_n = (
            int(re.search(r"TPID_NPOINTS_A = (\d+)", tpar).group(1)),
            int(re.search(r"TPID_NPOINTS_B = (\d+)", tpar).group(1)),
            int(re.search(r"TPID_NPOINTS_PHI = (\d+)", tpar).group(1)),
        )

    b = 0.5 * sep
    x1 = off_x + b
    x2 = off_x - b
    c1_mag, th1, ph1 = vec_to_spherical(chi1_vec)
    c2_mag, th2, ph2 = vec_to_spherical(chi2_vec)
    s1 = m1 * m1 * c1_mag
    s2 = m2_ * m2_ * c2_mag

    max_lev = max(lev_small, lev_big)
    gwf = max(1, 32 * (1 << max(0, max_lev - 13)))
    amr_r1 = round(2.0 * m1, 4)
    amr_r2 = round(2.0 * m2_, 4)

    text = m2.BASE_PAR.read_text()
    bh1_str = (
        f"{{ MASS = {m2.fmt_f(m1)}, X = {m2.fmt_f(x1)}, Y = 0.0, Z = 0.0, "
        f"V_X = {P_r:.15e}, V_Y = {P_t:.15e}, V_Z = 0.0, "
        f"SPIN = {s1:.15e}, SPIN_THETA = {m2.fmt_f(th1)}, SPIN_PHI = {m2.fmt_f(ph1)} }}"
    )
    bh2_str = (
        f"{{ MASS = {m2.fmt_f(m2_)}, X = {m2.fmt_f(x2)}, Y = 0.0, Z = 0.0, "
        f"V_X = {-P_r:.15e}, V_Y = {-P_t:.15e}, V_Z = 0.0, "
        f"SPIN = {s2:.15e}, SPIN_THETA = {m2.fmt_f(th2)}, SPIN_PHI = {m2.fmt_f(ph2)} }}"
    )
    updates = {
        "BSSN_BH1": bh1_str,
        "BSSN_BH2": bh2_str,
        "BSSN_BH1_MAX_LEV": str(lev_small),
        "BSSN_BH2_MAX_LEV": str(lev_big),
        "BSSN_MAXDEPTH": str(max_lev),
        "BSSN_BH1_AMR_R": m2.fmt_f(amr_r1),
        "BSSN_BH1_CONSTRAINT_R": m2.fmt_f(amr_r1),
        "BSSN_BH2_AMR_R": m2.fmt_f(amr_r2),
        "BSSN_BH2_CONSTRAINT_R": m2.fmt_f(amr_r2),
        "BSSN_RK_TIME_END": m2.fmt_f(tend),
        "BSSN_REMESH_TEST_FREQ": str(remesh_freq),
        "BSSN_CHECKPT_FREQ": str(checkpt_freq),
        "BSSN_RESTORE_SOLVER": "0",
        "BSSN_IO_OUTPUT_FREQ": "0",
        "BSSN_GW_EXTRACT_FREQ": str(gwf),
        "BSSN_GW_NUM_LMODES": "3",
        "BSSN_GW_L_MODES": "[ 2, 3, 4 ]",
        "BSSN_GW_REFINE_WTOL": m2.fmt_f(gw_wtol),
        "BSSN_WAVELET_TOL_MAX": m2.fmt_f(wtol_max),
        "TPID_PAR_B": m2.fmt_f(b),
        "TPID_CENTER_OFFSET": f"{{ X = {m2.fmt_f(off_x)}, Y = 0.0, Z = 0.0 }}",
        "TPID_TARGET_M_PLUS": f"{target_mp:.15e}",
        "TPID_TARGET_M_MINUS": f"{target_mm:.15e}",
        "TPID_GIVE_BARE_MASS": "0",
        "TPID_NPOINTS_A": str(tpid_n[0]),
        "TPID_NPOINTS_B": str(tpid_n[1]),
        "TPID_NPOINTS_PHI": str(tpid_n[2]),
        "TPID_NEWTON_TOL": "1e-11",
        "TPID_ADM_TOL": "1e-10",
        "TPID_FILEPREFIX": f'"{tpid_prefix}"',
    }
    for k, v in updates.items():
        text = m2.sub_key(text, k, v)
    Path(out_path).write_text(text)
    print(
        f"Wrote generic 9D par -> {out_path} | q={q:.2f}, D0={sep:.1f}M, pt_scale={pt_scale:.3f}, "
        f"|chi1|={c1_mag:.2f}(th={math.degrees(th1):.0f}d,ph={math.degrees(ph1):.0f}d), "
        f"|chi2|={c2_mag:.2f}(th={math.degrees(th2):.0f}d,ph={math.degrees(ph2):.0f}d) | "
        f"L={lev_small}_{lev_big}, dx1/m1={dx_over_m1:.4f} (SAFE!)"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--q", type=float, required=True)
    ap.add_argument("--chi1", nargs=3, type=float, default=[0.0, 0.0, 0.0], help="chi1x chi1y chi1z (smaller BH1)")
    ap.add_argument("--chi2", nargs=3, type=float, default=[0.0, 0.0, 0.0], help="chi2x chi2y chi2z (larger BH2)")
    ap.add_argument("--pt-scale", type=float, default=0.90)
    ap.add_argument("--sep", type=float, default=10.5)
    ap.add_argument("--lev-small", type=int, default=15)
    ap.add_argument("--lev-big", type=int, default=14)
    ap.add_argument("--gw-wtol", type=float, default=1e-4)
    ap.add_argument("--wtol-max", type=float, default=1e-4)
    ap.add_argument("--tend", type=float, default=750.0)
    ap.add_argument("--tpid-prefix", required=True)
    ap.add_argument("--tpid-dir", default=None)
    ap.add_argument("--tpid-n", default="64,72,16")
    ap.add_argument("--remesh-freq", type=int, default=50)
    ap.add_argument("--checkpt-freq", type=int, default=2500)
    a = ap.parse_args()
    tn = tuple(int(x) for x in a.tpid_n.split(","))
    write_generic9d_par(
        a.out, a.q, a.chi1, a.chi2, pt_scale=a.pt_scale, sep=a.sep,
        lev_small=a.lev_small, lev_big=a.lev_big, gw_wtol=a.gw_wtol, wtol_max=a.wtol_max,
        tend=a.tend, tpid_prefix=a.tpid_prefix, tpid_dir=a.tpid_dir,
        tpid_n=tn, remesh_freq=a.remesh_freq, checkpt_freq=a.checkpt_freq,
    )


if __name__ == "__main__":
    main()
