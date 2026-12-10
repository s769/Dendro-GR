#!/usr/bin/env python3
"""Generate consistent Dendro-GR parameter files for Stage 2 resolution ladders.

Uses:
  - Fixed initial separation D = 8.0 M (TPID_PAR_B = 4.0) matching shipped q1/q2/q4/q8.par.toml.
  - Exact quadratic-in-nu fit to shipped Dendro-GR quasi-circular P_t/nu (exact to 8e-16 across q=1,2,4,8),
    cubic-in-nu fit to P_r/nu^2, and linear-in-nu fit to COM offset/(4*dm).
  - For aligned spins (chi1, chi2 along +z), adds the 3PN ADM + 2.5PN SO + 2PN SS delta (P_t, P_r)
    and sets TPID_GIVE_BARE_MASS = 0 so TwoPunctures solves iteratively for exact ADM target masses
    m1 = 1/(1+q), m2 = q/(1+q).
  - Production q1.par.toml physics & adaptivity defaults (CFL=0.25, REMESH_TEST_FREQ=50,
    GW radii 50..100, l-modes 2..4, SSL+CAHD+CAKO enabled, VTU output off).
"""
import argparse
import os
import re
from pathlib import Path
import numpy as np

REPO = Path("/ccs/home/srvenkat/Dendro-GR")
BASE_PAR = REPO / "BSSN_GR/pars/q1.par.toml"

# Exact fits to shipped q1, q2, q4, q8.par.toml at D = 8.0 (nu in [0.09877, 0.25])
_REF_Q = np.array([1.0, 2.0, 4.0, 8.0])
_REF_NU = _REF_Q / (1.0 + _REF_Q) ** 2
_REF_DM = (_REF_Q - 1.0) / (1.0 + _REF_Q)
_REF_PT = np.array([0.11284523509709575, 0.10049503227336423, 0.072660384960834906, 0.045037160824992511])
_REF_PR = np.array([-0.002284343811437988, -1.7777739959719536e-3, -1.0647800324181081e-3, -4.9937526172918957e-4])
_REF_OFF = np.array([0.0, 1.323826943609176, 2.387283272139298, 3.1006184869893736])

_C_PT = np.polyfit(_REF_NU, _REF_PT / _REF_NU, 2)           # exact to 7.8e-16
_C_PR = np.polyfit(_REF_NU, _REF_PR / (_REF_NU ** 2), 3)    # exact across q=1,2,4,8
_C_OFF = np.polyfit(_REF_NU[1:], _REF_OFF[1:] / (4.0 * _REF_DM[1:]), 1)


def _adm_pt_pr(q, D, chi1, chi2):
    """3PN ADM + 2.5PN SO + 2PN SS quasi-circular (P_r, P_t) for spin delta computation."""
    m1 = 1.0 / (1.0 + q)
    m2 = q / (1.0 + q)
    nu = m1 * m2
    dm = m2 - m1
    S1 = m1 * m1 * chi1
    S2 = m2 * m2 * chi2
    S = S1 + S2
    S_star = nu * (chi1 + chi2)
    Sigma = m2 * chi2 - m1 * chi1
    S0 = m1 * chi1 + m2 * chi2
    pi2 = np.pi ** 2

    def H_adm(r, L):
        u = 1.0 / r
        p2 = (L * u) ** 2
        H0 = 0.5 * p2 - u
        H1 = (1.0 / 8.0) * (3 * nu - 1) * p2 ** 2 - 0.5 * (3 + nu) * u * p2 + 0.5 * u ** 2
        H2 = (
            (1.0 / 16.0) * (1 - 5 * nu + 5 * nu ** 2) * p2 ** 3
            + (1.0 / 8.0) * (5 - 20 * nu - 3 * nu ** 2) * u * p2 ** 2
            + 0.5 * (5 + 8 * nu) * u ** 2 * p2
            - 0.25 * (1 + 3 * nu) * u ** 3
        )
        H3 = (
            (1.0 / 128.0) * (-5 + 35 * nu - 70 * nu ** 2 + 35 * nu ** 3) * p2 ** 4
            + (1.0 / 16.0) * (-7 + 42 * nu - 53 * nu ** 2 - 5 * nu ** 3) * u * p2 ** 3
            + (1.0 / 16.0) * (-27 + 136 * nu + 109 * nu ** 2) * u ** 2 * p2 ** 2
            + (1.0 / 16.0) * (-50 + (67.0 / 3.0 * pi2 - 335.0 / 3.0) * nu - 23 * nu ** 2) * u ** 3 * p2
            + (1.0 / 8.0) * (1 + (109.0 / 12.0 - 21.0 / 32.0 * pi2) * nu) * u ** 4
        )
        gS = 2.0 + (3.0 / 8.0) * nu * p2 - (9.0 / 2.0 + 3.0 / 2.0 * nu) * u
        gSs = 1.5 + (-5.0 / 8.0 + 0.5 * nu) * p2 - (5.0 + 2.0 * nu) * u
        H_SO = (L * u ** 3) * (gS * S + gSs * S_star)
        # 2PN SS (Damour 2001 Eq. 3.7): H_SS = +(1/(2 r^3 nu)) * [3(S0.n)^2 - S0^2] = -0.5 u^3 S0^2 / nu (aligned z)
        H_SS = -0.5 * u ** 3 * (S0 ** 2) / nu
        return H0 + H1 + H2 + H3 + H_SO + H_SS

    def solve_L(r_val):
        lo, hi = 0.5 * np.sqrt(r_val), 2.5 * np.sqrt(r_val)
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            d = (H_adm(r_val + 1e-5, mid) - H_adm(r_val - 1e-5, mid)) / 2e-5
            if d > 0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    L = solve_L(D)
    P_t = nu * L / D
    omega = (H_adm(D, L + 1e-6) - H_adm(D, L - 1e-6)) / 2e-6
    dEdr = (nu * H_adm(D + 1e-4, solve_L(D + 1e-4)) - nu * H_adm(D - 1e-4, solve_L(D - 1e-4))) / 2e-4
    x = omega ** (2.0 / 3.0)
    flux = (32.0 / 5.0) * nu ** 2 * x ** 5 * (
        1.0
        - (1247.0 / 336.0 + 35.0 / 12.0 * nu) * x
        + (4.0 * np.pi - (11.0 / 4.0) * S - (5.0 / 4.0) * dm * Sigma) * x ** 1.5
        + (-44711.0 / 9072.0 + 9271.0 / 504.0 * nu + 65.0 / 18.0 * nu ** 2) * x ** 2
    )
    drdt = -flux / dEdr
    p_t = L / D
    d2H_dpr2 = 1.0 + 0.5 * (3 * nu - 1) * p_t ** 2 - (3.0 + nu) / D
    P_r = nu * drdt / d2H_dpr2
    return P_r, P_t


def _tm_pt_pr(q, D, chi1=0.0, chi2=0.0, theta1=0.0, theta2=0.0):
    """Tichy & Marronetti (2011) Eqs. 20-21 / Kidder (1995) 2PN spin-inclined (P_r, P_t).
    Spins lie in the x-z plane at polar angles theta1, theta2 (rad) from +z;
    for aligned spins with signed chi, theta=0 (chi>=0) or pi (chi<0) reproduces exact sign."""
    m1 = 1.0 / (1.0 + q)
    m2 = q / (1.0 + q)
    nu = m1 * m2
    gmd = 1.0 / D
    # Convert signed (chi, theta) to magnitude + unit vector in x-z plane
    s1_mag, s2_mag = abs(chi1), abs(chi2)
    th1 = theta1 if chi1 >= 0.0 else (np.pi - theta1)
    th2 = theta2 if chi2 >= 0.0 else (np.pi - theta2)
    c1, c2 = np.cos(th1), np.cos(th2)
    s12_dot = np.sin(th1) * np.sin(th2) + c1 * c2
    ss_fac = s12_dot - 3.0 * c1 * c2
    t0 = nu * np.sqrt(D) * (
        1.0
        + 2.0 * gmd
        - 0.25 * (s1_mag * c1 * (8.0 * m1 ** 2 + 7.0 * nu) + s2_mag * c2 * (8.0 * m2 ** 2 + 7.0 * nu)) * (gmd ** 1.5)
        + (0.5 * (5.0 - 9.0 * nu) - 0.75 * nu * s1_mag * s2_mag * ss_fac) * (gmd ** 2)
    )
    t1 = -0.25 * nu * np.sqrt(D) * s1_mag * c1 * (4.0 * m1 ** 2 + nu) * (gmd ** 1.5)
    t2 = -0.25 * nu * np.sqrt(D) * s2_mag * c2 * (4.0 * m2 ** 2 + nu) * (gmd ** 1.5)
    pt = float((t0 + t1 + t2) / D)
    rdot = -(64.0 / 5.0) * nu * (gmd ** 3) * (
        1.0
        - ((1751.0 + 588.0 * nu) / 336.0) * gmd
        - ((7.0 / 12.0) * (s1_mag * c1 * (19.0 * m1 ** 2 + 15.0 * nu) + s2_mag * c2 * (19.0 * m2 ** 2 + 15.0 * nu)) - 4.0 * np.pi) * (gmd ** 1.5)
        - (5.0 / 48.0) * nu * s1_mag * s2_mag * (59.0 * s12_dot - 173.0 * c1 * c2) * (gmd ** 2)
    )
    pr = float(nu * rdot)
    return pr, pt


def qc_params(q, chi1=0.0, chi2=0.0, D=8.0, theta1=0.0, theta2=0.0, pt_scale=1.0):
    m1 = 1.0 / (1.0 + q)
    m2 = q / (1.0 + q)
    nu = m1 * m2
    dm = m2 - m1
    P_t_ref8 = nu * float(np.polyval(_C_PT, nu))
    P_r_ref8 = (nu ** 2) * float(np.polyval(_C_PR, nu))
    off_x = 0.0 if abs(dm) < 1e-12 else 0.5 * D * dm * float(np.polyval(_C_OFF, nu))
    if abs(D - 8.0) < 1e-9 and abs(theta1) < 1e-12 and abs(theta2) < 1e-12:
        if abs(chi1) > 0 or abs(chi2) > 0:
            pr_s, pt_s = _adm_pt_pr(q, D, chi1, chi2)
            pr_0, pt_0 = _adm_pt_pr(q, D, 0.0, 0.0)
            P_t = P_t_ref8 + (pt_s - pt_0)
            P_r = P_r_ref8 + (pr_s - pr_0)
        else:
            P_t, P_r = P_t_ref8, P_r_ref8
    else:
        # Calibrate Tichy-Marronetti 2PN (P_r, P_t) continuously to exact D=8.0 shipped pars
        pr8_tm, pt8_tm = _tm_pt_pr(q, 8.0, 0.0, 0.0)
        prD_tm, ptD_tm = _tm_pt_pr(q, D, chi1, chi2, theta1=theta1, theta2=theta2)
        P_t = ptD_tm * (P_t_ref8 / pt8_tm)
        P_r = prD_tm * (P_r_ref8 / pr8_tm)
    P_t *= float(pt_scale)
    return m1, m2, off_x, P_r, P_t


def sub_key(text, key, val):
    new_text, n = re.subn(rf"^{re.escape(key)} = .*$", f"{key} = {val}", text, flags=re.M)
    if n == 0:
        new_text = f"{key} = {val}\n" + text
    return new_text


def fmt_f(x):
    s = f"{float(x):.15g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s


def write_par(
    out_path,
    q,
    chi1,
    chi2,
    lev_small,
    lev_big,
    tend,
    tpid_prefix,
    remesh_freq=50,
    checkpt_freq=0,
    tpid_n=(80, 94, 12),
    tpid_dir=None,
    sep=8.0,
    amr_r1_override=None,
    amr_r2_override=None,
    spin_theta_deg=None,
    pt_scale=1.0,
):
    th_rad = 0.0 if spin_theta_deg is None else float(np.deg2rad(spin_theta_deg))
    m1, m2, off_x, pr, pt = qc_params(q, chi1, chi2, D=sep, theta1=th_rad, theta2=th_rad, pt_scale=pt_scale)
    # CRITICAL (grUtils.cpp:179-188): when TPID_GIVE_BARE_MASS=1, grUtils overwrites
    # TPID::par_m_plus/minus with BSSN_BH{1,2}.MASS (ADM masses!), ignoring TPID_TARGET_M_*.
    # When TPID_GIVE_BARE_MASS=0, grUtils sets TPID::par_m_plus/minus = TPID_TARGET_M_PLUS/MINUS,
    # and TwoPunctures() in bssnSolverCUDA only calls TPRestore() (never runs Newton!).
    # So for evolution runs (--tpid-dir given), we set TPID_GIVE_BARE_MASS=0 and pass the
    # exact solved bare masses in TPID_TARGET_M_PLUS/MINUS while keeping BSSN_BH{1,2}.MASS = ADM masses!
    give_bare = 0
    target_mp, target_mm = m1, m2
    if tpid_dir is not None:
        tdir = Path(tpid_dir)
        tlog = (tdir / "tpid.log").read_text()
        tpar = (tdir / "tpid.par.toml").read_text()
        ms = re.findall(r"Bare masses:\s*mp=([0-9.eE+-]+),\s*mm=([0-9.eE+-]+)", tlog)
        if not ms:
            raise RuntimeError(f"Could not find solved bare masses in {tdir}/tpid.log")
        give_bare = 0
        target_mp, target_mm = float(ms[-1][0]), float(ms[-1][1])
        tpid_n = (
            int(re.search(r"TPID_NPOINTS_A = (\d+)", tpar).group(1)),
            int(re.search(r"TPID_NPOINTS_B = (\d+)", tpar).group(1)),
            int(re.search(r"TPID_NPOINTS_PHI = (\d+)", tpar).group(1)),
        )
    b = 0.5 * sep
    x1 = off_x + b
    x2 = off_x - b
    # Dimensionful spin S = m^2 * |chi|; polar angle SPIN_THETA from +z in x-z plane
    s1 = m1 * m1 * abs(chi1)
    th1 = (0.0 if chi1 >= 0.0 else float(np.pi)) if spin_theta_deg is None else th_rad
    s2 = m2 * m2 * abs(chi2)
    th2 = (0.0 if chi2 >= 0.0 else float(np.pi)) if spin_theta_deg is None else th_rad

    max_lev = max(lev_small, lev_big)
    # Constant GW sampling interval dT ~ 0.5208 M matching Horizon run_resstudy2.sh (32/64/128/256 at caps 13/14/15/16)
    gwf = max(1, 32 * (1 << max(0, max_lev - 13)))
    amr_r1 = round(2.0 * m1, 4) if amr_r1_override is None else float(amr_r1_override)
    amr_r2 = round(2.0 * m2, 4) if amr_r2_override is None else float(amr_r2_override)

    text = BASE_PAR.read_text()
    bh1_str = (
        f"{{ MASS = {fmt_f(m1)}, X = {fmt_f(x1)}, Y = 0.0, Z = 0.0, "
        f"V_X = {pr:.15e}, V_Y = {pt:.15e}, V_Z = 0.0, "
        f"SPIN = {s1:.15e}, SPIN_THETA = {fmt_f(th1)}, SPIN_PHI = 0.0 }}"
    )
    bh2_str = (
        f"{{ MASS = {fmt_f(m2)}, X = {fmt_f(x2)}, Y = 0.0, Z = 0.0, "
        f"V_X = {-pr:.15e}, V_Y = {-pt:.15e}, V_Z = 0.0, "
        f"SPIN = {s2:.15e}, SPIN_THETA = {fmt_f(th2)}, SPIN_PHI = 0.0 }}"
    )
    off_str = f"{{ X = {fmt_f(off_x)}, Y = 0.0, Z = 0.0 }}"

    updates = [
        ("BSSN_RESTORE_SOLVER", "0"),
        ("BSSN_IO_OUTPUT_FREQ", "0"),
        ("BSSN_CHECKPT_FREQ", str(checkpt_freq)),
        ("BSSN_REMESH_TEST_FREQ", str(remesh_freq)),
        ("BSSN_GW_EXTRACT_FREQ", str(gwf)),
        ("BSSN_MAXDEPTH", str(max_lev)),
        ("BSSN_BH1_MAX_LEV", str(lev_small)),
        ("BSSN_BH2_MAX_LEV", str(lev_big)),
        ("BSSN_BH1_AMR_R", fmt_f(amr_r1)),
        ("BSSN_BH1_CONSTRAINT_R", fmt_f(amr_r1)),
        ("BSSN_BH2_AMR_R", fmt_f(amr_r2)),
        ("BSSN_BH2_CONSTRAINT_R", fmt_f(amr_r2)),
        ("BSSN_BH1", bh1_str),
        ("BSSN_BH2", bh2_str),
        ("BSSN_RK_TIME_END", fmt_f(tend)),
        ("TPID_PAR_B", fmt_f(b)),
        ("TPID_CENTER_OFFSET", off_str),
        ("TPID_GIVE_BARE_MASS", str(give_bare)),
        ("TPID_TARGET_M_PLUS", fmt_f(target_mp)),
        ("TPID_TARGET_M_MINUS", fmt_f(target_mm)),
        ("TPID_NPOINTS_A", str(tpid_n[0])),
        ("TPID_NPOINTS_B", str(tpid_n[1])),
        ("TPID_NPOINTS_PHI", str(tpid_n[2])),
        ("TPID_NEWTON_TOL", "1e-13"),
        ("TPID_ADM_TOL", "1e-10"),
        ("TPID_FILEPREFIX", f'"{tpid_prefix}"'),
        ("BSSN_GW_NUM_LMODES", "3"),
        ("BSSN_GW_L_MODES", "[ 2, 3, 4 ]"),
    ]
    for k, v in updates:
        text = sub_key(text, k, v)
    Path(out_path).write_text(text)
    dx1 = 800.0 / (2 ** lev_small * 6.0)
    dx2 = 800.0 / (2 ** lev_big * 6.0)
    print(
        f"Wrote {out_path}: q={q:g} D={sep:g} chi=({chi1:+.2f},{chi2:+.2f}) L=({lev_small},{lev_big}) "
        f"R_AMR=({amr_r1:g},{amr_r2:g}) dx1/m1={dx1/m1:.4f} dx2/m2={dx2/m2:.4f} tend={tend} gwf={gwf} Pt={pt:.6f} Pr={pr:.3e}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--q", type=float, required=True)
    ap.add_argument("--chi1", type=float, default=0.0)
    ap.add_argument("--chi2", type=float, default=0.0)
    ap.add_argument("--lev-small", type=int, required=True)
    ap.add_argument("--lev-big", type=int, required=True)
    ap.add_argument("--tend", type=float, required=True)
    ap.add_argument("--tpid-prefix", default="tp_stage2")
    ap.add_argument("--remesh-freq", type=int, default=50)
    ap.add_argument("--checkpt-freq", type=int, default=0)
    ap.add_argument("--tpid-n", default="80,94,12")
    ap.add_argument("--tpid-dir", default=None, help="Load solved bare masses and TPID_NPOINTS_* from this solved TPID dir")
    ap.add_argument("--sep", type=float, default=8.0, help="Initial coordinate separation D = 2*TPID_PAR_B (default 8.0)")
    ap.add_argument("--amr-r1", type=float, default=None, help="Override BSSN_BH1_AMR_R and CONSTRAINT_R")
    ap.add_argument("--amr-r2", type=float, default=None, help="Override BSSN_BH2_AMR_R and CONSTRAINT_R")
    ap.add_argument("--spin-theta-deg", type=float, default=None, help="Polar tilt angle from +z (deg) for both spins (precessing)")
    ap.add_argument("--pt-scale", type=float, default=1.0, help="Multiply tangential momentum P_t by this factor (<1 induces eccentricity)")
    a = ap.parse_args()
    tn = tuple(int(x) for x in a.tpid_n.split(","))
    write_par(
        a.out, a.q, a.chi1, a.chi2, a.lev_small, a.lev_big, a.tend,
        a.tpid_prefix, a.remesh_freq, a.checkpt_freq, tn, tpid_dir=a.tpid_dir,
        sep=a.sep, amr_r1_override=a.amr_r1, amr_r2_override=a.amr_r2,
        spin_theta_deg=a.spin_theta_deg, pt_scale=a.pt_scale,
    )


if __name__ == "__main__":
    main()
