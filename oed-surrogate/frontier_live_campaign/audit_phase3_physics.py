#!/usr/bin/env python3
"""Verify GR Physics, 1/r Scaling, Ringdown, and Genuine 3D Precessing Mode Asymmetry
on all merged Phase-3 Generic 9D Precessing + Eccentric Frontier Dendro-GR runs."""
import math
import re
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/campaign-notes")
sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/oed-surrogate")
sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/oed-surrogate/frontier_live_campaign")

from wave_oed_driver import load_psi4_mode, psi4_to_strain_ffi
from phase2_generic9d_pfn import inertial_to_coprecessing_boyle, COPR_MODES_ALL

P3_RUNS = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_live_frontier_prec9d/runs")
RADII = [50.0, 60.0, 70.0, 80.0, 90.0, 100.0]


def load_psi4_at_r(run_dir: Path, ell: int, m: int, r_idx: int = 5):
    """Load complex r*Psi4(l,m) at extraction radius index r_idx (0->50M .. 5->100M)."""
    f = run_dir / "dat" / f"dgr_GW_l{ell}_m{m}.dat"
    r_col = 2 + r_idx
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
    a = np.array(rows, dtype=np.float64)
    _, idx = np.unique(a[:, 0][::-1], return_index=True)
    a = a[len(a) - 1 - idx]
    a = a[np.argsort(a[:, 0])]
    return a[:, 0], RADII[r_idx] * (a[:, 1] + 1j * a[:, 2])


def get_merger_time(run_dir: Path):
    bhf = run_dir / "dat" / "dgr_BHLocations.dat"
    if not bhf.exists():
        return None, 0.0, 99.0
    tm = None
    last_t, last_d = 0.0, 99.0
    for ln in bhf.read_text().splitlines()[1:]:
        p = ln.split()
        if len(p) >= 8 and p[0].isdigit():
            t = float(p[1])
            d = math.sqrt((float(p[2]) - float(p[5])) ** 2 + (float(p[3]) - float(p[6])) ** 2 + (float(p[4]) - float(p[7])) ** 2)
            if tm is None and d < 0.05 and t > 20.0:
                tm = t
            last_t, last_d = t, d
    return tm, last_t, last_d


def audit_case(rdir: Path):
    name = rdir.name
    tm, last_t, last_d = get_merger_time(rdir)
    if tm is None:
        return None
    post_mrg = last_t - tm
    dat = rdir / "dat"
    missing = [f"({l},{m})" for l, m in COPR_MODES_ALL if not (dat / f"dgr_GW_l{l}_m{m}.dat").exists()]
    if missing:
        print(f"  [WARN] {name}: missing {len(missing)}/21 modes: {missing[:5]}")
        return None

    # 1/r scaling & propagation delay on l=2 total power (rotationally invariant under precession!)
    t50, p50_list = None, []
    t100, p100_list = None, []
    for m in range(-2, 3):
        t5, z5 = load_psi4_at_r(rdir, 2, m, r_idx=0)
        t1, z1 = load_psi4_at_r(rdir, 2, m, r_idx=5)
        t50, t100 = t5, t1
        p50_list.append(z5)
        p100_list.append(z1)
    # Trim initial junk (t < r + 40M)
    a50 = np.sqrt(np.sum(np.abs(np.array(p50_list)) ** 2, axis=0))
    a100 = np.sqrt(np.sum(np.abs(np.array(p100_list)) ** 2, axis=0))
    m50 = t50 > 90.0
    m100 = t100 > 140.0
    i50 = int(np.argmax(a50[m50]))
    t_pk50 = float(t50[m50][i50])
    pk50 = float(a50[m50][i50])

    # Check if merger wave has already passed r=100M (t_last > tm + 115M)
    passed_100 = post_mrg >= 115.0
    if passed_100 and np.any(m100):
        i100 = int(np.argmax(a100[m100]))
        t_pk100 = float(t100[m100][i100])
        pk100 = float(a100[m100][i100])
        ratio_1r = pk100 / (pk50 + 1e-30)
        dt_prop = t_pk100 - t_pk50
        tail_pct = 100.0 * float(a100[-1]) / (pk100 + 1e-30)
    else:
        t_pk100, pk100, ratio_1r, dt_prop, tail_pct = float("nan"), float("nan"), float("nan"), float("nan"), float("nan")

    # Compute uniform grid strain & 3D precession diagnostics at r=100M (or r=50M if <115M post-merger)
    r_use = 5 if passed_100 else 0
    r_val = RADII[r_use]
    t_ref, _ = load_psi4_at_r(rdir, 2, 2, r_idx=r_use)
    t_start = max(r_val + 45.0, float(t_ref[0]) + 5.0)
    t_end = float(t_ref[-1]) - 1.0
    if t_end <= t_start + 50.0:
        return None
    tu = np.arange(t_start, t_end, 0.5)
    H2 = np.zeros((5, len(tu)), dtype=np.complex128)
    H3 = np.zeros((7, len(tu)), dtype=np.complex128)
    H4 = np.zeros((9, len(tu)), dtype=np.complex128)
    for k, m in enumerate(range(-2, 3)):
        ts, zs = load_psi4_at_r(rdir, 2, m, r_idx=r_use)
        zu = np.interp(tu, ts, zs.real) + 1j * np.interp(tu, ts, zs.imag)
        H2[k] = psi4_to_strain_ffi(tu, zu, f0=0.015)
    for k, m in enumerate(range(-3, 4)):
        ts, zs = load_psi4_at_r(rdir, 3, m, r_idx=r_use)
        zu = np.interp(tu, ts, zs.real) + 1j * np.interp(tu, ts, zs.imag)
        H3[k] = psi4_to_strain_ffi(tu, zu, f0=0.015)
    for k, m in enumerate(range(-4, 5)):
        ts, zs = load_psi4_at_r(rdir, 4, m, r_idx=r_use)
        zu = np.interp(tu, ts, zs.real) + 1j * np.interp(tu, ts, zs.imag)
        H4[k] = psi4_to_strain_ffi(tu, zu, f0=0.015)

    # Check equatorial symmetry breaking: aligned spin => h_{2,-2} == conj(h_{2,+2}) and |h_{2,1}| == |h_{2,-1}|!
    h2p2, h2m2 = H2[4], H2[0]
    h2p1, h2m1, h20 = H2[3], H2[1], H2[2]
    eq_asym = float(np.linalg.norm(h2p2 - np.conj(h2m2)) / (np.linalg.norm(h2p2) + 1e-30))
    # Note: for real Psi4 -> h, check norm of |h_{2,+2}| - |h_{2,-2}| too (phase-convention independent!)
    amp_asym_22 = float(np.linalg.norm(np.abs(h2p2) - np.abs(h2m2)) / (np.linalg.norm(np.abs(h2p2)) + 1e-30))
    e_l2_tot = float(np.sum(np.abs(H2) ** 2))
    e_ine_22 = float(np.sum(np.abs(h2p2) ** 2 + np.abs(h2m2) ** 2)) / (e_l2_tot + 1e-30)
    e_ine_21 = float(np.sum(np.abs(h2p1) ** 2 + np.abs(h2m1) ** 2)) / (e_l2_tot + 1e-30)
    e_ine_20 = float(np.sum(np.abs(h20) ** 2)) / (e_l2_tot + 1e-30)

    # Boyle co-precessing frame concentration!
    ipk = int(np.argmax(np.sum(np.abs(H2) ** 2, axis=0)))
    u_grid = tu - tu[ipk]
    H_cor21, Frame4, q_copr = inertial_to_coprecessing_boyle(H2, H3, H4, u_grid=u_grid)
    H2_cor = H_cor21[:5]
    e_copr_22 = float(np.sum(np.abs(H2_cor[4]) ** 2 + np.abs(H2_cor[0]) ** 2)) / (float(np.sum(np.abs(H2_cor) ** 2)) + 1e-30)
    # Tilt angle of Boyle principal axis relative to initial axis over [u_start, u=+25M]
    rv = Frame4[:3].T  # (Nt, 3)
    m_in = (u_grid >= -180.0) & (u_grid <= 25.0)
    max_boyle_deg = math.degrees(float(np.max(np.linalg.norm(rv[m_in] - rv[m_in][0], axis=-1)))) if np.any(m_in) else 0.0
    # Verify exact energy conservation under Wigner D rotation (unitarity!)
    e_unitarity = abs(float(np.sum(np.abs(H_cor21) ** 2)) - float(np.sum(np.abs(H2) ** 2) + np.sum(np.abs(H3) ** 2) + np.sum(np.abs(H4) ** 2))) / (e_l2_tot + 1e-30)

    print(
        f"  {name:20s} | tm={tm:5.1f}M (+{post_mrg:5.1f}M) | 21/21 | "
        f"1/r={ratio_1r:6.4f} dt={dt_prop:5.1f}M tail={tail_pct:5.2f}% | "
        f"asym(|22|-|2-2|)={100*amp_asym_22:5.2f}% | "
        f"E(m=+-1)={100*e_ine_21:5.2f}% E(22): {100*e_ine_22:5.1f}%->{100*e_copr_22:5.1f}% (Boyle {max_boyle_deg:4.1f}d, Uerr={e_unitarity:.1e})"
    )
    return name


def main():
    print("=" * 150)
    print("PHASE 3 GENERIC 9D PRECESSING + ECCENTRIC — LIVE GR PHYSICS & 21-MODE BOYLE FRAME AUDIT")
    print("=" * 150)
    for rdir in sorted(P3_RUNS.iterdir()):
        if rdir.is_dir():
            audit_case(rdir)


if __name__ == "__main__":
    main()
