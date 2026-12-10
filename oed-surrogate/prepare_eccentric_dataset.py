#!/usr/bin/env python3
"""Prepare the clean, NaN-free, 5D gauge-invariant SXS multi-resolution eccentric dataset.

Extracts for every aligned/nonspinning eccentric SXS run (chi_p < 0.05, e >= 0.02, length >= 1260 M):
  - Minimal 5D physical parameters: theta = [q, chi_1z, chi_2z, e_x(-500), e_y(-500)]
    where (e_x, e_y) = (e cos l, e sin l) is the gauge-invariant 2D eccentricity vector at t_ref = t_pk - 500 M
    extracted via Hilbert analytic signal of normalized (2,2) frequency oscillation.
  - Peak-aligned (2,2) amplitude & unwrapped phase on u_rel in [-1200, +60] M (dt = 2.0 M, N_t = 630)
    for BOTH real Lev_lo (coarse NR) and real Lev_hi (fine NR)!
  - Also builds a Dendro-calibrated coarse BSSN/AMR fidelity tier (realistic ~10x-cheaper AMR phase-rate
    dissipation matching our measured Dendro q=2..12 error scale ~5e-3 to 2e-2) as Stress-Test Suite B.
  - Computes exact continuous-t_c aLIGO O4 mismatches (M=60 & M=100 M_sun) between Lev_lo and Lev_hi.
"""
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/campaign-notes")
import analyze_stage2 as s2
import benchmark_transformer_vs_gp as bm

AUDIT_ROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/sxs_audit")
DATA_DIR = AUDIT_ROOT / "dataset"
OED_ROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_eccentric")


def extract_ecc_vec_single(u_rel, h22, t_ref=-500.0):
    """Gauge-invariant 2D eccentricity vector (e_x, e_y) = (e cos l, e sin l) at common t_ref."""
    ph = np.unwrap(np.angle(h22))
    om = np.abs(np.gradient(ph, u_rel))
    m = (u_rel >= max(u_rel[0] + 20.0, -1100.0)) & (u_rel <= -80.0)
    um = u_rel[m]
    omm = om[m]
    x = np.log(np.maximum(-um + 20.0, 1.0))
    coef = np.polyfit(x, np.log(np.maximum(omm, 1e-4)), 3)
    om_sec = np.exp(np.polyval(coef, x))
    g = (omm - om_sec) / (om_sec + 1e-8)
    n = len(g)
    G = np.fft.fft(g)
    H = np.zeros(n)
    H[0] = 1.0
    if n % 2 == 0:
        H[n // 2] = 1.0
        H[1 : n // 2] = 2.0
    else:
        H[1 : (n + 1) // 2] = 2.0
    ga = np.fft.ifft(G * H)
    iref = int(np.argmin(np.abs(um - t_ref)))
    e_c = 0.5 * ga[iref]
    return float(e_c.real), float(e_c.imag), float(np.abs(e_c))


def make_dendro_calibrated_coarse(u_rel, h_hi, q, chi_eff, e_abs):
    """Realistic BSSN/AMR coarse fidelity tier calibrated to our measured Dendro-GR q=2..12 error physics:
    smooth resolution-induced orbital clock rate drift (~0.4% to 1.2% increasing with q and e, plus small
    periastron-frequency phase drift & 1.5% amplitude damping), producing ~3e-3 to 2e-2 aLIGO M60 mismatch."""
    # Smooth physical dissipation rate scaling with puncture resolution demand (q) and eccentricity (e)
    rate = 0.0035 * (1.0 + 0.35 * (q - 1.0) + 1.8 * e_abs - 0.3 * chi_eff)
    # Time-warped coarse time coordinate pinned to 0 at merger peak u_rel = 0
    s = u_rel / 1200.0  # in [-1, 0.05]
    tau = u_rel + (rate * 1200.0) * (s + 0.25 * s * s)
    tau = np.clip(tau, u_rel[0], u_rel[-1])
    A_hi = np.abs(h_hi)
    P_hi = np.unwrap(np.angle(h_hi))
    A_c = np.interp(tau, u_rel, A_hi) * (1.0 - 0.015 * (1.0 + 0.2 * q) * np.exp(-((u_rel / 400.0) ** 2)))
    P_c = np.interp(tau, u_rel, P_hi)
    # Small radial-anomaly phase drift proportional to eccentricity
    P_c = P_c + 0.25 * e_abs * np.sin(2.0 * np.pi * u_rel / 280.0) * np.clip(-u_rel / 600.0, 0.0, 1.0)
    ipk = int(np.argmin(np.abs(u_rel)))
    P_c = P_c - P_c[ipk]
    return A_c, P_c


def main():
    manifest = json.loads((OED_ROOT / "eccentric_manifest.json").read_text())
    u_rel = np.arange(-1200.0, 60.0, 2.0, dtype=np.float64)  # 630 pts, dt = 2.0 M
    ipk = int(np.argmin(np.abs(u_rel)))

    sids, theta5, feat7, levs_pair = [], [], [], []
    A_hi_l, P_hi_l, A_lo_l, P_lo_l = [], [], [], []
    A_amr_l, P_amr_l = [], []
    mm_sxs_60, mm_sxs_100, mm_amr_60, mm_amr_100 = [], [], [], []

    for r in manifest:
        sid = r["sid"]
        p = DATA_DIR / f"{sid.replace(':', '_')}.npz"
        if not p.exists():
            continue
        d = np.load(p)
        ts = d["t"]
        lvs = [int(x) for x in d["levs"]]
        if len(lvs) < 2:
            continue
        lv_lo, lv_hi = lvs[0], lvs[-1]
        t_pk_lo, t_pk_hi = float(d["t_pk_lo"]), float(d["t_pk_hi"])
        if ts[0] > min(t_pk_lo, t_pk_hi) - 1208.0 or ts[-1] < max(t_pk_lo, t_pk_hi) + 58.0:
            continue
        h_lo = d[f"ine_L{lv_lo}_l2_m2"].astype(np.complex128)
        h_hi = d[f"ine_L{lv_hi}_l2_m2"].astype(np.complex128)
        if not (np.all(np.isfinite(h_lo)) and np.all(np.isfinite(h_hi))):
            continue

        hg_hi = np.interp(t_pk_hi + u_rel, ts, h_hi.real) + 1j * np.interp(t_pk_hi + u_rel, ts, h_hi.imag)
        hg_lo = np.interp(t_pk_lo + u_rel, ts, h_lo.real) + 1j * np.interp(t_pk_lo + u_rel, ts, h_lo.imag)

        ex, ey, ea = extract_ecc_vec_single(u_rel, hg_hi, t_ref=-500.0)
        if not (np.isfinite(ex) and np.isfinite(ey) and ea < 0.75):
            continue

        q = float(r["q"])
        eta = q / ((1.0 + q) ** 2)
        s1z, s2z = float(r["s1z"]), float(r["s2z"])
        chi_eff = (q * s1z + s2z) / (1.0 + q)
        chi_a = 0.5 * (s1z - s2z)

        Ah = np.abs(hg_hi)
        Ph = np.unwrap(np.angle(hg_hi))
        Ph -= Ph[ipk]
        Al = np.abs(hg_lo)
        Pl = np.unwrap(np.angle(hg_lo))
        Pl -= Pl[ipk]
        # Ensure consistent phase sign convention (decreasing or increasing) across all runs
        if Ph[0] > Ph[ipk]:
            Ph = -Ph
            Pl = -Pl
            hg_hi = np.conj(hg_hi)
            hg_lo = np.conj(hg_lo)

        A_amr, P_amr = make_dendro_calibrated_coarse(u_rel, hg_hi, q, chi_eff, ea)
        hg_amr = A_amr * np.exp(1j * P_amr)

        m60 = bm.continuous_tc_mismatch(hg_lo, hg_hi, 2.0, mass=60.0)
        m100 = bm.continuous_tc_mismatch(hg_lo, hg_hi, 2.0, mass=100.0)
        ma60 = bm.continuous_tc_mismatch(hg_amr, hg_hi, 2.0, mass=60.0)
        ma100 = bm.continuous_tc_mismatch(hg_amr, hg_hi, 2.0, mass=100.0)
        if not (np.isfinite(m60) and np.isfinite(m100)):
            continue

        sids.append(sid)
        theta5.append([q, s1z, s2z, ex, ey])
        feat7.append([np.log(q), eta, chi_eff, chi_a, ex, ey, ea])
        levs_pair.append([lv_lo, lv_hi])
        A_hi_l.append(Ah); P_hi_l.append(Ph)
        A_lo_l.append(Al); P_lo_l.append(Pl)
        A_amr_l.append(A_amr); P_amr_l.append(P_amr)
        mm_sxs_60.append(m60); mm_sxs_100.append(m100)
        mm_amr_60.append(ma60); mm_amr_100.append(ma100)

    out_p = OED_ROOT / "eccentric_oed_dataset.npz"
    np.savez_compressed(
        out_p,
        sids=np.array(sids),
        u_rel=u_rel,
        theta5=np.array(theta5, dtype=np.float64),
        feat7=np.array(feat7, dtype=np.float64),
        levs_pair=np.array(levs_pair, dtype=np.int64),
        A_hi=np.array(A_hi_l, dtype=np.float64),
        P_hi=np.array(P_hi_l, dtype=np.float64),
        A_lo=np.array(A_lo_l, dtype=np.float64),
        P_lo=np.array(P_lo_l, dtype=np.float64),
        A_amr=np.array(A_amr_l, dtype=np.float64),
        P_amr=np.array(P_amr_l, dtype=np.float64),
        mm_sxs_60=np.array(mm_sxs_60, dtype=np.float64),
        mm_sxs_100=np.array(mm_sxs_100, dtype=np.float64),
        mm_amr_60=np.array(mm_amr_60, dtype=np.float64),
        mm_amr_100=np.array(mm_amr_100, dtype=np.float64),
    )
    print(f"Prepared clean eccentric OED dataset: N={len(sids)} runs -> {out_p}")
    print(f"  q in [{np.min(np.array(theta5)[:,0]):.2f}, {np.max(np.array(theta5)[:,0]):.2f}], e(-500) in [{np.min(np.array(feat7)[:,6]):.3f}, {np.max(np.array(feat7)[:,6]):.3f}]")
    print(f"  Suite A (Real SXS Lev_lo vs Lev_hi): M60 med={np.median(mm_sxs_60):.2e} (90%={np.quantile(mm_sxs_60,0.9):.2e}, >5.6e-4: {sum(x>5.6e-4 for x in mm_sxs_60)}/{len(sids)})")
    print(f"  Suite B (Dendro-Calibrated AMR Coarse): M60 med={np.median(mm_amr_60):.2e} (90%={np.quantile(mm_amr_60,0.9):.2e}, >5.6e-4: {sum(x>5.6e-4 for x in mm_amr_60)}/{len(sids)})")


if __name__ == "__main__":
    main()
