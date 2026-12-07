#!/usr/bin/env python3
"""Gate P.3 verification: compare Frontier q1 cap-13 T=260 psi4 modes and BH tracks
against the shipped Horizon reference archive (campaign-notes/data/q1_p13L_T260.tar.xz).

Reports:
  - Time-resolved growth of |dpsi4|/|psi4|, |dphi|, |dA/A| for (2,2) at r=50 and r=100
  - Strain mismatch (flat PSD and aLIGO ZDHP M=60/100/200, SNR-30 assumption) on u in [60, 170] and [60, u_end]
  - Mode-by-mode check for (2,2), (2,0), (3,2), (4,4) at r=50
  - BH coordinate trajectory agreement
"""
import io
import re
import sys
import tarfile
import numpy as np

RAD = [50, 60, 70, 80, 90, 100]
MSUN_S = 4.925491e-6


def parse_gw_lines(lines, ridx):
    t, z = [], []
    for l in lines[1:]:
        q = l.split()
        m = re.findall(r"\(([^,]+),([^)]+)\)", l)
        if len(q) < 3 or len(m) <= ridx:
            continue
        t.append(float(q[1]))
        z.append(complex(float(m[ridx][0]), float(m[ridx][1])))
    t = np.array(t)
    z = np.array(z)
    t, idx = np.unique(t, return_index=True)
    return t, z[idx]


def load_from_tar(tar_path, mode_file, ridx):
    with tarfile.open(tar_path, "r:*") as tf:
        member = f"p13L_T260/dat/{mode_file}"
        lines = tf.extractfile(member).read().decode().splitlines()
    return parse_gw_lines(lines, ridx)


def load_from_dir(run_dir, mode_file, ridx):
    with open(f"{run_dir}/dat/{mode_file}", "r") as f:
        lines = f.read().splitlines()
    return parse_gw_lines(lines, ridx)


def psd_aligo(f):
    x = np.maximum(f, 1.0) / 245.4
    s = 1e-48 * (
        0.0152 * x**-4
        + 0.2935 * x**2.25
        + 2.7951 * x**1.5
        - 6.5080 * x**0.75
        + 17.7622
    )
    return np.where(f >= 10.0, s, 1e-40)


def ffi(psi, dt, f0):
    n = len(psi)
    f = np.fft.fftfreq(n, dt)
    ps = np.fft.fft(psi)
    den = (2 * np.pi * np.maximum(np.abs(f), f0)) ** 2
    return np.fft.ifft(-ps / den)


def tukey(n, alpha=0.2):
    w = np.ones(n)
    k = int(alpha * n / 2)
    if k > 0:
        r = 0.5 * (1 - np.cos(np.pi * np.arange(k) / k))
        w[:k] = r
        w[-k:] = r[::-1]
    return w


def mismatch(ha, hb, dt, mass=None, f_lo_phys=10.0):
    n = len(ha)
    N = 4 * n
    f = np.fft.fftfreq(N, dt)
    A = np.fft.fft(ha, N)
    B = np.fft.fft(hb, N)
    if mass is None:
        S = np.ones(N)
        band = np.ones(N, bool)
    else:
        fp = np.abs(f) / (mass * MSUN_S)
        S = psd_aligo(fp)
        band = fp >= f_lo_phys
    W = np.where(band, 1.0 / S, 0.0)
    inner = lambda X, Y: np.sum(np.conj(X) * Y * W).real
    nA, nB = np.sqrt(inner(A, A)), np.sqrt(inner(B, B))
    if nA == 0 or nB == 0:
        return np.nan
    ov = np.abs(np.fft.ifft(np.conj(A) * B * W)) * N
    return max(0.0, 1.0 - float(ov.max() / (nA * nB)))


def resample_complex(t_src, z_src, t_grid):
    A = np.interp(t_grid, t_src, np.abs(z_src))
    ph = np.interp(t_grid, t_src, np.unwrap(np.angle(z_src)))
    return A * np.exp(1j * ph)


def main():
    if len(sys.argv) < 3:
        print("Usage: compare_gate_p3.py <horizon_q1_p13L_T260.tar.xz> <frontier_run_dir>")
        sys.exit(1)
    tar_path = sys.argv[1]
    run_dir = sys.argv[2]

    print(f"Horizon ref:  {tar_path}")
    print(f"Frontier run: {run_dir}")

    # 1. Time-resolved growth for (2,2) at r=50 (ridx=0) and r=100 (ridx=5)
    for ridx in (0, 5):
        r = RAD[ridx]
        th, zh = load_from_tar(tar_path, "dgr_GW_l2_m2.dat", ridx)
        tf, zf = load_from_dir(run_dir, "dgr_GW_l2_m2.dat", ridx)
        tmax = min(th[-1], tf[-1])
        print(f"\n=== (2,2) mode at r={r} (t_horizon_end={th[-1]:.2f}, t_frontier_end={tf[-1]:.2f}, overlap<={tmax:.2f}) ===")
        uh, uf = th - r, tf - r
        if tmax - r <= 0.25:
            print(f"  (overlap tmax={tmax:.2f} <= r={r}; skipping retarded-time comparison)")
            continue
        ug = np.arange(0.0, tmax - r, 0.25)
        ah = resample_complex(uh, zh, ug)
        af = resample_complex(uf, zf, ug)
        ph_h = np.unwrap(np.angle(ah))
        ph_f = np.unwrap(np.angle(af))
        dph = ph_f - ph_h
        # Align 2pi multiple near u=60 if available
        i60 = np.argmin(np.abs(ug - 60.0))
        dph -= 2 * np.pi * np.round(dph[i60] / (2 * np.pi))
        amax = np.max(np.abs(ah))

        print("  Growth vs retarded time u = t - r (windowed max):")
        print("   u_window      max|dpsi4|/max|psi4|   max|dphi| [rad]   max|dA|/max|A|")
        for u0, u1 in [(0, 60), (60, 100), (100, 135), (135, 170), (170, tmax - r)]:
            mk = (ug >= u0) & (ug <= u1)
            if not np.any(mk):
                continue
            dpsi = np.max(np.abs(af[mk] - ah[mk])) / amax
            dp = np.max(np.abs(dph[mk]))
            dA = np.max(np.abs(np.abs(af[mk]) - np.abs(ah[mk]))) / amax
            print(f"   [{u0:5.1f},{u1:5.1f}]      {dpsi:.3e}             {dp:.3e}          {dA:.3e}")

        # Strain mismatch on [60, min(170, tmax-r)]
        u_end = min(170.0, tmax - r)
        if u_end > 80.0:
            ugm = np.arange(60.0, u_end, 0.25)
            dt = ugm[1] - ugm[0]
            ph_m = resample_complex(uh, zh, ugm)
            pf_m = resample_complex(uf, zf, ugm)
            w = tukey(len(ugm), 0.2)
            omega0 = np.median(np.abs(np.gradient(np.unwrap(np.angle(ph_m[:40])), dt)))
            f0 = max(0.8 * omega0 / (2 * np.pi), 0.005)
            hh = ffi(ph_m * w, dt, f0)
            hf = ffi(pf_m * w, dt, f0)
            mm_flat = mismatch(hh, hf, dt, None)
            mm_60 = mismatch(hh, hf, dt, 60.0)
            mm_100 = mismatch(hh, hf, dt, 100.0)
            mm_200 = mismatch(hh, hf, dt, 200.0)
            print(
                f"  Strain mismatch (u in [60,{u_end:.1f}], r={r}, FFI f0={f0:.4f}): "
                f"flat={mm_flat:.3e}  aLIGO(M=60/100/200)={mm_60:.3e} / {mm_100:.3e} / {mm_200:.3e}"
            )

    # 2. Higher modes at r=50
    print("\n=== Higher modes at r=50 (u in [60, min(170, u_end)]) ===")
    for mode in ["dgr_GW_l2_m2.dat", "dgr_GW_l2_m0.dat", "dgr_GW_l3_m2.dat", "dgr_GW_l4_m4.dat"]:
        th, zh = load_from_tar(tar_path, mode, 0)
        tf, zf = load_from_dir(run_dir, mode, 0)
        u_end = min(170.0, min(th[-1], tf[-1]) - 50.0)
        if u_end <= 65.0:
            continue
        ug = np.arange(60.0, u_end, 0.25)
        ah = resample_complex(th - 50.0, zh, ug)
        af = resample_complex(tf - 50.0, zf, ug)
        amax = np.max(np.abs(ah))
        rel = np.max(np.abs(af - ah)) / max(amax, 1e-30)
        print(f"  {mode:18s}: max|z|={amax:.3e}  max|dz|/max|z|={rel:.3e}")

    # 3. BH trajectory comparison
    try:
        with tarfile.open(tar_path, "r:*") as tf:
            bh_h = np.loadtxt(io.BytesIO(tf.extractfile("p13L_T260/dat/dgr_BHLocations.dat").read()), skiprows=1)
        bh_f = np.loadtxt(f"{run_dir}/dat/dgr_BHLocations.dat", skiprows=1)
        th_b, idx_h = np.unique(bh_h[:, 1], return_index=True)
        bh_h = bh_h[idx_h]
        tf_b, idx_f = np.unique(bh_f[:, 1], return_index=True)
        bh_f = bh_f[idx_f]
        tmax_b = min(th_b[-1], tf_b[-1])
        tg = np.arange(0.0, tmax_b, 0.5)
        print(f"\n=== BH tracks (t in [0, {tmax_b:.2f}]) ===")
        for label, cols in [("BH1", (2, 3, 4)), ("BH2", (5, 6, 7))]:
            ph = np.column_stack([np.interp(tg, th_b, bh_h[:, c]) for c in cols])
            pf = np.column_stack([np.interp(tg, tf_b, bh_f[:, c]) for c in cols])
            dr = np.linalg.norm(pf - ph, axis=1)
            print(f"  {label} max |dr| over [0,{tmax_b:.1f}]: {dr.max():.3e} (at t={tg[np.argmax(dr)]:.1f}); "
                  f"[0,100]: {dr[tg<=100].max():.3e}; [100,170]: {dr[(tg>=100)&(tg<=170)].max() if np.any((tg>=100)&(tg<=170)) else np.nan:.3e}")
    except Exception as e:
        print(f"\n=== BH tracks comparison skipped: {e} ===")


if __name__ == "__main__":
    main()
