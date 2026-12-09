#!/usr/bin/env python3
"""Stage 2 Gate H1 / H2 / H3 & Aligned-Spin Clock Analysis Suite.

Evaluates all completed runs under:
  /lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/stage2/runs/
plus the shipped q=1.00 Horizon archives in campaign-notes/data/.

Tests:
  - Inventory & orbital eccentricity check from dgr_BHLocations.dat
  - Gate H1: in-sample & out-of-sample clock-corrected mismatch in FFI strain (flat + aLIGO ZDHP M=60/100/200)
    for (2,2) and higher modes (3,3), (4,4), (2,1), (3,2), plus direct time-warped (2,0), at r=50 and r->inf (areal+tortoise).
    Maps failure boundary vs dx_1 / m_1.
  - Gate H2: smoothness of Legendre clock coefficients vs q and chi_z; GP (RBF + Matern-5/2, pure NumPy LML)
    trained on <=4 fine anchors predicting held-out clock coefficients (z-scores) and held-out waveform mismatch.
  - Gate H3: frozen-mesh central-difference parameter derivatives d(lnA)/dq, d(phi)/dq, dh/dq around q=2.00
    (q=1.98, 2.00, 2.02) comparing raw coarse, clock-corrected coarse (with GP dtau/dq), and fine.
  - Spin question: does one (2,2) clock suffice across all active modes at q=2.0, chi_z in {-0.4, 0.0, +0.4, +0.6}?
"""
import argparse
import os
import re
import tarfile
from pathlib import Path
import numpy as np

REPO = Path("/ccs/home/srvenkat/Dendro-GR")
DATA_DIR = REPO / "campaign-notes/data"
S2_RUNS = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/stage2/runs")
RAD = np.array([50.0, 60.0, 70.0, 80.0, 90.0, 100.0])
MSUN_S = 4.925491e-6
MASSES = [60.0, 100.0, 200.0]

HORIZON_Q1 = {
    "q1p00_L13_13": ("q1_p13L_T260.tar.xz", "p13L_T260"),
    "q1p00_L14_14": ("q1_p14N_T230.tar.xz", "p14N_T230"),
    "q1p00_L15_15": ("q1_p15L_T230.tar.xz", "p15L_T230"),
}


def _parse_gw_lines(lines, ridx, areal=False):
    t, z = [], []
    for line in lines[1:]:
        q = line.split()
        mm = re.findall(r"\(([^,]+),([^)]+)\)", line)
        if len(q) < 3 or len(mm) <= ridx:
            continue
        t.append(float(q[1]))
        z.append(complex(float(mm[ridx][0]), float(mm[ridx][1])))
    t = np.array(t)
    z = np.array(z)
    # Keep LAST occurrence of any duplicate timestamp (from clean checkpoint resume,
    # discarding any stale pre-crash rows from an aborted earlier job).
    _, rev_idx = np.unique(t[::-1], return_index=True)
    idx = (len(t) - 1 - rev_idx)
    order = np.argsort(t[idx])
    idx = idx[order]
    t, z = t[idx], z[idx]
    r = RAD[ridx]
    if areal:
        M = 1.0
        ra = r * (1.0 + M / (2.0 * r)) ** 2
        rs = ra + 2.0 * M * np.log(ra / (2.0 * M) - 1.0)
        return t - rs, z, ra
    return t - r, z, r


def case_exists(name, allow_horizon=False):
    if (S2_RUNS / name / "dat/dgr_GW_l2_m2.dat").exists():
        return True
    if allow_horizon and name in HORIZON_Q1:
        return (DATA_DIR / HORIZON_Q1[name][0]).exists()
    return False


def case_done(name, allow_horizon=False):
    if (S2_RUNS / name / "DONE").exists():
        return True
    if (S2_RUNS / name / "dat/dgr_GW_l2_m2.dat").exists():
        return False
    if allow_horizon and name in HORIZON_Q1:
        return True
    return False


def estimate_eccentricity(name):
    """Estimate orbital eccentricity from BH coordinate separation r(t) over t in [40, min(t_end, 200)]."""
    p = S2_RUNS / name / "dat/dgr_BHLocations.dat"
    if not p.exists():
        return np.nan
    try:
        arr = np.loadtxt(p.read_text().splitlines()[1:])
        if arr.ndim < 2 or len(arr) < 20:
            return np.nan
        t_raw = arr[:, 1]
        _, rev_idx = np.unique(t_raw[::-1], return_index=True)
        idx = len(t_raw) - 1 - rev_idx
        idx = idx[np.argsort(t_raw[idx])]
        arr = arr[idx]
        t = arr[:, 1]
        r = np.linalg.norm(arr[:, 2:5] - arr[:, 5:8], axis=1)
        m = (t >= 40.0) & (t <= min(t[-1], 200.0)) & (r > 2.0)
        if np.sum(m) < 20:
            return np.nan
        tm, rm = t[m], r[m]
        # Fit smooth quadratic secular inspiral trend to r(t) and measure fractional oscillation
        coef = np.polyfit(tm, rm, 2)
        trend = np.polyval(coef, tm)
        rel_osc = (rm - trend) / np.maximum(trend, 1e-12)
        return float(0.5 * (np.max(rel_osc) - np.min(rel_osc)))
    except Exception:
        return np.nan


def load_mode(name, l, m, ridx=0, areal=False):
    path = S2_RUNS / name / f"dat/dgr_GW_l{l}_m{m}.dat"
    if path.exists():
        lines = path.read_text().splitlines()
        return _parse_gw_lines(lines, ridx, areal=areal)
    if name in HORIZON_Q1:
        tf_name, pfx = HORIZON_Q1[name]
        with tarfile.open(DATA_DIR / tf_name, "r:*") as tf:
            lines = tf.extractfile(f"{pfx}/dat/dgr_GW_l{l}_m{m}.dat").read().decode().splitlines()
        return _parse_gw_lines(lines, ridx, areal=areal)
    raise FileNotFoundError(path)


def load_bh_sep(name):
    if name in HORIZON_Q1:
        tf_name, pfx = HORIZON_Q1[name]
        with tarfile.open(DATA_DIR / tf_name, "r:*") as tf:
            txt = tf.extractfile(f"{pfx}/dat/dgr_BHLocations.dat").read().decode().splitlines()
    else:
        txt = (S2_RUNS / name / "dat/dgr_BHLocations.dat").read_text().splitlines()
    arr = np.loadtxt(txt[1:])
    t_raw = arr[:, 1]
    _, rev_idx = np.unique(t_raw[::-1], return_index=True)
    idx = len(t_raw) - 1 - rev_idx
    idx = idx[np.argsort(t_raw[idx])]
    arr = arr[idx]
    t = arr[:, 1]
    dr = np.linalg.norm(arr[:, 2:5] - arr[:, 5:8], axis=1)
    return t, dr


def resample_ap(u, z, ug):
    A = np.interp(ug, u, np.abs(z))
    ph = np.interp(ug, u, np.unwrap(np.angle(z)))
    return A * np.exp(1j * ph)


def tukey(n, alpha=0.2):
    w = np.ones(n)
    k = int(alpha * n / 2)
    if k > 0:
        r = 0.5 * (1.0 - np.cos(np.pi * np.arange(k) / k))
        w[:k] = r
        w[-k:] = r[::-1]
    return w


def ffi(psi, dt, f0):
    n = len(psi)
    f = np.fft.fftfreq(n, dt)
    ps = np.fft.fft(psi)
    den = (2.0 * np.pi * np.maximum(np.abs(f), f0)) ** 2
    return np.fft.ifft(-ps / den)


def to_strain(psi, dt, f0):
    return ffi(psi, dt, f0) * tukey(len(psi), 0.2)


def psd_aligo(f):
    x = np.maximum(f, 1.0) / 245.4
    s = 1e-48 * (
        0.0152 * x ** -4
        + 0.2935 * x ** 2.25
        + 2.7951 * x ** 1.5
        - 6.5080 * x ** 0.75
        + 17.7622
    )
    return np.where(f >= 10.0, s, 1e-40)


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


def get_f0_22(psi22, dt):
    ph = np.unwrap(np.angle(psi22))
    k = min(20, len(ph) - 1)
    f_init = abs((ph[k] - ph[0]) / (k * dt)) / (2.0 * np.pi)
    return 0.8 * f_init


def extrapolate_1_over_r(name, l, m, r_indices, ug, deg=1):
    n = len(ug)
    series, Rs = [], []
    for ridx in r_indices:
        u, z, ra = load_mode(name, l, m, ridx, areal=True)
        series.append(resample_ap(u, z, ug))
        Rs.append(ra)
    Rs = np.array(Rs)
    ph = np.array([np.unwrap(np.angle(s)) for s in series])
    for i in range(len(series)):
        ph[i] -= 2.0 * np.pi * np.round((ph[i][n // 2] - ph[-1][n // 2]) / (2.0 * np.pi))
    la = np.array([np.log(np.abs(s) * Rs[i] + 1e-300) for i, s in enumerate(series)])
    V = np.vander(1.0 / Rs, N=deg + 1, increasing=True)
    pinv = np.linalg.pinv(V)[0]
    return np.exp(pinv @ la) * np.exp(1j * (pinv @ ph))


def least_squares(f, p0, iters=80):
    p = np.array(p0, float)
    r = f(p)
    lam = 1e-3
    for _ in range(iters):
        J = np.empty((len(r), len(p)))
        for j in range(len(p)):
            q = p.copy()
            h = 1e-6 * max(1.0, abs(q[j]))
            q[j] += h
            J[:, j] = (f(q) - r) / h
        g = J.T @ r
        H = J.T @ J
        for _ in range(14):
            try:
                dp = np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-12), -g)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            rn = f(p + dp)
            if rn @ rn < r @ r:
                p, r, lam = p + dp, rn, max(lam / 3.0, 1e-12)
                break
            lam *= 4.0
        else:
            break
    return p


def legendre_basis(x, deg):
    """Evaluate Legendre polynomials P_0(x)..P_deg(x) for x in [-1, 1]."""
    B = np.empty((deg + 1, len(x)))
    B[0] = 1.0
    if deg >= 1:
        B[1] = x
    for k in range(2, deg + 1):
        B[k] = ((2 * k - 1) * x * B[k - 1] - (k - 1) * B[k - 2]) / k
    return B


def fit_clock_leg(uc, zc, ug, zfg, deg=3, amp_weight=0.1):
    """Fit direct coordinate-time warp tau(u) = u + sum_{k=0..deg} c_k * P_k(x), x in [-1, 1]
    such that psi_model(u) = psi_c(tau(u)) = A_c(tau(u)) * exp(i * phi_c(tau(u))).
    Aligns the integer 2*pi branch at u0 (identical t=0 initial data) so c0..c_deg are
    uniquely pinned even during gentle inspiral (no sloppy null direction).
    Warm-starts degree-by-degree from d=1..deg with a soft monotonicity barrier (dtau/du >= 0.1)."""
    u0, u1 = ug[0], ug[-1]
    x = 2.0 * (ug - u0) / (u1 - u0) - 1.0
    Ac = np.abs(zc)
    pc = np.unwrap(np.angle(zc))
    Afg = np.abs(zfg)
    pfg = np.unwrap(np.angle(zfg))
    # Align integer 2*pi branch at u0
    pc0 = np.interp(u0, uc, pc)
    pc = pc - 2.0 * np.pi * np.round((pc0 - pfg[0]) / (2.0 * np.pi))

    c_prev = None
    for d in range(1, deg + 1):
        B = legendre_basis(x, d)
        def resid(c):
            tau = ug + c @ B
            dtau = np.gradient(tau, ug)
            mono_pen = 50.0 * np.maximum(0.1 - dtau, 0.0)
            ph = np.interp(tau, uc, pc)
            A = np.interp(tau, uc, Ac)
            dp = ph - pfg
            return np.concatenate([dp, amp_weight * (np.log(A + 1e-300) - np.log(Afg + 1e-300)), mono_pen])
        c0 = np.zeros(d + 1)
        if c_prev is not None:
            c0[: len(c_prev)] = c_prev
        c_prev = least_squares(resid, c0)

    B = legendre_basis(x, deg)
    tau = ug + c_prev @ B
    zm = apply_clock(uc, zc, ug, tau, m_is_zero=False)
    return c_prev, tau, zm


def apply_clock(uc, zc, ug, tau, m_is_zero=False):
    if m_is_zero:
        # Stage 1 finding: for non-oscillatory m=0 modes, warp Re/Im directly in time!
        return np.interp(tau, uc, zc.real) + 1j * np.interp(tau, uc, zc.imag)
    Ac = np.abs(zc)
    pc = np.unwrap(np.angle(zc))
    return np.interp(tau, uc, Ac) * np.exp(1j * np.interp(tau, uc, pc))


def gp_fit_predict(X_tr, y_tr, X_te, noise_floor=1e-6):
    """Pure-NumPy GP with Matern-5/2 kernel + LML grid/coordinate optimization.
    Returns (mean, std) at X_te."""
    X_tr = np.atleast_2d(X_tr)
    X_te = np.atleast_2d(X_te)
    if X_tr.shape[0] == 1 and X_tr.shape[1] > 1:
        X_tr = X_tr.T
    if X_te.shape[0] == 1 and X_te.shape[1] != X_tr.shape[1]:
        X_te = X_te.T
    mu_y = np.mean(y_tr)
    sd_y = max(np.std(y_tr), 1e-12)
    yn = (y_tr - mu_y) / sd_y
    xm = np.mean(X_tr, axis=0)
    xs = np.maximum(np.std(X_tr, axis=0), 1e-12)
    Z_tr = (X_tr - xm) / xs
    Z_te = (X_te - xm) / xs

    def matern52(A, B, ell, sf2):
        d2 = np.sum((A[:, None, :] - B[None, :, :]) ** 2, axis=-1) / (ell ** 2)
        r = np.sqrt(np.maximum(d2, 0.0))
        s5 = np.sqrt(5.0) * r
        return sf2 * (1.0 + s5 + (5.0 / 3.0) * d2) * np.exp(-s5)

    best_lml = -1e30
    best_hp = (1.5, 1.0, 1e-4)
    for ell in np.geomspace(0.3, 10.0, 20):
        for sn2 in [noise_floor, 1e-5, 1e-4, 1e-3, 1e-2]:
            K = matern52(Z_tr, Z_tr, ell, 1.0) + sn2 * np.eye(len(Z_tr))
            try:
                L = np.linalg.cholesky(K)
            except np.linalg.LinAlgError:
                continue
            alpha = np.linalg.solve(L.T, np.linalg.solve(L, yn))
            sf2 = max(float(yn @ alpha) / len(yn), 1e-8)
            logdet = 2.0 * np.sum(np.log(np.diag(L))) + len(yn) * np.log(sf2)
            lml = -0.5 * (len(yn) + logdet + len(yn) * np.log(2 * np.pi))
            if lml > best_lml:
                best_lml = lml
                best_hp = (ell, sf2, sn2 * sf2)

    ell, sf2, sn2 = best_hp
    K = matern52(Z_tr, Z_tr, ell, sf2) + sn2 * np.eye(len(Z_tr))
    L = np.linalg.cholesky(K)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, yn))
    K_s = matern52(Z_tr, Z_te, ell, sf2)
    mu_n = K_s.T @ alpha
    v = np.linalg.solve(L, K_s)
    var_n = np.maximum(sf2 - np.sum(v * v, axis=0), 1e-12)
    return mu_y + sd_y * mu_n, sd_y * np.sqrt(var_n)


def check_inventory():
    print("=" * 105)
    print("STAGE 2 INVENTORY & HEALTH CHECK")
    print("=" * 105)
    all_cases = sorted([p.name for p in S2_RUNS.iterdir() if p.is_dir()]) if S2_RUNS.exists() else []
    for name in all_cases:
        if not case_exists(name):
            print(f"  {name:24s}: NO DATA YET")
            continue
        u, z, _ = load_mode(name, 2, 2, ridx=0)
        t_end = u[-1] + 50.0
        mk_post = u >= 60.0
        if np.any(mk_post):
            zp = z[mk_post]
            up = u[mk_post]
            ip = int(np.argmax(np.abs(zp)))
            u_pk, z_pk = up[ip], abs(zp[ip])
        else:
            ip = int(np.argmax(np.abs(z)))
            u_pk, z_pk = u[ip], abs(z[ip])
        ecc = estimate_eccentricity(name)
        done_str = "DONE" if case_done(name) else "RUNNING"
        print(f"  {name:24s}: [{done_str:7s}] t_end={t_end:6.2f}  u50_end={u[-1]:6.2f}  u_pk(>60)={u_pk:6.2f}  max|psi4|={z_pk:.3e}  e~{ecc:.4f}")


def eval_pair_h1(label, coarse, fine, q, lev_small, modes=((2, 2), (3, 3), (4, 4), (2, 1), (3, 2), (2, 0)), u0=60.0, dt=0.25):
    if not (case_exists(coarse) and case_exists(fine)):
        return None
    uc, zc, _ = load_mode(coarse, 2, 2, 0)
    uf, zf, _ = load_mode(fine, 2, 2, 0)
    # Find physical merger peak ONLY after junk radiation (u >= 80) and only if true merger amplitude (>2e-4)
    mk_post = uf >= max(u0, 80.0)
    if np.any(mk_post):
        ip = int(np.argmax(np.abs(zf[mk_post])))
        u_pk = uf[mk_post][ip]
        z_pk = abs(zf[mk_post][ip])
    else:
        u_pk, z_pk = uf[-1], 0.0
    is_merged = (z_pk > 2.0e-4) and (u_pk < uf[-1] - 30.0)
    u1 = min(uf[-1] - 1.0, uc[-1] - 1.0, u_pk + 25.0 if is_merged else uf[-1] - 1.0)
    if u1 <= u0 + 35.0:
        print(f"  [SKIP] {label}: overlap u1={u1:.1f} too short")
        return None
    ug = np.arange(u0, u1, dt)
    zfg = resample_ap(uf, zf, ug)
    zc0 = resample_ap(uc, zc, ug)
    f0_22 = get_f0_22(zfg, dt)

    c_leg, tau, zm = fit_clock_leg(uc, zc, ug, zfg, deg=3)
    m1 = 1.0 / (1.0 + q)
    dx1_m1 = (800.0 / (2 ** lev_small * 6.0)) / m1
    rate = np.gradient(tau, ug)
    print(f"\n--- H1 {label} ({coarse} -> {fine}): q={q:g}, dx1/m1={dx1_m1:.4f}, r=50, u in [{u0:.0f},{u1:.1f}] (u_pk={u_pk:.1f}), dtau/du in [{rate.min():.3f},{rate.max():.3f}] ---")
    print(f"    Legendre coeffs c0..c3: {np.round(c_leg, 5)}")

    res_modes = {}
    for l, m in modes:
        try:
            ucm, zcm_full, _ = load_mode(coarse, l, m, 0)
            ufm, zfm_full, _ = load_mode(fine, l, m, 0)
        except Exception:
            continue
        zfm_g = resample_ap(ufm, zfm_full, ug)
        if np.max(np.abs(zfm_g)) < 1e-2 * np.max(np.abs(zfg)):
            continue  # symmetry-vanishing or negligible mode (<1% of (2,2))
        zcm_0 = resample_ap(ucm, zcm_full, ug)
        zcm_k = apply_clock(ucm, zcm_full, ug, tau, m_is_zero=(m == 0))
        if m == 0:
            mm0 = mismatch(zfm_g, zcm_0, dt)
            mmk = mismatch(zfm_g, zcm_k, dt)
            print(f"    ({l},{m}) [m=0 direct warp, psi4]: raw {mm0:.2e} -> clk {mmk:.2e}  (amp/A22={np.max(np.abs(zfm_g))/np.max(np.abs(zfg)):.3f})")
            res_modes[(l, m)] = (mm0, mmk)
        else:
            f0_lm = max(0.5, abs(m) / 2.0) * f0_22
            hfg = to_strain(zfm_g, dt, f0_lm)
            hc0 = to_strain(zcm_0, dt, f0_lm)
            hck = to_strain(zcm_k, dt, f0_lm)
            mm0_f = mismatch(hfg, hc0, dt)
            mmk_f = mismatch(hfg, hck, dt)
            mmk_60 = mismatch(hfg, hck, dt, 60.0)
            mmk_100 = mismatch(hfg, hck, dt, 100.0)
            mmk_200 = mismatch(hfg, hck, dt, 200.0)
            print(f"    ({l},{m}) [strain, amp/A22={np.max(np.abs(zfm_g))/np.max(np.abs(zfg)):.3f}]: raw flat {mm0_f:.2e} -> clk flat {mmk_f:.2e} | aLIGO M60/100/200 = {mmk_60:.2e}/{mmk_100:.2e}/{mmk_200:.2e}")
            res_modes[(l, m)] = (mm0_f, mmk_f, mmk_100)
    # Also check r -> inf (1/r areal+tortoise over r in [60..100]) for (2,2) if overlap allows
    u_inf_end = min(load_mode(coarse, 2, 2, 5, areal=True)[0][-1], load_mode(fine, 2, 2, 5, areal=True)[0][-1]) - 1.0
    if u_inf_end > u0 + 40.0:
        ug_inf = np.arange(u0, min(u1, u_inf_end), dt)
        zc_inf = extrapolate_1_over_r(coarse, 2, 2, [1, 2, 3, 4, 5], ug_inf, deg=1)
        zf_inf = extrapolate_1_over_r(fine, 2, 2, [1, 2, 3, 4, 5], ug_inf, deg=1)
        _, tau_inf, zm_inf = fit_clock_leg(ug_inf, zc_inf, ug_inf, zf_inf, deg=3)
        f0_inf = get_f0_22(zf_inf, dt)
        hfi, hci, hmi = to_strain(zf_inf, dt, f0_inf), to_strain(zc_inf, dt, f0_inf), to_strain(zm_inf, dt, f0_inf)
        print(f"    (2,2) [r->inf 60..100, u in [{u0:.0f},{ug_inf[-1]:.1f}]]: raw flat {mismatch(hfi, hci, dt):.2e} -> clk flat {mismatch(hfi, hmi, dt):.2e} | aLIGO M100 {mismatch(hfi, hmi, dt, 100.0):.2e}")
    return {"label": label, "q": q, "dx1_m1": dx1_m1, "u0": u0, "u1": u1, "c_leg": c_leg, "tau": tau, "modes": res_modes, "coarse": coarse, "fine": fine}


def eval_gate_h2_gp(family_name, items, anchor_indices, deg=3, dt=0.25):
    """Fit GP on <=4 fine anchors + compare against Section 3.5 baselines (const-rate clock, fine-only GP)."""
    if len(items) < 4:
        return
    print(f"\n{'='*105}")
    print(f"GATE H2 GP TEST + BASELINES: {family_name} (anchors={len(anchor_indices)} of {len(items)} points)")
    print(f"{'='*105}")
    u0 = 60.0
    u1 = min(it["u1"] for it in items)
    ug = np.arange(u0, u1, dt)
    x = 2.0 * (ug - u0) / (u1 - u0) - 1.0
    B3 = legendre_basis(x, deg)
    B1 = legendre_basis(x, 1)

    xs_param, C3_true, C1_true = [], [], []
    F_logA, F_phi = [], []
    for it in items:
        uc, zc, _ = load_mode(it["coarse"], 2, 2, 0)
        uf, zf, _ = load_mode(it["fine"], 2, 2, 0)
        zfg = resample_ap(uf, zf, ug)
        c3, _, _ = fit_clock_leg(uc, zc, ug, zfg, deg=deg)
        c1, _, _ = fit_clock_leg(uc, zc, ug, zfg, deg=1)
        xs_param.append(it["param"])
        C3_true.append(c3)
        C1_true.append(c1)
        F_logA.append(np.log(np.abs(zfg) + 1e-300))
        ph = np.unwrap(np.angle(zfg))
        F_phi.append(ph - ph[0])
    xs_param = np.array(xs_param)
    C3_true = np.array(C3_true)
    C1_true = np.array(C1_true)
    F_logA = np.array(F_logA)
    F_phi = np.array(F_phi)

    tr = np.array(anchor_indices, dtype=int)
    te = np.array([i for i in range(len(items)) if i not in anchor_indices], dtype=int)
    print(f"  Common window r=50, u in [{u0:.0f}, {u1:.1f}]")
    print(f"  Anchors:  {[items[i]['label'] for i in tr]}")
    print(f"  Held-out: {[items[i]['label'] for i in te]}")
    for idx_all, it in enumerate(items):
        tag_role = "ANCHOR" if idx_all in anchor_indices else "TEST  "
        print(f"    [{tag_role}] param={it['param']:+.3f}  c0..c3={np.round(C3_true[idx_all], 5)}")

    # 1) Cubic Legendre clock + GP
    C3_pred = np.zeros((len(te), deg + 1))
    C3_std = np.zeros((len(te), deg + 1))
    for k in range(deg + 1):
        C3_pred[:, k], C3_std[:, k] = gp_fit_predict(xs_param[tr, None], C3_true[tr, k], xs_param[te, None])

    # 2) Constant-rate (linear) clock + GP baseline
    C1_pred = np.zeros((len(te), 2))
    for k in range(2):
        C1_pred[:, k], _ = gp_fit_predict(xs_param[tr, None], C1_true[tr, k], xs_param[te, None])

    # 3) Fine-only GP baseline (interpolate fine logA & phi directly on anchors, zero coarse info)
    n_t = len(ug)
    fonly_logA = np.zeros((len(te), n_t))
    fonly_phi = np.zeros((len(te), n_t))
    # Project fine logA, phi onto top-K SVD modes across anchors (or point-wise GP on subsampled grid)
    sub = np.linspace(0, n_t - 1, 40, dtype=int)
    for j_idx, t_i in enumerate(sub):
        pass
    # Pointwise GP on 40 knots then cubic/linear interp in time
    la_sub = np.zeros((len(te), len(sub)))
    ph_sub = np.zeros((len(te), len(sub)))
    for j_idx, t_i in enumerate(sub):
        la_sub[:, j_idx], _ = gp_fit_predict(xs_param[tr, None], F_logA[tr, t_i], xs_param[te, None])
        ph_sub[:, j_idx], _ = gp_fit_predict(xs_param[tr, None], F_phi[tr, t_i], xs_param[te, None])
    for idx_loc in range(len(te)):
        fonly_logA[idx_loc] = np.interp(ug, ug[sub], la_sub[idx_loc])
        fonly_phi[idx_loc] = np.interp(ug, ug[sub], ph_sub[idx_loc])

    for idx_loc, i in enumerate(te):
        it = items[i]
        z_scores = (C3_pred[idx_loc] - C3_true[i]) / np.maximum(C3_std[idx_loc], 1e-12)
        tau3 = ug + C3_pred[idx_loc] @ B3
        tau1 = ug + C1_pred[idx_loc] @ B1
        uc, zc, _ = load_mode(it["coarse"], 2, 2, 0)
        uf, zf, _ = load_mode(it["fine"], 2, 2, 0)
        zfg = resample_ap(uf, zf, ug)
        zc0 = resample_ap(uc, zc, ug)
        z_p3 = apply_clock(uc, zc, ug, tau3)
        z_p1 = apply_clock(uc, zc, ug, tau1)
        z_fo = np.exp(fonly_logA[idx_loc]) * np.exp(1j * fonly_phi[idx_loc])
        f0 = get_f0_22(zfg, dt)
        hfg = to_strain(zfg, dt, f0)
        hc0 = to_strain(zc0, dt, f0)
        hp3 = to_strain(z_p3, dt, f0)
        hp1 = to_strain(z_p1, dt, f0)
        hfo = to_strain(z_fo, dt, f0)
        print(f"  HELD-OUT {it['label']:18s}:")
        print(f"    Raw coarse        : flat {mismatch(hfg, hc0, dt):.2e} | aLIGO M100 {mismatch(hfg, hc0, dt, 100.0):.2e}")
        print(f"    Fine-only GP      : flat {mismatch(hfg, hfo, dt):.2e} | aLIGO M100 {mismatch(hfg, hfo, dt, 100.0):.2e}")
        print(f"    Const-rate Clk+GP : flat {mismatch(hfg, hp1, dt):.2e} | aLIGO M100 {mismatch(hfg, hp1, dt, 100.0):.2e}")
        print(f"    Cubic Leg Clk+GP  : flat {mismatch(hfg, hp3, dt):.2e} | aLIGO M60/100/200 {mismatch(hfg, hp3, dt, 60.0):.2e}/{mismatch(hfg, hp3, dt, 100.0):.2e}/{mismatch(hfg, hp3, dt, 200.0):.2e} | max|z|={np.max(np.abs(z_scores)):.2f}")


def eval_gate_h3(dt=0.25):
    """Gate H3: frozen-mesh FD derivative d/dq around q=2.00 (q=1.98, 2.00, 2.02)."""
    needed = ["q2p00_L14_13", "q1p98_L14_13_rep", "q2p02_L14_13_rep",
              "q2p00_L15_14", "q1p98_L15_14_rep", "q2p02_L15_14_rep"]
    if not all(case_exists(c) for c in needed):
        print("\n[Gate H3] Waiting for frozen-mesh replay runs to complete...")
        return
    print(f"\n{'='*95}")
    print("GATE H3: FROZEN-MESH PARAMETER DERIVATIVES d/dq AT q=2.00 (dq=0.02, L0=(14,13) vs L1=(15,14))")
    print(f"{'='*95}")
    dq = 0.02
    u0 = 60.0
    # Common window across all 6 runs
    u_ends = [load_mode(c, 2, 2, 0)[0][-1] for c in needed]
    u1 = min(min(u_ends) - 1.0, 175.0)
    ug = np.arange(u0, u1, dt)

    def load_ap(c):
        u, z, _ = load_mode(c, 2, 2, 0)
        zg = resample_ap(u, z, ug)
        return u, z, zg, np.abs(zg), np.unwrap(np.angle(zg))

    u_c0, z_c0, zc0, Ac0, pc0 = load_ap("q2p00_L14_13")
    u_cm, z_cm, zcm, Acm, pcm = load_ap("q1p98_L14_13_rep")
    u_cp, z_cp, zcp, Acp, pcp = load_ap("q2p02_L14_13_rep")
    _, _, zf0, Af0, pf0 = load_ap("q2p00_L15_14")
    _, _, zfm, Afm, pfm = load_ap("q1p98_L15_14_rep")
    _, _, zfp, Afp, pfp = load_ap("q2p02_L15_14_rep")

    # Fine central FD derivatives (reference)
    dlnA_f = (np.log(Afp) - np.log(Afm)) / (2 * dq)
    dphi_f = (pfp - pfm) / (2 * dq)
    dphi_f -= dphi_f[0]

    # Raw coarse central FD derivatives
    dlnA_c = (np.log(Acp) - np.log(Acm)) / (2 * dq)
    dphi_c = (pcp - pcm) / (2 * dq)
    dphi_c -= dphi_c[0]

    # Clock-corrected coarse derivatives (1) with fixed fiducial clock tau(q0), (2) with per-point clocks tau(q+-dq)
    _, tau0, _ = fit_clock_leg(u_c0, z_c0, ug, zf0, deg=3)
    _, taum, _ = fit_clock_leg(u_cm, z_cm, ug, zfm, deg=3)
    _, taup, _ = fit_clock_leg(u_cp, z_cp, ug, zfp, deg=3)

    zm_fix = apply_clock(u_cm, z_cm, ug, tau0)
    zp_fix = apply_clock(u_cp, z_cp, ug, tau0)
    dlnA_fix = (np.log(np.abs(zp_fix)) - np.log(np.abs(zm_fix))) / (2 * dq)
    dphi_fix = (np.unwrap(np.angle(zp_fix)) - np.unwrap(np.angle(zm_fix))) / (2 * dq)
    dphi_fix -= dphi_fix[0]

    zm_var = apply_clock(u_cm, z_cm, ug, taum)
    zp_var = apply_clock(u_cp, z_cp, ug, taup)
    dlnA_var = (np.log(np.abs(zp_var)) - np.log(np.abs(zm_var))) / (2 * dq)
    dphi_var = (np.unwrap(np.angle(zp_var)) - np.unwrap(np.angle(zm_var))) / (2 * dq)
    dphi_var -= dphi_var[0]

    rel = lambda a, b: float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))
    print(f"  Window r=50, u in [{u0:.0f}, {u1:.1f}] (psi4_22 central FD, dq={dq}):")
    print(f"    Raw coarse L0 vs fine L1:          rel L2 err dphi/dq = {rel(dphi_c, dphi_f):.3e},  dlnA/dq = {rel(dlnA_c, dlnA_f):.3e}")
    print(f"    Clock-corr (fixed tau(q0)) vs L1:  rel L2 err dphi/dq = {rel(dphi_fix, dphi_f):.3e},  dlnA/dq = {rel(dlnA_fix, dlnA_f):.3e}")
    print(f"    Clock-corr (varying tau(q)) vs L1: rel L2 err dphi/dq = {rel(dphi_var, dphi_f):.3e},  dlnA/dq = {rel(dlnA_var, dlnA_f):.3e}")


def main():
    check_inventory()

    # Family 1: q in [1.0, 2.0] uniform (13,13) -> (15,15) and (14,14) -> (15,15)
    print(f"\n{'='*95}\nGATE H1: UNIFORM LADDER q in [1.0, 2.0] (13,13)/(14,14) -> (15,15)\n{'='*95}")
    fam1_c, fam1_m = [], []
    for tag, q in [("q1p00", 1.0), ("q1p25", 1.25), ("q1p50", 1.5), ("q2p00", 2.0)]:
        r0 = eval_pair_h1(f"{tag}_13->15", f"{tag}_L13_13", f"{tag}_L15_15", q, 13)
        if r0:
            r0["param"] = q
            fam1_c.append(r0)
        r1 = eval_pair_h1(f"{tag}_14->15", f"{tag}_L14_14", f"{tag}_L15_15", q, 14)
        if r1:
            r1["param"] = q
            fam1_m.append(r1)

    # Family 2: q in [2.0, 4.0] mass-aware (14,13)/(15,14) -> (16,14)
    print(f"\n{'='*95}\nGATE H1: MASS-AWARE LADDER q in [2.0, 4.0] (14,13)/(15,14) -> (16,14)\n{'='*95}")
    fam2_c, fam2_m = [], []
    for tag, q in [("q2p00", 2.0), ("q2p50", 2.5), ("q3p00", 3.0), ("q4p00", 4.0)]:
        r0 = eval_pair_h1(f"{tag}_14_13->16_14", f"{tag}_L14_13", f"{tag}_L16_14", q, 14)
        if r0:
            r0["param"] = q
            fam2_c.append(r0)
        r1 = eval_pair_h1(f"{tag}_15_14->16_14", f"{tag}_L15_14", f"{tag}_L16_14", q, 15)
        if r1:
            r1["param"] = q
            fam2_m.append(r1)
    # Extra failure-boundary check: q=4 (13,13) -> (16,14)
    eval_pair_h1("q4p00_13_13->16_14", "q4p00_L13_13", "q4p00_L16_14", 4.0, 13)

    # Family 3: Aligned-spin slice at q=2.0, chi_z in {-0.4, 0.0, +0.4, +0.6}
    print(f"\n{'='*95}\nGATE H1 + SPIN QUESTION: q=2.0, chi_z in {{-0.4, 0.0, +0.4, +0.6}} (14,13)/(15,14) -> (16,14)\n{'='*95}")
    fam3_c, fam3_m = [], []
    for tag, chi in [("q2p00_cm0p4", -0.4), ("q2p00", 0.0), ("q2p00_cp0p4", 0.4), ("q2p00_cp0p6", 0.6)]:
        r0 = eval_pair_h1(f"{tag}_14_13->16_14", f"{tag}_L14_13", f"{tag}_L16_14", 2.0, 14)
        if r0:
            r0["param"] = chi
            fam3_c.append(r0)
        r1 = eval_pair_h1(f"{tag}_15_14->16_14", f"{tag}_L15_14", f"{tag}_L16_14", 2.0, 15)
        if r1:
            r1["param"] = chi
            fam3_m.append(r1)

    # Gate H2 GP tests (anchors <= 4!)
    eval_gate_h2_gp("Uniform q in [1,2] (13->15)", fam1_c, [0, 2, 3])
    eval_gate_h2_gp("Uniform q in [1,2] (14->15)", fam1_m, [0, 2, 3])
    eval_gate_h2_gp("Mass-aware q in [2,4] (14_13->16_14)", fam2_c, [0, 2, 3])
    eval_gate_h2_gp("Mass-aware q in [2,4] (15_14->16_14)", fam2_m, [0, 2, 3])
    eval_gate_h2_gp("Aligned spin q=2 chi in [-0.4,+0.6] (14_13->16_14)", fam3_c, [0, 1, 3])
    eval_gate_h2_gp("Aligned spin q=2 chi in [-0.4,+0.6] (15_14->16_14)", fam3_m, [0, 1, 3])

    # Gate H3
    eval_gate_h3()


if __name__ == "__main__":
    main()
