#!/usr/bin/env python3
"""Stage 1 (zero GPU time): Strain + aLIGO PSD + 1/r extrapolation clock analysis,
higher modes, and test of whether the 13->14 clock predicts the 14->15 clock.

Reads directly from campaign-notes/data/q1_p{13L_T260,14N_T230,15L_T230}.tar.xz.
All runs are q=1 nonspinning, Dendro-GR Horizon reference archives (de-duplicated).

ASSUMPTIONS (flagged in output):
  - Network SNR = 30 -> mismatch thresholds 1/(2 rho^2) = 5.6e-4 and D/(2 rho^2) = 4.4e-3 (D=8).
  - Strain h_{lm} from psi4_{lm} via Reisswig-Pollney FFI with Tukey taper (alpha=0.2);
    cutoff f0_22 = 0.8 * f_gw_init(2,2), and f0_lm = max(0.5, |m|/2) * f0_22 for m != 0.
  - aLIGO ZDHP analytic PSD (Ajith 2011), f_low = 10 Hz, M_tot in {60, 100, 200} Msun.
  - 1/r extrapolation: areal radius r_areal = r*(1 + M/(2r))^2, tortoise retarded time
    u = t - r_* with r_* = r_areal + 2M ln(r_areal/(2M) - 1), M = 1.0, polynomial in 1/r_areal.
"""
import io
import os
import re
import tarfile
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
ARCHIVES = {
    "cap13": ("q1_p13L_T260.tar.xz", "p13L_T260"),
    "cap14": ("q1_p14N_T230.tar.xz", "p14N_T230"),
    "cap15": ("q1_p15L_T230.tar.xz", "p15L_T230"),
}
RAD = np.array([50.0, 60.0, 70.0, 80.0, 90.0, 100.0])
MSUN_S = 4.925491e-6
MASSES = [60.0, 100.0, 200.0]


def load_mode_tar(cap, l, m, ridx, areal=False):
    tar_name, pfx = ARCHIVES[cap]
    path = os.path.join(DATA_DIR, tar_name)
    member = f"{pfx}/dat/dgr_GW_l{l}_m{m}.dat"
    with tarfile.open(path, "r:*") as tf:
        lines = tf.extractfile(member).read().decode().splitlines()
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
    t, idx = np.unique(t, return_index=True)
    z = z[idx]
    r = RAD[ridx]
    if areal:
        M = 1.0
        ra = r * (1.0 + M / (2.0 * r)) ** 2
        rs = ra + 2.0 * M * np.log(ra / (2.0 * M) - 1.0)
        return t - rs, z, ra
    return t - r, z, r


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


def align_t_phi(href, h, dt):
    n = len(href)
    N = 4 * n
    A = np.fft.fft(href, N)
    B = np.fft.fft(h, N)
    c = np.fft.ifft(np.conj(A) * B) * N
    k = int(np.argmax(np.abs(c)))
    if k > N // 2:
        k -= N
    sh = -k * dt
    f = np.fft.fftfreq(N, dt)
    hs = np.fft.ifft(np.fft.fft(h, N) * np.exp(2j * np.pi * f * (-sh)))[:n]
    ph = np.angle(np.sum(np.conj(href) * hs))
    return hs * np.exp(-1j * ph)


def extrapolate_1_over_r(cap, l, m, r_indices, ug, deg=1):
    """Extrapolate r_areal * psi4_{lm}(u) to r -> inf using areal radius & tortoise retarded time."""
    n = len(ug)
    dt = ug[1] - ug[0]
    series = []
    Rs = []
    for ridx in r_indices:
        u, z, ra = load_mode_tar(cap, l, m, ridx, areal=True)
        series.append(resample_ap(u, z, ug))
        Rs.append(ra)
    Rs = np.array(Rs)
    # Use outermost shell as phase-branch reference (no time shift, since u = t - r_* is already aligned!)
    # Check both direct (fixed u = t - r_*) and tiny-alignment variants; here u = t - r_* directly preserves
    # physical time alignment across cap13/cap14/cap15 and across modes!
    ph = np.array([np.unwrap(np.angle(s)) for s in series])
    for i in range(len(series)):
        ph[i] -= 2.0 * np.pi * np.round((ph[i][n // 2] - ph[-1][n // 2]) / (2.0 * np.pi))
    la = np.array([np.log(np.abs(s) * Rs[i] + 1e-300) for i, s in enumerate(series)])
    x = 1.0 / Rs
    # Linear least-squares projection for speed & exactness
    V = np.vander(x, N=deg + 1, increasing=True)  # [1, 1/r, 1/r^2, ...]
    pinv = np.linalg.pinv(V)[0]  # weights giving constant (1/r -> 0) term
    la_inf = pinv @ la
    ph_inf = pinv @ ph
    return np.exp(la_inf) * np.exp(1j * ph_inf)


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


def fit_clock(uc, zc, ug, zfg, deg, amp_weight=0.3, p_init=None):
    """Fit tau(u) = u0 + p[0] + (u1-u0)*sum_{j=1..deg} p[j]*s^j on complex series z (psi4 or strain).
    Uses s = (u - u0)/(u1 - u0) in [0, 1]. Warm-start from lower degree via p_init to avoid local minima."""
    u0, u1 = ug[0], ug[-1]
    dt = ug[1] - ug[0]
    Ac = np.abs(zc)
    pc = np.unwrap(np.angle(zc))
    wc = np.gradient(pc, uc)
    Afg = np.abs(zfg)
    pfg = np.unwrap(np.angle(zfg))
    s = (ug - u0) / (u1 - u0)

    def eval_tau(p):
        return u0 + p[0] + (u1 - u0) * sum(p[j] * (s ** j) for j in range(1, len(p)))

    def warp_series(tau):
        w = np.interp(tau, uc, wc)
        ph = np.concatenate([[0.0], np.cumsum(0.5 * (w[1:] + w[:-1]) * dt)])
        A = np.interp(tau, uc, Ac)
        return A, ph

    def resid(p):
        tau = eval_tau(p)
        A, ph = warp_series(tau)
        d = ph - pfg
        d -= d.mean()
        return np.concatenate([d, amp_weight * (np.log(A + 1e-300) - np.log(Afg + 1e-300))])

    p0 = np.zeros(deg + 1)
    if p_init is not None:
        p0[: len(p_init)] = p_init
    else:
        p0[1] = 1.0
    p = least_squares(resid, p0)
    tau = eval_tau(p)
    A, ph = warp_series(tau)
    return p, tau, A * np.exp(1j * ph)


def apply_clock(uc, zc, ug, tau):
    dt = ug[1] - ug[0]
    Ac = np.abs(zc)
    pc = np.unwrap(np.angle(zc))
    wc = np.gradient(pc, uc)
    w = np.interp(tau, uc, wc)
    ph = np.concatenate([[0.0], np.cumsum(0.5 * (w[1:] + w[:-1]) * dt)])
    A = np.interp(tau, uc, Ac)
    return A * np.exp(1j * ph)


def to_strain(psi, dt, f0):
    w = tukey(len(psi), 0.2)
    return ffi(psi, dt, f0) * w


def get_f0_22(psi22_ref, dt):
    ph = np.unwrap(np.angle(psi22_ref))
    k = min(20, len(ph) - 1)
    f_init = abs((ph[k] - ph[0]) / (k * dt)) / (2.0 * np.pi)
    return 0.8 * f_init, f_init


def fmt_mm(href, h, dt):
    parts = [f"flat {mismatch(href, h, dt):.2e}"]
    for m in MASSES:
        parts.append(f"M{int(m)} {mismatch(href, h, dt, m):.2e}")
    return " | ".join(parts)


def run_single_shell_section(u0, u1, ridx=0, dt=0.25):
    r = RAD[ridx]
    ug = np.arange(u0, u1, dt)
    print(f"\n{'='*90}")
    print(f"SECTION A: SINGLE SHELL r={r:.0f}, u in [{u0:.0f},{u1:.0f}] (dt={dt}, n={len(ug)}) — STRAIN (FFI) + aLIGO ZDHP")
    print(f"{'='*90}")

    # Load full time series for coarse interpolation (so tau(u) never hits boundary!)
    raw = {c: load_mode_tar(c, 2, 2, ridx, areal=False) for c in ("cap13", "cap14", "cap15")}
    psi_g = {c: resample_ap(raw[c][0], raw[c][1], ug) for c in raw}
    f0_22, f_init = get_f0_22(psi_g["cap15"], dt)
    print(f"f_gw_init(2,2) = {f_init:.4f}/M -> FFI cutoff f0_22 = {f0_22:.4f}/M; SNR-30 thresholds: 5.6e-4 (D=1), 4.4e-3 (D=8)")

    # Also build full-domain FFI strain on a wide window [u_wide0, u_wide1] so clock can be fit directly on strain too
    u_w0 = max(20.0, min(raw[c][0][0] for c in raw))
    u_w1 = min(raw[c][0][-1] for c in raw)
    uw = np.arange(u_w0, u_w1, dt)
    h_wide = {}
    for c in raw:
        pw = resample_ap(raw[c][0], raw[c][1], uw)
        h_wide[c] = ffi(pw, dt, f0_22)  # untapered wide strain for warping, tapered on [u0, u1] for mismatch

    h_g = {c: to_strain(psi_g[c], dt, f0_22) for c in raw}
    w_t = tukey(len(ug), 0.2)

    fitted = {}
    for coarse, fine in [("cap13", "cap15"), ("cap14", "cap15"), ("cap13", "cap14")]:
        print(f"\n--- {coarse} -> {fine} (r={r:.0f}, u in [{u0:.0f},{u1:.0f}]) ---")
        print(f"  Raw psi4 mismatch (flat):          {mismatch(psi_g[fine], psi_g[coarse], dt):.3e}")
        print(f"  Raw STRAIN mismatch:               {fmt_mm(h_g[fine], h_g[coarse], dt)}")
        fitted[(coarse, fine)] = {}
        prev_p_psi, prev_p_h = None, None
        for deg in (1, 2, 3, 4):
            # Fit on psi4, convert warped psi4 -> FFI strain
            p_psi, tau_psi, zm_psi = fit_clock(raw[coarse][0], raw[coarse][1], ug, psi_g[fine], deg, p_init=prev_p_psi)
            prev_p_psi = p_psi
            hm_from_psi = to_strain(zm_psi, dt, f0_22)
            # Fit directly on strain (wide FFI strain -> warp -> taper)
            h_fine_g = resample_ap(uw, h_wide[fine], ug)
            p_h, tau_h, hm_direct = fit_clock(uw, h_wide[coarse], ug, h_fine_g, deg, p_init=prev_p_h)
            prev_p_h = p_h
            hm_direct_t = hm_direct * w_t
            h_fine_t = h_fine_g * w_t
            rate = np.gradient(tau_psi, ug)
            rate_h = np.gradient(tau_h, ug)
            print(
                f"  deg {deg} ({deg+1}p) [fit psi4->h]:  "
                f"psi4_flat={mismatch(psi_g[fine], zm_psi, dt):.2e} | "
                f"h: {fmt_mm(h_g[fine], hm_from_psi, dt)} | "
                f"dtau/du in [{rate.min():.4f},{rate.max():.4f}]"
            )
            print(
                f"  deg {deg} ({deg+1}p) [fit h->h]:     "
                f"h: {fmt_mm(h_fine_t, hm_direct_t, dt)} | "
                f"dtau/du in [{rate_h.min():.4f},{rate_h.max():.4f}]"
            )
            fitted[(coarse, fine)][deg] = (p_psi, tau_psi, p_h, tau_h)

    # Higher modes out-of-sample (degree 3 clock fitted on 22 only)
    print(f"\n--- Higher modes out-of-sample at r={r:.0f}, u in [{u0:.0f},{u1:.0f}] (deg-3 clock fitted on (2,2) psi4 only) ---")
    for coarse, fine in [("cap13", "cap15"), ("cap14", "cap15")]:
        _, tau_22, _, _ = fitted[(coarse, fine)][3]
        print(f"  Pair {coarse} -> {fine}:")
        for l, m in [(2, 2), (4, 4), (3, 2), (2, 0)]:
            uc, zc, _ = load_mode_tar(coarse, l, m, ridx, areal=False)
            uf, zf, _ = load_mode_tar(fine, l, m, ridx, areal=False)
            zfg = resample_ap(uf, zf, ug)
            zc0 = resample_ap(uc, zc, ug)
            zcm = apply_clock(uc, zc, ug, tau_22)
            mm_psi_raw = mismatch(zfg, zc0, dt)
            mm_psi_clk = mismatch(zfg, zcm, dt)
            if m != 0:
                f0_lm = max(0.5, abs(m) / 2.0) * f0_22
                hfg = to_strain(zfg, dt, f0_lm)
                hc0 = to_strain(zc0, dt, f0_lm)
                hcm = to_strain(zcm, dt, f0_lm)
                print(
                    f"    ({l},{m}) [f0={f0_lm:.4f}]: psi4 {mm_psi_raw:.2e} -> {mm_psi_clk:.2e} | "
                    f"strain raw [{fmt_mm(hfg, hc0, dt)}] -> clk [{fmt_mm(hfg, hcm, dt)}]"
                )
            else:
                print(f"    ({l},{m}) [m=0, psi4]:  psi4 {mm_psi_raw:.2e} -> {mm_psi_clk:.2e}")

    return ug, raw, psi_g, h_g, f0_22, fitted


def run_extrapolated_section(r_indices, u0, u1, ext_deg=1, dt=0.25):
    shells = [int(RAD[i]) for i in r_indices]
    # Need wider grid for coarse interpolation during clock warping!
    # Check common max u across all shells & caps
    umin_list, umax_list = [], []
    for cap in ("cap13", "cap14", "cap15"):
        for ridx in r_indices:
            u, _, _ = load_mode_tar(cap, 2, 2, ridx, areal=True)
            umin_list.append(u[0])
            umax_list.append(u[-1])
    u_avail_min = max(umin_list)
    u_avail_max = min(umax_list)
    u1_eff = min(u1, u_avail_max - 0.5)
    u_wide0 = max(15.0, u_avail_min + 0.5)
    u_wide1 = u_avail_max - 0.25
    uw = np.arange(u_wide0, u_wide1, dt)
    ug = np.arange(u0, u1_eff, dt)

    print(f"\n{'='*90}")
    print(
        f"SECTION B: 1/r EXTRAPOLATED (areal + tortoise, M=1, deg={ext_deg}, shells={shells}), "
        f"u in [{u0:.0f},{u1_eff:.1f}] (wide [{u_wide0:.1f},{u_wide1:.1f}])"
    )
    print(f"{'='*90}")

    psi_inf_wide = {c: extrapolate_1_over_r(c, 2, 2, r_indices, uw, deg=ext_deg) for c in ("cap13", "cap14", "cap15")}
    psi_inf_g = {c: resample_ap(uw, psi_inf_wide[c], ug) for c in psi_inf_wide}
    f0_22, f_init = get_f0_22(psi_inf_g["cap15"], dt)
    h_inf_g = {c: to_strain(psi_inf_g[c], dt, f0_22) for c in psi_inf_g}
    h_inf_wide = {c: ffi(psi_inf_wide[c], dt, f0_22) for c in psi_inf_wide}
    w_t = tukey(len(ug), 0.2)

    # Extrapolation uncertainty check (deg 1 vs deg 2) on cap15
    if len(r_indices) >= 4:
        psi_d2 = resample_ap(uw, extrapolate_1_over_r("cap15", 2, 2, r_indices, uw, deg=2), ug)
        h_d2 = to_strain(psi_d2, dt, f0_22)
        print(f"  cap15 1/r extrap uncertainty (deg 1 vs deg 2): {fmt_mm(h_inf_g['cap15'], h_d2, dt)}")

    fitted = {}
    for coarse, fine in [("cap13", "cap15"), ("cap14", "cap15"), ("cap13", "cap14")]:
        print(f"\n--- {coarse} -> {fine} (r->inf, deg={ext_deg}, shells={shells}, u in [{u0:.0f},{u1_eff:.1f}]) ---")
        print(f"  Raw psi4 mismatch (flat):          {mismatch(psi_inf_g[fine], psi_inf_g[coarse], dt):.3e}")
        print(f"  Raw STRAIN mismatch:               {fmt_mm(h_inf_g[fine], h_inf_g[coarse], dt)}")
        fitted[(coarse, fine)] = {}
        prev_p, prev_ph = None, None
        h_fine_g = resample_ap(uw, h_inf_wide[fine], ug)
        h_fine_t = h_fine_g * w_t
        for deg in (1, 2, 3, 4):
            p, tau, zm = fit_clock(uw, psi_inf_wide[coarse], ug, psi_inf_g[fine], deg, p_init=prev_p)
            prev_p = p
            hm = to_strain(zm, dt, f0_22)
            ph, tau_h, hm_dir = fit_clock(uw, h_inf_wide[coarse], ug, h_fine_g, deg, p_init=prev_ph)
            prev_ph = ph
            rate = np.gradient(tau, ug)
            rate_h = np.gradient(tau_h, ug)
            print(
                f"  deg {deg} ({deg+1}p) [fit psi4->h]:  "
                f"psi4_flat={mismatch(psi_inf_g[fine], zm, dt):.2e} | "
                f"h: {fmt_mm(h_inf_g[fine], hm, dt)} | "
                f"dtau/du in [{rate.min():.4f},{rate.max():.4f}]"
            )
            print(
                f"  deg {deg} ({deg+1}p) [fit h->h]:     "
                f"h: {fmt_mm(h_fine_t, hm_dir * w_t, dt)} | "
                f"dtau/du in [{rate_h.min():.4f},{rate_h.max():.4f}]"
            )
            fitted[(coarse, fine)][deg] = (p, tau, ph, tau_h)

    # Higher modes at r->inf
    print(f"\n--- Higher modes out-of-sample at r->inf (shells={shells}, deg-3 clock from (2,2)) ---")
    for coarse, fine in [("cap13", "cap15"), ("cap14", "cap15")]:
        _, tau_22, _, tau_22_h = fitted[(coarse, fine)][3]
        print(f"  Pair {coarse} -> {fine}:")
        for l, m in [(2, 2), (4, 4), (3, 2)]:
            z_cw = extrapolate_1_over_r(coarse, l, m, r_indices, uw, deg=ext_deg)
            z_fw = extrapolate_1_over_r(fine, l, m, r_indices, uw, deg=ext_deg)
            zfg = resample_ap(uw, z_fw, ug)
            zc0 = resample_ap(uw, z_cw, ug)
            zcm = apply_clock(uw, z_cw, ug, tau_22)
            f0_lm = max(0.5, abs(m) / 2.0) * f0_22
            hfg = to_strain(zfg, dt, f0_lm)
            hc0 = to_strain(zc0, dt, f0_lm)
            hcm = to_strain(zcm, dt, f0_lm)
            # Also warp wide FFI strain directly using tau_22_h
            h_cw = ffi(z_cw, dt, f0_lm)
            h_fw = ffi(z_fw, dt, f0_lm)
            hfg_w = resample_ap(uw, h_fw, ug) * w_t
            hcm_w = apply_clock(uw, h_cw, ug, tau_22_h) * w_t
            print(
                f"    ({l},{m}): psi4 {mismatch(zfg, zc0, dt):.2e} -> {mismatch(zfg, zcm, dt):.2e} | "
                f"strain(psi4->h) [{fmt_mm(hfg, hc0, dt)}] -> [{fmt_mm(hfg, hcm, dt)}] | "
                f"strain(h->h) [{fmt_mm(hfg_w, hcm_w, dt)}]"
            )

    return ug, uw, psi_inf_wide, psi_inf_g, h_inf_g, f0_22, fitted


def run_clock_prediction_test(label, ug, uc14, zc14, psi13_g, psi14_g, psi15_g, h15_g, f0_22, tau_13_14, tau_14_15):
    """Test whether the 13->14 clock predicts the 14->15 clock."""
    dt = ug[1] - ug[0]
    print(f"\n{'='*90}")
    print(f"SECTION C: DOES 13->14 CLOCK PREDICT 14->15 CLOCK? [{label}]")
    print(f"{'='*90}")

    d13_14 = tau_13_14 - ug
    d14_15 = tau_14_15 - ug
    # Remove constant shift (degenerate with global t0 alignment in mismatch)
    d13_c = d13_14 - d13_14.mean()
    d14_c = d14_15 - d14_15.mean()
    r13_14 = np.gradient(tau_13_14, ug) - 1.0
    r14_15 = np.gradient(tau_14_15, ug) - 1.0

    # Norms and ratios
    n13_d = np.linalg.norm(d13_c)
    n14_d = np.linalg.norm(d14_c)
    n13_r = np.linalg.norm(r13_14)
    n14_r = np.linalg.norm(r14_15)
    ratio_d = n13_d / max(n14_d, 1e-30)
    ratio_r = n13_r / max(n14_r, 1e-30)
    mean_r13 = np.mean(r13_14)
    mean_r14 = np.mean(r14_15)

    # Cosine similarity / Pearson correlation of centered clock shift and clock-rate deviation
    cos_d = float(np.dot(d13_c, d14_c) / (n13_d * n14_d + 1e-30))
    cos_r = float(np.dot(r13_14, r14_15) / (n13_r * n14_r + 1e-30))
    # Centered rate correlation (shape of rate variation beyond constant rate)
    rc13 = r13_14 - mean_r13
    rc14 = r14_15 - mean_r14
    corr_r_shape = float(np.dot(rc13, rc14) / (np.linalg.norm(rc13) * np.linalg.norm(rc14) + 1e-30))

    print(f"  Mean clock rate (dtau/du - 1): 13->14 = {mean_r13:+.5f},  14->15 = {mean_r14:+.5f},  ratio = {mean_r13/mean_r14:+.1f} (log2|ratio| = {np.log2(abs(mean_r13/mean_r14)):.2f})")
    print(f"  L2 norm of centered (tau-u):   13->14 = {n13_d:.4f},  14->15 = {n14_d:.5f},  ratio = {ratio_d:.1f} (effective order p_eff = {np.log2(ratio_d):.2f})")
    print(f"  L2 norm of (dtau/du - 1):      13->14 = {n13_r:.4f},  14->15 = {n14_r:.5f},  ratio = {ratio_r:.1f} (effective order p_eff = {np.log2(ratio_r):.2f})")
    print(f"  Cosine similarity (tau-u centered):      {cos_d:+.4f}")
    print(f"  Cosine similarity (dtau/du - 1):         {cos_r:+.4f}")
    print(f"  Pearson corr of rate curvature d2tau/du2:{corr_r_shape:+.4f}")

    # Sample values at 5 points across window
    idxs = np.linspace(0, len(ug) - 1, 5, dtype=int)
    print("  Clock-rate profile (dtau/du - 1) across window:")
    print("    u:      " + "  ".join(f"{ug[i]:8.1f}" for i in idxs))
    print("    13->14: " + "  ".join(f"{r13_14[i]:+8.4f}" for i in idxs))
    print("    14->15: " + "  ".join(f"{r14_15[i]:+8.5f}" for i in idxs))

    # Baselines for cap14 -> cap15
    h14_raw = to_strain(psi14_g, dt, f0_22)
    z14_opt = apply_clock(uc14, zc14, ug, tau_14_15)
    h14_opt = to_strain(z14_opt, dt, f0_22)
    print(f"\n  Reference cap14 raw vs cap15:             psi4={mismatch(psi15_g, psi14_g, dt):.2e} | h: {fmt_mm(h15_g, h14_raw, dt)}")
    print(f"  In-sample oracle 14->15 clock (deg 3):    psi4={mismatch(psi15_g, z14_opt, dt):.2e} | h: {fmt_mm(h15_g, h14_opt, dt)}")

    # Test 1: A-priori Richardson-scaled 13->14 clock (UNCENTERED: preserves cumulative u<u0 offset!)
    print("\n  (1a) A-priori power-law scaling UNCENTERED tau_pred(u) = u + 2^(-p) * (tau_{13->14}(u) - u):")
    for p in (2, 4, 6, 7, 8):
        scale = 2.0 ** (-p)
        tau_p = ug + scale * d13_14
        zp = apply_clock(uc14, zc14, ug, tau_p)
        hp = to_strain(zp, dt, f0_22)
        print(f"    p={p} (scale=1/{2**p:<3d}): psi4={mismatch(psi15_g, zp, dt):.2e} | h: {fmt_mm(h15_g, hp, dt)}")

    print("  (1b) Classical waveform Richardson (from aligned cap13 & cap14, order p=6, i.e. h14 + (h14-h13)/63):")
    h13_raw = to_strain(psi13_g, dt, f0_22)
    h13_al = align_t_phi(h14_raw, h13_raw, dt)
    for p in (4, 6):
        ph14 = np.unwrap(np.angle(h14_raw)); ph13 = np.unwrap(np.angle(h13_al))
        la14 = np.log(np.abs(h14_raw) + 1e-300); la13 = np.log(np.abs(h13_al) + 1e-300)
        h_rich = np.exp(la14 + (la14 - la13) / (2**p - 1)) * np.exp(1j * (ph14 + (ph14 - ph13) / (2**p - 1)))
        print(f"    waveform Richardson p={p}: h: {fmt_mm(h15_g, h_rich, dt)}")

    # Test 2: Single-scalar oracle scaling alpha of 13->14 shape: tau(u) = u + alpha * d13_c(u) + c0
    # Best linear projection alpha = <d13_c, d14_c> / <d13_c, d13_c>
    alpha_proj = float(np.dot(d13_c, d14_c) / (np.dot(d13_c, d13_c) + 1e-30))
    tau_proj = ug + alpha_proj * d13_c + d14_15.mean()
    z_proj = apply_clock(uc14, zc14, ug, tau_proj)
    h_proj = to_strain(z_proj, dt, f0_22)
    print(f"\n  (2) 1-parameter oracle shape transfer (tau = u + alpha*(tau_13->14 - u) + c, alpha={alpha_proj:+.5f}, 1/alpha={1/alpha_proj:+.1f}):")
    print(f"    psi4={mismatch(psi15_g, z_proj, dt):.2e} | h: {fmt_mm(h15_g, h_proj, dt)}")

    # Test 3: Also optimize 1-param alpha + c directly against cap15 waveform (best possible 1-shape transfer)
    Ac14 = np.abs(zc14); pc14 = np.unwrap(np.angle(zc14)); wc14 = np.gradient(pc14, uc14)
    A15 = np.abs(psi15_g); p15 = np.unwrap(np.angle(psi15_g))
    def resid_1p(q):
        tau = ug + q[0] + q[1] * d13_c
        w = np.interp(tau, uc14, wc14)
        ph = np.concatenate([[0.0], np.cumsum(0.5 * (w[1:] + w[:-1]) * dt)])
        A = np.interp(tau, uc14, Ac14)
        d = ph - p15; d -= d.mean()
        return np.concatenate([d, 0.3 * (np.log(A + 1e-300) - np.log(A15 + 1e-300))])
    q_opt = least_squares(resid_1p, [d14_15.mean(), alpha_proj])
    tau_1p = ug + q_opt[0] + q_opt[1] * d13_c
    z_1p = apply_clock(uc14, zc14, ug, tau_1p)
    h_1p = to_strain(z_1p, dt, f0_22)
    print(f"    waveform-fitted 1-shape (alpha={q_opt[1]:+.5f}, c={q_opt[0]:+.4f}): psi4={mismatch(psi15_g, z_1p, dt):.2e} | h: {fmt_mm(h15_g, h_1p, dt)}")

    # Test 4: Compare against simple 2-parameter constant-rate clock (no 13->14 input at all!)
    _, tau_lin, z_lin = fit_clock(uc14, zc14, ug, psi15_g, deg=1)
    h_lin = to_strain(z_lin, dt, f0_22)
    print(f"    compare vs generic constant-rate clock (deg 1, no 13->14 input): psi4={mismatch(psi15_g, z_lin, dt):.2e} | h: {fmt_mm(h15_g, h_lin, dt)}")


def main():
    print("Stage 1 Clock Analysis on Shipped Horizon Reference Data (q=1, nonspinning)")
    print("Archives:", {k: v[0] for k, v in ARCHIVES.items()})

    # A1: Single shell r=50, inspiral [60, 135]
    ug135, raw50, psi50_135, h50_135, f0_135, fit50_135 = run_single_shell_section(60.0, 135.0, ridx=0, dt=0.25)

    # A2: Single shell r=50, inspiral + merger [60, 170]
    ug170, _, psi50_170, h50_170, f0_170, fit50_170 = run_single_shell_section(60.0, 170.0, ridx=0, dt=0.25)

    # B1: 1/r extrapolated (areal + tortoise, shells 60..100, deg=1) on full common window [60, 120]
    ug_inf120, uw_inf120, psi_inf_w120, psi_inf_120, h_inf_120, f0_inf120, fit_inf_120 = run_extrapolated_section(
        [1, 2, 3, 4, 5], 60.0, 120.0, ext_deg=1, dt=0.25
    )

    # B2: 1/r extrapolated (areal + tortoise, shells 50..80, deg=1) covering inspiral [60, 135]
    ug_inf135, uw_inf135, psi_inf_w135, psi_inf_135, h_inf_135, f0_inf135, fit_inf_135 = run_extrapolated_section(
        [0, 1, 2, 3], 60.0, 135.0, ext_deg=1, dt=0.25
    )

    # C: Does 13->14 clock predict 14->15 clock?
    run_clock_prediction_test(
        "r=50, u in [60,135]",
        ug135, raw50["cap14"][0], raw50["cap14"][1],
        psi50_135["cap13"], psi50_135["cap14"], psi50_135["cap15"], h50_135["cap15"], f0_135,
        fit50_135[("cap13", "cap14")][3][1], fit50_135[("cap14", "cap15")][3][1],
    )
    run_clock_prediction_test(
        "r=50, u in [60,170] incl. merger",
        ug170, raw50["cap14"][0], raw50["cap14"][1],
        psi50_170["cap13"], psi50_170["cap14"], psi50_170["cap15"], h50_170["cap15"], f0_170,
        fit50_170[("cap13", "cap14")][3][1], fit50_170[("cap14", "cap15")][3][1],
    )
    run_clock_prediction_test(
        "r->inf (shells 60..100, deg=1), u in [60,120]",
        ug_inf120, uw_inf120, psi_inf_w120["cap14"],
        psi_inf_120["cap13"], psi_inf_120["cap14"], psi_inf_120["cap15"], h_inf_120["cap15"], f0_inf120,
        fit_inf_120[("cap13", "cap14")][3][1], fit_inf_120[("cap14", "cap15")][3][1],
    )
    run_clock_prediction_test(
        "r->inf (shells 50..80, deg=1), u in [60,135]",
        ug_inf135, uw_inf135, psi_inf_w135["cap14"],
        psi_inf_135["cap13"], psi_inf_135["cap14"], psi_inf_135["cap15"], h_inf_135["cap15"], f0_inf135,
        fit_inf_135[("cap13", "cap14")][3][1], fit_inf_135[("cap14", "cap15")][3][1],
    )


if __name__ == "__main__":
    main()
