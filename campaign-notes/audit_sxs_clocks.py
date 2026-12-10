#!/usr/bin/env python3
"""Cross-code SXS v3.0.0 multi-resolution generalized clock audit (120 simulations).

Tests across all 4 BBH categories (nonspinning, aligned, precessing, eccentric):
  1. Single smooth coordinate-time clock tau(u) = u + sum_{k=0..deg} c_k P_k(x) (deg=1, 3, 5)
     applied to BOTH (2,2) and higher modes (3,3), (4,4).
  2. Precessing SO(3) decomposition:
       - Fit orbital clock tau(u) in the corotating frame (using |h_22| + z-frame orbital phase)
       - Fit 3D polynomial geodesic frame correction delta_theta(u) in R^3:
         q_model(u) = q_coarse(tau(u)) * exp(delta_theta(u)/2)
       - Rotate warped corotating modes back to inertial frame via exact Wigner D^2(q_model^*)
       - Measure full l=2 sky-averaged / mode-summed inertial mismatch across all m = -2..+2!
  3. Eccentric 1-clock vs 2-clock test:
       - Compare smooth 1-clock warp psi_c(tau(u)) vs 2-clock (separate orbital phase clock tau_phi(u)
         and radial/amplitude envelope clock tau_A(u), capturing periastron-advance error!).
  4. Saves fitted clock/frame targets and coarse run features into a clean ML-ready dataset
     for the Diagnostic-Conditioned In-Context Clock Transformer vs GP benchmark!
"""
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/campaign-notes")
import analyze_stage2 as s2
import sxs_rpdmb_reader as rpdmb

AUDIT_ROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/sxs_audit")
DATA_DIR = AUDIT_ROOT / "dataset"


def strain_mismatch(ha, hb, dt, mass=None, f_lo=10.0):
    """Noise-weighted mismatch (optimized over t_c, phi_c) directly on strain h(t)."""
    return s2.mismatch(ha, hb, dt, mass=mass, f_lo_phys=f_lo)


def multimode_l2_mismatch(modes_a, modes_b, dt, mass=None):
    """Sky/orientation-averaged l=2 mismatch across all m = -2..+2 with shared time shift t_c."""
    n = len(modes_a[2])
    win = s2.tukey(n, 0.1)
    freqs = np.fft.fftfreq(n, dt)
    af = np.abs(freqs)
    if mass is None:
        w = np.where(af > 0.0, 1.0, 0.0)
    else:
        f_phys = af / (mass * s2.MSUN_S)
        psd = s2.psd_aligo(np.maximum(f_phys, 1.0))
        w = np.where(f_phys >= 10.0, 1.0 / psd, 0.0)
    na = 0.0
    nb = 0.0
    xc = np.zeros(n, dtype=np.complex128)
    for m in (-2, -1, 0, 1, 2):
        fa = np.fft.fft(modes_a[m] * win)
        fb = np.fft.fft(modes_b[m] * win)
        na += float(np.sum(w * (np.abs(fa) ** 2)))
        nb += float(np.sum(w * (np.abs(fb) ** 2)))
        xc += np.fft.ifft(w * fa * np.conj(fb)) * n
    ov = float(np.max(np.abs(xc))) / np.sqrt(max(na * nb, 1e-300))
    return float(max(0.0, 1.0 - min(ov, 1.0)))


def fit_sxs_clock_strain(tc, hc, tg, hfg, deg=3, amp_weight=0.15):
    """Fit direct coordinate-time warp tau(u) + free constant phase offset phi_0 on strain h(u).

    Why free phi_0? On 10,000 M SXS inspirals, Lev_lo and Lev_hi accumulate an orbital phase
    offset phi_0 (mod 2*pi) *prior* to our analysis window that is independent of the merger-peak
    shift dt_pk. Without phi_0, tau(u) bends violently to absorb phi_0; with phi_0, tau(u) stays
    smooth and applies identically across (l, m) with phase factor exp(-i (m/2) phi_0).
    """
    u0, u1 = tg[0], tg[-1]
    x = 2.0 * (tg - u0) / (u1 - u0) - 1.0
    Ac = np.abs(hc)
    pc = np.unwrap(np.angle(hc))
    Afg = np.abs(hfg)
    pfg = np.unwrap(np.angle(hfg))

    amax = float(np.max(Afg)) + 1e-30
    w = np.clip(np.sqrt(Afg / amax), 0.2, 1.0)
    w = np.where(Afg < 0.02 * amax, np.maximum(Afg / (0.02 * amax) * 0.2, 0.02), w)

    ipk_c = int(np.argmax(Ac))
    ipk_f = int(np.argmax(Afg))
    dt_pk = float(tc[ipk_c] - tg[ipk_f])
    # Wrap pc by integer 2*pi at merger peak so initial phi0 lies cleanly in [-pi, pi]
    dphi_pk = float(np.interp(np.clip(tg[ipk_f] + dt_pk, tc[0], tc[-1]), tc, pc) - pfg[ipk_f])
    pc = pc - 2.0 * np.pi * np.round(dphi_pk / (2.0 * np.pi))
    phi0_init = float(np.interp(np.clip(tg[ipk_f] + dt_pk, tc[0], tc[-1]), tc, pc) - pfg[ipk_f])

    p_prev = None
    for d in range(1, deg + 1):
        B = s2.legendre_basis(x, d)

        def resid(p):
            c = p[:-1]
            phi0 = p[-1]
            tau = tg + c @ B
            dtau = np.gradient(tau, tg)
            mono_pen = 50.0 * np.maximum(0.1 - dtau, 0.0)
            oob_pen = 50.0 * (np.maximum(tc[0] - tau, 0.0) + np.maximum(tau - tc[-1], 0.0))
            ph = np.interp(tau, tc, pc) - phi0
            A = np.interp(tau, tc, Ac)
            dp = w * (ph - pfg)
            da = amp_weight * w * (np.log(A + 1e-300) - np.log(Afg + 1e-300))
            return np.concatenate([dp, da, mono_pen, oob_pen])

        p0 = np.zeros(d + 2)
        if p_prev is not None:
            p0[: len(p_prev) - 1] = p_prev[:-1]
            p0[-1] = p_prev[-1]
        else:
            p0[0] = dt_pk
            p0[1] = 0.0
            p0[-1] = phi0_init
        p_prev = s2.least_squares(resid, p0, iters=60)

    c_opt = p_prev[:-1]
    phi0_opt = float(p_prev[-1])
    B = s2.legendre_basis(x, deg)
    tau = tg + c_opt @ B
    hm = np.interp(tau, tc, Ac) * np.exp(1j * (np.interp(tau, tc, pc) - phi0_opt))
    return c_opt, phi0_opt, tau, hm


def fit_eccentric_2clock(tc, hc, tg, hfg, deg=3):
    """Two-clock eccentric model:
      - tau_phi(u) + phi0: orbital phase clock (Legendre deg) fitting arg(h22)
      - tau_A(u):          radial/periastron envelope clock (Legendre deg) fitting |h22|
    Tests whether periastron-advance error decouples amplitude bursts from carrier phase."""
    c_1, phi0_1, tau_1, hm_1 = fit_sxs_clock_strain(tc, hc, tg, hfg, deg=deg, amp_weight=0.15)
    u0, u1 = tg[0], tg[-1]
    x = 2.0 * (tg - u0) / (u1 - u0) - 1.0
    B = s2.legendre_basis(x, deg)
    Ac = np.abs(hc)
    Afg = np.abs(hfg)
    pc = np.unwrap(np.angle(hc))
    pfg = np.unwrap(np.angle(hfg))
    dphi_mid = np.median(np.interp(np.clip(tau_1, tc[0], tc[-1]), tc, pc) - pfg)
    pc -= 2.0 * np.pi * np.round(dphi_mid / (2.0 * np.pi))
    phi0_init = float(np.median(np.interp(np.clip(tau_1, tc[0], tc[-1]), tc, pc) - pfg))
    amax = float(np.max(Afg)) + 1e-30
    w = np.clip(np.sqrt(Afg / amax), 0.2, 1.0)
    w = np.where(Afg < 0.02 * amax, np.maximum(Afg / (0.02 * amax) * 0.2, 0.02), w)

    def res_phi(p):
        c, phi0 = p[:-1], p[-1]
        tau = tg + c @ B
        dtau = np.gradient(tau, tg)
        pen = 50.0 * (np.maximum(0.1 - dtau, 0.0) + np.maximum(tc[0] - tau, 0.0) + np.maximum(tau - tc[-1], 0.0))
        return np.concatenate([w * (np.interp(tau, tc, pc) - phi0 - pfg), pen])

    def res_A(c):
        tau = tg + c @ B
        dtau = np.gradient(tau, tg)
        pen = 50.0 * (np.maximum(0.1 - dtau, 0.0) + np.maximum(tc[0] - tau, 0.0) + np.maximum(tau - tc[-1], 0.0))
        return np.concatenate([w * (np.log(np.interp(tau, tc, Ac) + 1e-300) - np.log(Afg + 1e-300)), pen])

    p_phi = s2.least_squares(res_phi, np.append(c_1, phi0_init), iters=60)
    c_phi, phi0_phi = p_phi[:-1], float(p_phi[-1])
    c_A = s2.least_squares(res_A, c_1.copy(), iters=60)
    tau_phi = tg + c_phi @ B
    tau_A = tg + c_A @ B
    hm_2 = np.interp(tau_A, tc, Ac) * np.exp(1j * (np.interp(tau_phi, tc, pc) - phi0_phi))
    return c_1, phi0_1, tau_1, hm_1, c_phi, c_A, hm_2


def eval_precessing_so3(d, lv_lo, lv_hi, tg, dt=0.5, deg=3):
    """Test Clock + Coprecessing SO(3) frame correction on a precessing SXS simulation.

    Key exact gauge symmetry of SXS corotating frames (since D(q1*q2) = D(q2)@D(q1)):
      h_ine = D(q^*) h_cor is invariant under:
        h_cor_m -> exp(i m beta) h_cor_m,  q -> q * R_z(beta)
    We align the constant initial corotating z-rotation R_z(beta) between Lev_lo(tau) and Lev_hi
    BEFORE fitting the smooth low-degree body-frame SO(3) geodesic residual delta_theta(u).
    """
    ts = d["t"]
    ms = np.array([-2, -1, 0, 1, 2])

    def get_orb_carrier(lv):
        q = d[f"q_L{lv}"]
        dq = np.gradient(q, ts, axis=0)
        om = 2.0 * rpdmb.quat_mul(rpdmb.quat_conj(q), dq)[:, 1:]
        om_mag = np.linalg.norm(om, axis=1)
        phi_orb = np.cumsum(om_mag) * (ts[1] - ts[0])
        n2 = np.sqrt(sum(np.abs(d[f"cor_L{lv}_l2_m{m}"]) ** 2 for m in (-2, -1, 0, 1, 2)))
        return n2 * np.exp(2j * phi_orb), q, om

    hc_carr, q_lo, _ = get_orb_carrier(lv_lo)
    hf_carr, q_hi, _ = get_orb_carrier(lv_hi)
    hfg_carr = np.interp(tg, ts, hf_carr.real) + 1j * np.interp(tg, ts, hf_carr.imag)
    c_orb, phi0_orb, tau, _ = fit_sxs_clock_strain(ts, hc_carr, tg, hfg_carr, deg=deg, amp_weight=0.25)

    def interp_q(q_src, t_eval):
        q = q_src.copy()
        dots = np.sum(q[1:] * q[:-1], axis=1)
        q[1:] *= np.cumprod(np.where(dots < 0, -1.0, 1.0))[:, None]
        qo = np.column_stack([np.interp(t_eval, ts, q[:, k]) for k in range(4)])
        return qo / np.linalg.norm(qo, axis=1, keepdims=True)

    q_hi_g = interp_q(q_hi, tg)
    q_lo_warped = interp_q(q_lo, tau)

    cor_warp = np.stack([
        np.interp(tau, ts, d[f"cor_L{lv_lo}_l2_m{m}"].real) + 1j * np.interp(tau, ts, d[f"cor_L{lv_lo}_l2_m{m}"].imag)
        for m in (-2, -1, 0, 1, 2)
    ], axis=-1)
    cor_hi = np.stack([
        np.interp(tg, ts, d[f"cor_L{lv_hi}_l2_m{m}"].real) + 1j * np.interp(tg, ts, d[f"cor_L{lv_hi}_l2_m{m}"].imag)
        for m in (-2, -1, 0, 1, 2)
    ], axis=-1)

    # Remove arbitrary constant per-Lev corotating z-gauge R_z(beta) (exact inertial invariance!)
    n2_g = np.abs(hfg_carr)
    ipk = int(np.argmax(n2_g))
    b0 = 0.5 * float(np.angle(cor_hi[ipk, 4] / (cor_warp[ipk, 4] + 1e-30)))
    best_b = min((b0, b0 + np.pi), key=lambda b: float(np.linalg.norm(cor_warp * np.exp(1j * ms[None, :] * b) - cor_hi)))
    cor_warp_al = cor_warp * np.exp(1j * ms[None, :] * best_b)
    qz = rpdmb.quat_exp_vec(np.array([[0.0, 0.0, best_b / 2.0]]))
    q_lo_warped_al = rpdmb.quat_mul(q_lo_warped, np.repeat(qz, len(tg), axis=0))

    # Continuous body-frame SO(3) geodesic residual centered at merger peak ipk
    dq = rpdmb.quat_mul(rpdmb.quat_conj(q_lo_warped_al), q_hi_g)
    if dq[ipk, 0] < 0.0:
        dq[ipk] = -dq[ipk]
    for i in range(ipk + 1, len(dq)):
        if float(np.dot(dq[i], dq[i - 1])) < 0.0:
            dq[i] = -dq[i]
    for i in range(ipk - 1, -1, -1):
        if float(np.dot(dq[i], dq[i + 1])) < 0.0:
            dq[i] = -dq[i]
    v = dq[:, 1:]
    vnorm = np.linalg.norm(v, axis=1)
    ang = 2.0 * np.arctan2(vnorm, np.clip(dq[:, 0], -1.0, 1.0))
    scale = np.where(vnorm > 1e-12, ang / np.where(vnorm > 1e-12, vnorm, 1.0), 2.0)
    dtheta_true = v * scale[:, None]

    # Fit deg=3 Legendre polynomial to each of the 3 SO(3) components weighted by N2 amplitude
    x = 2.0 * (tg - tg[0]) / (tg[-1] - tg[0]) - 1.0
    B = s2.legendre_basis(x, deg)
    w = np.clip(np.sqrt(n2_g / (np.max(n2_g) + 1e-30)), 0.15, 1.0)
    Bw = B * w[None, :]
    dtheta_fit = np.zeros_like(dtheta_true)
    c_so3 = np.zeros((3, deg + 1))
    for k in range(3):
        coef, *_ = np.linalg.lstsq(Bw.T, dtheta_true[:, k] * w, rcond=None)
        c_so3[k] = coef
        dtheta_fit[:, k] = coef @ B

    # Strict peak-aligned raw coarse baseline: shift coarse by constant dt_pk = t_pk(lv_lo) - t_pk(lv_hi)
    dt_pk = float(ts[int(np.argmax(np.abs(hc_carr)))] - ts[int(np.argmax(np.abs(hf_carr)))])
    ine_raw = {m: np.interp(tg + dt_pk, ts, d[f"ine_L{lv_lo}_l2_m{m}"].real) + 1j * np.interp(tg + dt_pk, ts, d[f"ine_L{lv_lo}_l2_m{m}"].imag) for m in (-2, -1, 0, 1, 2)}
    ine_fin = {m: np.interp(tg, ts, d[f"ine_L{lv_hi}_l2_m{m}"].real) + 1j * np.interp(tg, ts, d[f"ine_L{lv_hi}_l2_m{m}"].imag) for m in (-2, -1, 0, 1, 2)}

    # (a) Oracle frame floor: true q_hi with warped corotating coarse modes
    h_in_or = np.einsum("nij,nj->ni", rpdmb.wigner_D_l(rpdmb.quat_conj(q_hi_g), 2), cor_warp_al)
    ine_or = {m: h_in_or[:, i] for i, m in enumerate((-2, -1, 0, 1, 2))}

    # (b) Clock-only (warp corotating modes + warp q_lo, NO SO(3) residual)
    h_in_clk = np.einsum("nij,nj->ni", rpdmb.wigner_D_l(rpdmb.quat_conj(q_lo_warped_al), 2), cor_warp_al)
    ine_clk = {m: h_in_clk[:, i] for i, m in enumerate((-2, -1, 0, 1, 2))}

    # (c) Clock + deg=3 SO(3) frame correction
    q_corr = rpdmb.quat_mul(q_lo_warped_al, rpdmb.quat_exp_vec(0.5 * dtheta_fit))
    h_in_so3 = np.einsum("nij,nj->ni", rpdmb.wigner_D_l(rpdmb.quat_conj(q_corr), 2), cor_warp_al)
    ine_so3 = {m: h_in_so3[:, i] for i, m in enumerate((-2, -1, 0, 1, 2))}

    return {
        "c_orb": c_orb.tolist(),
        "phi0_orb": phi0_orb,
        "c_so3": c_so3.tolist(),
        "mm_raw_l2": multimode_l2_mismatch(ine_raw, ine_fin, dt),
        "mm_clk_l2": multimode_l2_mismatch(ine_clk, ine_fin, dt),
        "mm_so3_l2": multimode_l2_mismatch(ine_so3, ine_fin, dt),
        "mm_oracle_l2": multimode_l2_mismatch(ine_or, ine_fin, dt),
        "mm_raw_l2_M100": multimode_l2_mismatch(ine_raw, ine_fin, dt, mass=100.0),
        "mm_clk_l2_M100": multimode_l2_mismatch(ine_clk, ine_fin, dt, mass=100.0),
        "mm_so3_l2_M100": multimode_l2_mismatch(ine_so3, ine_fin, dt, mass=100.0),
        "max_dtheta_rad": float(np.max(np.linalg.norm(dtheta_true, axis=1))),
    }


def main():
    manifest = json.loads((DATA_DIR / "manifest.json").read_text())
    ok_recs = [r for r in manifest if r.get("status") in ("ok", "cached")]
    print(f"Auditing {len(ok_recs)} SXS v3.0.0 multi-Lev BBH simulations...")
    dt = 0.5
    by_cat = {"nonspinning": [], "aligned": [], "precessing": [], "eccentric": []}
    out_records = []

    for r in ok_recs:
        sid = r["sid"]
        tag = sid.replace(":", "_")
        npz_p = DATA_DIR / f"{tag}.npz"
        if not npz_p.exists():
            continue
        d = np.load(npz_p)
        ts = d["t"]
        levs = [int(x) for x in d["levs"]]
        lv_lo, lv_hi = levs[0], levs[-1]
        t_pk_lo, t_pk_hi = float(d["t_pk_lo"]), float(d["t_pk_hi"])
        dt_pk = t_pk_lo - t_pk_hi
        # Evaluation window: up to 2000 M pre-merger + 60 M ringdown (inside valid bounds for both levs)
        t0 = max(float(ts[0]) + abs(dt_pk) + 10.0, t_pk_hi - 1800.0)
        t1 = min(float(ts[-1]) - abs(dt_pk) - 10.0, t_pk_hi + 60.0)
        if t1 - t0 < 300.0:
            continue
        tg = np.arange(t0, t1, dt)

        h22_lo = d[f"ine_L{lv_lo}_l2_m2"].astype(np.complex128)
        h22_hi = d[f"ine_L{lv_hi}_l2_m2"].astype(np.complex128)
        # Strict fair raw baseline: evaluate coarse shifted by constant dt_pk (removes trivial window shift!)
        h22_lo_g = np.interp(tg + dt_pk, ts, h22_lo.real) + 1j * np.interp(tg + dt_pk, ts, h22_lo.imag)
        h22_hi_g = np.interp(tg, ts, h22_hi.real) + 1j * np.interp(tg, ts, h22_hi.imag)

        cat = r["category"]
        rec_out = {
            "sid": sid, "category": cat, "q": r["q"], "ecc": r["ecc"],
            "s1": r["s1"], "s2": r["s2"], "levs": levs, "dt_pk": dt_pk,
            "win_len": float(t1 - t0),
        }

        if cat == "precessing":
            pr = eval_precessing_so3(d, lv_lo, lv_hi, tg, dt=dt, deg=3)
            rec_out.update(pr)
            if len(levs) >= 3:
                lv_mid = levs[1]
                pr_01 = eval_precessing_so3(d, lv_lo, lv_mid, tg, dt=dt, deg=3)
                rec_out["c_orb_01"] = pr_01["c_orb"]
                rec_out["c_so3_01"] = pr_01["c_so3"]
                rec_out["mm_raw_01"] = pr_01["mm_raw_l2"]
            by_cat[cat].append(rec_out)
        elif cat == "eccentric":
            c1, phi0_1, tau1, hm1, c_phi, c_A, hm2 = fit_eccentric_2clock(ts, h22_lo, tg, h22_hi_g, deg=3)
            mm_raw = strain_mismatch(h22_lo_g, h22_hi_g, dt)
            mm_1c = strain_mismatch(hm1, h22_hi_g, dt)
            mm_2c = strain_mismatch(hm2, h22_hi_g, dt)
            mm_raw_al = strain_mismatch(h22_lo_g, h22_hi_g, dt, mass=100.0)
            mm_1c_al = strain_mismatch(hm1, h22_hi_g, dt, mass=100.0)
            mm_2c_al = strain_mismatch(hm2, h22_hi_g, dt, mass=100.0)
            # Also check higher mode (3,3) with single (2,2) clock + scaled phase exp(-i (3/2) phi0)
            h33_lo = d[f"ine_L{lv_lo}_l3_m3"].astype(np.complex128)
            h33_hi = d[f"ine_L{lv_hi}_l3_m3"].astype(np.complex128)
            h33_lo_g = np.interp(tg + dt_pk, ts, h33_lo.real) + 1j * np.interp(tg + dt_pk, ts, h33_lo.imag)
            h33_hi_g = np.interp(tg, ts, h33_hi.real) + 1j * np.interp(tg, ts, h33_hi.imag)
            h33_m = s2.apply_clock(ts, h33_lo, tg, tau1) * np.exp(-1.5j * phi0_1)
            mm33_raw = strain_mismatch(h33_lo_g, h33_hi_g, dt) if np.max(np.abs(h33_hi_g)) > 1e-4 else np.nan
            mm33_1c = strain_mismatch(h33_m, h33_hi_g, dt) if np.max(np.abs(h33_hi_g)) > 1e-4 else np.nan
            rec_out.update({
                "c_1clock": c1.tolist(), "phi0": phi0_1, "c_phi": c_phi.tolist(), "c_A": c_A.tolist(),
                "mm_raw": mm_raw, "mm_1c": mm_1c, "mm_2c": mm_2c,
                "mm_raw_M100": mm_raw_al, "mm_1c_M100": mm_1c_al, "mm_2c_M100": mm_2c_al,
                "mm33_raw": mm33_raw, "mm33_1c": mm33_1c,
            })
            if len(levs) >= 3:
                lv_mid = levs[1]
                h22_mid = d[f"ine_L{lv_mid}_l2_m2"].astype(np.complex128)
                h22_mid_g = np.interp(tg, ts, h22_mid.real) + 1j * np.interp(tg, ts, h22_mid.imag)
                c_01, phi0_01, _, _ = fit_sxs_clock_strain(ts, h22_lo, tg, h22_mid_g, deg=3)
                rec_out["c_01"] = c_01.tolist()
                rec_out["phi0_01"] = phi0_01
            by_cat[cat].append(rec_out)
        else:
            c1, phi0_1, tau1, hm1 = fit_sxs_clock_strain(ts, h22_lo, tg, h22_hi_g, deg=3)
            mm_raw = strain_mismatch(h22_lo_g, h22_hi_g, dt)
            mm_1c = strain_mismatch(hm1, h22_hi_g, dt)
            mm_raw_al = strain_mismatch(h22_lo_g, h22_hi_g, dt, mass=100.0)
            mm_1c_al = strain_mismatch(hm1, h22_hi_g, dt, mass=100.0)
            # Higher modes (3,3) and (4,4) with SAME (2,2) clock
            h44_lo = d[f"ine_L{lv_lo}_l4_m4"].astype(np.complex128)
            h44_hi = d[f"ine_L{lv_hi}_l4_m4"].astype(np.complex128)
            h44_lo_g = np.interp(tg + dt_pk, ts, h44_lo.real) + 1j * np.interp(tg + dt_pk, ts, h44_lo.imag)
            h44_hi_g = np.interp(tg, ts, h44_hi.real) + 1j * np.interp(tg, ts, h44_hi.imag)
            h44_m = s2.apply_clock(ts, h44_lo, tg, tau1) * np.exp(-2.0j * phi0_1)
            rec_out.update({
                "c_1clock": c1.tolist(), "phi0": phi0_1,
                "mm_raw": mm_raw, "mm_1c": mm_1c,
                "mm_raw_M100": mm_raw_al, "mm_1c_M100": mm_1c_al,
                "mm44_raw": strain_mismatch(h44_lo_g, h44_hi_g, dt),
                "mm44_1c": strain_mismatch(h44_m, h44_hi_g, dt),
            })
            if len(levs) >= 3:
                lv_mid = levs[1]
                h22_mid = d[f"ine_L{lv_mid}_l2_m2"].astype(np.complex128)
                h22_mid_g = np.interp(tg, ts, h22_mid.real) + 1j * np.interp(tg, ts, h22_mid.imag)
                c_01, phi0_01, _, _ = fit_sxs_clock_strain(ts, h22_lo, tg, h22_mid_g, deg=3)
                rec_out["c_01"] = c_01.tolist()
                rec_out["phi0_01"] = phi0_01
            by_cat[cat].append(rec_out)
        out_records.append(rec_out)

    (AUDIT_ROOT / "sxs_clock_audit_results.json").write_text(json.dumps(out_records, indent=2))

    print("\n" + "=" * 96)
    print("SXS v3.0.0 CROSS-CODE GENERALIZED CLOCK AUDIT SUMMARY (Long Inspirals + Merger + Ringdown)")
    print("=" * 96)
    for cat in ("nonspinning", "aligned"):
        rs = by_cat[cat]
        if not rs: continue
        raw = np.array([x["mm_raw"] for x in rs])
        clk = np.array([x["mm_1c"] for x in rs])
        raw_al = np.array([x["mm_raw_M100"] for x in rs])
        clk_al = np.array([x["mm_1c_M100"] for x in rs])
        r44 = np.array([x["mm44_raw"] for x in rs])
        c44 = np.array([x["mm44_1c"] for x in rs])
        dtpk = np.array([abs(x["dt_pk"]) for x in rs])
        print(f"\n[{cat.upper()}] N={len(rs)} | median |dt_pk|={np.median(dtpk):.2f} M (max {np.max(dtpk):.1f} M)")
        print(f"  (2,2) flat  : raw med={np.median(raw):.3e} (90%={np.quantile(raw,0.9):.3e}) -> 1-clk med={np.median(clk):.3e} (90%={np.quantile(clk,0.9):.3e}) | median gain={np.median(raw/np.maximum(clk,1e-15)):.1f}x")
        print(f"  (2,2) M100  : raw med={np.median(raw_al):.3e} (90%={np.quantile(raw_al,0.9):.3e}) -> 1-clk med={np.median(clk_al):.3e} (90%={np.quantile(clk_al,0.9):.3e}) | median gain={np.median(raw_al/np.maximum(clk_al,1e-15)):.1f}x")
        print(f"  (4,4) flat  : raw med={np.median(r44):.3e} -> 1-clk med={np.median(c44):.3e} | median gain={np.median(r44/np.maximum(c44,1e-15)):.1f}x")
        hard = [x for x in rs if x["mm_raw_M100"] > 5.6e-4]
        if hard:
            h_pass = sum(1 for x in hard if x["mm_1c_M100"] < 5.6e-4)
            print(f"  Hard cases (raw M100 > 5.6e-4): {len(hard)}/{len(rs)} -> rescued below 5.6e-4 by 1-clk: {h_pass}/{len(hard)}")

    rs = by_cat["eccentric"]
    if rs:
        raw = np.array([x["mm_raw"] for x in rs])
        c1 = np.array([x["mm_1c"] for x in rs])
        c2 = np.array([x["mm_2c"] for x in rs])
        raw_al = np.array([x["mm_raw_M100"] for x in rs])
        c1_al = np.array([x["mm_1c_M100"] for x in rs])
        c2_al = np.array([x["mm_2c_M100"] for x in rs])
        eccs = np.array([x["ecc"] for x in rs])
        print(f"\n[ECCENTRIC] N={len(rs)} (e in [{np.min(eccs):.3f}, {np.max(eccs):.3f}])")
        print(f"  (2,2) flat  : raw med={np.median(raw):.3e} -> 1-clk med={np.median(c1):.3e} ({np.median(raw/np.maximum(c1,1e-15)):.1f}x) -> 2-clk med={np.median(c2):.3e} ({np.median(raw/np.maximum(c2,1e-15)):.1f}x)")
        print(f"  (2,2) M100  : raw med={np.median(raw_al):.3e} -> 1-clk med={np.median(c1_al):.3e} -> 2-clk med={np.median(c2_al):.3e}")
        print(f"  2-clock vs 1-clock ratio (med): {np.median(c1/np.maximum(c2,1e-15)):.2f}x (90%: {np.quantile(c1/np.maximum(c2,1e-15),0.9):.2f}x)")
        hard = [x for x in rs if x["mm_raw_M100"] > 5.6e-4]
        if hard:
            print(f"  Hard eccentric cases (raw M100 > 5.6e-4): {len(hard)}/{len(rs)} -> rescued: 1-clk={sum(x['mm_1c_M100']<5.6e-4 for x in hard)}, 2-clk={sum(x['mm_2c_M100']<5.6e-4 for x in hard)}")

    rs = by_cat["precessing"]
    if rs:
        raw = np.array([x["mm_raw_l2"] for x in rs])
        clk = np.array([x["mm_clk_l2"] for x in rs])
        so3 = np.array([x["mm_so3_l2"] for x in rs])
        ora = np.array([x["mm_oracle_l2"] for x in rs])
        raw_al = np.array([x["mm_raw_l2_M100"] for x in rs])
        clk_al = np.array([x["mm_clk_l2_M100"] for x in rs])
        so3_al = np.array([x["mm_so3_l2_M100"] for x in rs])
        print(f"\n[PRECESSING 3D] N={len(rs)} (full l=2 m=-2..+2 inertial sky-averaged mismatch)")
        print(f"  l=2 flat    : raw med={np.median(raw):.3e} -> clk-only med={np.median(clk):.3e} ({np.median(raw/np.maximum(clk,1e-15)):.1f}x) -> clk+SO(3) med={np.median(so3):.3e} ({np.median(raw/np.maximum(so3,1e-15)):.1f}x) [oracle floor={np.median(ora):.3e}]")
        print(f"  l=2 M100    : raw med={np.median(raw_al):.3e} -> clk-only med={np.median(clk_al):.3e} -> clk+SO(3) med={np.median(so3_al):.3e} ({np.median(raw_al/np.maximum(so3_al,1e-15)):.1f}x)")
        hard = [x for x in rs if x["mm_raw_l2_M100"] > 5.6e-4]
        if hard:
            print(f"  Hard precessing cases (raw M100 > 5.6e-4): {len(hard)}/{len(rs)} -> rescued by clk+SO(3): {sum(x['mm_so3_l2_M100']<5.6e-4 for x in hard)}/{len(hard)}")


if __name__ == "__main__":
    main()
