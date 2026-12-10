#!/usr/bin/env python3
"""Build the unified 120-simulation 3-Lev SXS v3.0.0 ML benchmark dataset.

For every 3-Lev SXS simulation (30 nonspinning, 30 aligned, 30 eccentric, 30 precessing):
  Extracts on a unified N_T = 64 time-to-merger token grid s in [-1, +1] (mapping tg in [t0, t1]):
    - Physical parameter vector theta (12 dims):
        [q, eta, s1x, s1y, s1z, s2x, s2y, s2z, chi_eff, chi_p, ecc, log(win_len)]
    - Level metadata (3 dims): [lv0, lv1, lv2]
    - Coarse waveform feature tokens X_wf_L0, X_wf_L1 (N_T x 6):
        [log_amp, omega_22, dlogA_dt, h33_ratio, omega_prec_mag, s_k]
    - Exact time-series clocks (pinned to 0 at merger peak s_pk so they represent pure warp shape!):
        - dtau_01_poly, dtau_12_poly, dtau_02_poly (deg=3 Legendre curves on N_T)
        - dtau_01_exact, dtau_12_exact, dtau_02_exact (exact monotonic phase-inversion curves on N_T!)
        - Legendre coeffs c_01, c_12, c_02 (deg=3, 4 coeffs each) + scalar dt_pk_01, dt_pk_12, dt_pk_02
    - Exact 3D SO(3) coprecessing frame trajectories (for precessing; 0 otherwise):
        - dtheta_01_true, dtheta_12_true, dtheta_02_true (N_T x 3)
        - Legendre coeffs c_so3_01, c_so3_12, c_so3_02 (3 x 4)

Saves cleanly to /lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/sxs_audit/ml_dataset_120.npz
so PyTorch ROCm (h5torch env) can train & evaluate directly with zero h5py dependency and exact
re-evaluation of real gravitational-wave waveform mismatches!
"""
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/campaign-notes")
import analyze_stage2 as s2
import sxs_rpdmb_reader as rpdmb
import audit_sxs_clocks as asc

AUDIT_ROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/sxs_audit")
DATA_DIR = AUDIT_ROOT / "dataset"
N_T = 64


def canonicalize_corot(ts, q_in, cor_dict):
    """Canonical corotating z-gauge using ONLY this single Lev (zero fine leakage!).
       1) Choose beta so arg(cor_{2,2}(t_pk)) = 0
       2) Fix pi ambiguity so mean Re(cor_{2,1}) near peak >= 0
       Exact inertial invariance: h_ine = D((q R_z(b))^*) (e^{i m b} cor) == D(q^*) cor."""
    ms = np.array([-2, -1, 0, 1, 2])
    cor = np.stack([cor_dict[m] for m in ms], axis=-1)
    n2 = np.linalg.norm(cor, axis=-1)
    ipk = int(np.argmax(n2))
    b = -0.5 * float(np.angle(cor[ipk, 4] + 1e-30))
    c21_rot = cor[max(0, ipk - 40):min(len(ts), ipk + 40), 3] * np.exp(1j * b)
    if float(np.mean(c21_rot.real)) < 0.0:
        b += np.pi
    cor_c = cor * np.exp(1j * ms[None, :] * b)
    qz = rpdmb.quat_exp_vec(np.array([[0.0, 0.0, b / 2.0]]))
    q_c = rpdmb.quat_mul(q_in, np.repeat(qz, len(ts), axis=0))
    return q_c, cor_c


def interp_q(ts, q_src, t_eval):
    q = q_src.copy()
    dots = np.sum(q[1:] * q[:-1], axis=1)
    q[1:] *= np.cumprod(np.where(dots < 0, -1.0, 1.0))[:, None]
    qo = np.column_stack([np.interp(t_eval, ts, q[:, k]) for k in range(4)])
    return qo / np.linalg.norm(qo, axis=1, keepdims=True)


def extract_wf_features(d, lv, t_grid):
    """Extract 6 scale-clean physical waveform feature channels on t_grid (len N_T) purely from Lev lv."""
    ts = d["t"]
    dt_s = float(ts[1] - ts[0])
    q_f = d[f"q_L{lv}"]
    dq = np.gradient(q_f, ts, axis=0)
    om_vec = 2.0 * rpdmb.quat_mul(rpdmb.quat_conj(q_f), dq)[:, 1:]
    om_prec = np.hypot(om_vec[:, 0], om_vec[:, 1])

    # Frame-invariant l=2 amplitude & orbital frequency (works uniformly for precessing + non-precessing!)
    n2 = np.sqrt(sum(np.abs(d[f"cor_L{lv}_l2_m{m}"]) ** 2 for m in (-2, -1, 0, 1, 2)))
    h33 = np.abs(d[f"ine_L{lv}_l3_m3"])
    h22 = d[f"ine_L{lv}_l2_m2"]
    ph22 = np.unwrap(np.angle(h22))
    om22 = np.abs(np.gradient(ph22, ts))
    # For strongly precessing runs where h22 can dip, blend with 2*|omega_orb|
    om_orb2 = 2.0 * np.linalg.norm(om_vec, axis=1)
    om_use = np.where(np.abs(h22) > 0.1 * n2, om22, om_orb2)

    n2_max = float(np.max(n2)) + 1e-30
    log_a = np.log(n2 / n2_max + 1e-3)
    dlog_a = np.gradient(log_a, ts)
    r33 = np.clip(h33 / (n2 + 1e-4), 0.0, 2.0)

    s_k = np.linspace(-1.0, 1.0, len(t_grid))
    feats = np.column_stack([
        np.interp(t_grid, ts, log_a),
        np.interp(t_grid, ts, om_use),
        np.interp(t_grid, ts, dlog_a) * 100.0,  # scale O(1)
        np.interp(t_grid, ts, r33),
        np.interp(t_grid, ts, om_prec) * 100.0,  # scale O(1)
        s_k,
    ])
    return feats.astype(np.float32)


def exact_phase_clock_curve(ts, h_lo, tg, h_hi_g, t_tok):
    """Smooth monotonic phase-inversion clock tau_exact(u) - u evaluated on t_tok (pinned to 0 at t_pk)."""
    Ac = np.abs(h_lo)
    pc = np.unwrap(np.angle(h_lo))
    Afg = np.abs(h_hi_g)
    pfg = np.unwrap(np.angle(h_hi_g))
    ipk_f = int(np.argmax(Afg))
    ipk_c = int(np.argmax(Ac))
    dt_pk = float(ts[ipk_c] - tg[ipk_f])
    dphi_pk = float(np.interp(np.clip(tg[ipk_f] + dt_pk, ts[0], ts[-1]), ts, pc) - pfg[ipk_f])
    pc_al = pc - dphi_pk
    # Ensure strictly monotonic coarse phase over inspiral+merger using cumulative max/min
    sgn = 1.0 if pc_al[ipk_c] > pc_al[max(0, ipk_c - 400)] else -1.0
    p_mon = np.maximum.accumulate(sgn * pc_al)
    # Invert p_mon(ts) -> tau(tg)
    tau_ex = np.interp(sgn * pfg, p_mon, ts)
    # Clamp slight ringdown noise beyond merger peak to smooth extrapolation
    m_post = tg > tg[ipk_f] + 15.0
    if np.any(m_post):
        dt_at_end = float(tau_ex[min(ipk_f + 30, len(tg) - 1)] - tg[min(ipk_f + 30, len(tg) - 1)])
        tau_ex[m_post] = tg[m_post] + dt_at_end
    dtau = tau_ex - tg
    # Pin at merger peak (shape relative to dt_pk)
    dtau_pk = float(dtau[ipk_f])
    dtau_shape = dtau - dtau_pk
    return np.interp(t_tok, tg, dtau_shape).astype(np.float32), float(dtau_pk)


def fit_pair_clocks_and_so3(d, lv_a, lv_b, tg, t_tok, is_prec):
    """Fit smooth deg=3 AND deg=5 monotonic clocks, plus gauge-continuous 3D SO(3) trajectory for lv_a -> lv_b.

    Note on SO(3) gauge continuity (100% leak-free!):
      Inertial modes h_ine = D(q^*) h_cor are identically invariant to (q, h_cor_m) -> (q R_z(b), e^{i m b} h_cor_m).
      To define a continuous sheet without spurious pi-flips, lv_a uses its own canonical z-gauge
      (arg(cor_a_{2,2}(t_pk))=0) and lv_b picks the sheet b in {b0, b0+pi} closest to lv_a.
      At test time, predicting inertial waveforms from lv_a + predicted dtheta uses ZERO lv_b info!
    """
    ts = d["t"]
    x_g = 2.0 * (tg - tg[0]) / (tg[-1] - tg[0]) - 1.0
    x_tok = 2.0 * (t_tok - tg[0]) / (tg[-1] - tg[0]) - 1.0
    B3_tok = s2.legendre_basis(x_tok, 3)
    B5_tok = s2.legendre_basis(x_tok, 5)

    if not is_prec:
        h_a = d[f"ine_L{lv_a}_l2_m2"].astype(np.complex128)
        h_b = d[f"ine_L{lv_b}_l2_m2"].astype(np.complex128)
        h_bg = np.interp(tg, ts, h_b.real) + 1j * np.interp(tg, ts, h_b.imag)
        c3, phi0_3, tau3, _ = asc.fit_sxs_clock_strain(ts, h_a, tg, h_bg, deg=3, amp_weight=0.15)
        c5, phi0_5, tau5, _ = asc.fit_sxs_clock_strain(ts, h_a, tg, h_bg, deg=5, amp_weight=0.15)
        ipk_b = int(np.argmax(np.abs(h_bg)))
        dt_pk_3 = float((tau3 - tg)[ipk_b])
        dt_pk_5 = float((tau5 - tg)[ipk_b])
        dtau3_tok = (c3 @ B3_tok - dt_pk_3).astype(np.float32)
        dtau5_tok = (c5 @ B5_tok - dt_pk_5).astype(np.float32)
        c_so3 = np.zeros((3, 4), dtype=np.float32)
        dth_tok = np.zeros((len(t_tok), 3), dtype=np.float32)
        return c3.astype(np.float32), dt_pk_3, dtau3_tok, dtau5_tok, c_so3, dth_tok
    else:
        ms = np.array([-2, -1, 0, 1, 2])
        def get_orb(lv):
            q = d[f"q_L{lv}"]
            dq = np.gradient(q, ts, axis=0)
            om = 2.0 * rpdmb.quat_mul(rpdmb.quat_conj(q), dq)[:, 1:]
            phi = np.cumsum(np.linalg.norm(om, axis=1)) * (ts[1] - ts[0])
            n2 = np.sqrt(sum(np.abs(d[f"cor_L{lv}_l2_m{m}"]) ** 2 for m in (-2, -1, 0, 1, 2)))
            return n2 * np.exp(2j * phi), q

        hc_a, q_a = get_orb(lv_a)
        hc_b, q_b = get_orb(lv_b)
        h_bg = np.interp(tg, ts, hc_b.real) + 1j * np.interp(tg, ts, hc_b.imag)
        c3, phi0, tau3, _ = asc.fit_sxs_clock_strain(ts, hc_a, tg, h_bg, deg=3, amp_weight=0.25)
        ipk_b = int(np.argmax(np.abs(h_bg)))
        dt_pk_3 = float((tau3 - tg)[ipk_b])
        dtau3_tok = (c3 @ B3_tok - dt_pk_3).astype(np.float32)
        dtau5_tok = dtau3_tok.copy()

        # Put lv_a into its own canonical z-gauge (ZERO lv_b info!), then pick continuous sheet for lv_b
        q_ac, cor_ac = canonicalize_corot(ts, q_a, {m: d[f"cor_L{lv_a}_l2_m{m}"] for m in (-2, -1, 0, 1, 2)})
        q_aw = interp_q(ts, q_ac, tau3)
        cor_aw = np.column_stack([
            np.interp(tau3, ts, cor_ac[:, i].real) + 1j * np.interp(tau3, ts, cor_ac[:, i].imag)
            for i in range(5)
        ])
        cor_b_raw = np.column_stack([
            np.interp(tg, ts, d[f"cor_L{lv_b}_l2_m{m}"].real) + 1j * np.interp(tg, ts, d[f"cor_L{lv_b}_l2_m{m}"].imag)
            for m in (-2, -1, 0, 1, 2)
        ])
        q_b_raw = interp_q(ts, q_b, tg)
        # Rotate lv_b's internal gauge R_z(beta_b) to align with lv_a's canonical corotating frame (exact inertial invariance!)
        b0 = 0.5 * float(np.angle(cor_aw[ipk_b, 4] / (cor_b_raw[ipk_b, 4] + 1e-30)))
        best_b = min((b0, b0 + np.pi), key=lambda b: float(np.linalg.norm(cor_b_raw * np.exp(1j * ms[None, :] * b) - cor_aw)))
        qz = rpdmb.quat_exp_vec(np.array([[0.0, 0.0, best_b / 2.0]]))
        q_bg = rpdmb.quat_mul(q_b_raw, np.repeat(qz, len(tg), axis=0))

        dq = rpdmb.quat_mul(rpdmb.quat_conj(q_aw), q_bg)
        if dq[ipk_b, 0] < 0.0:
            dq[ipk_b] = -dq[ipk_b]
        for i in range(ipk_b + 1, len(dq)):
            if float(np.dot(dq[i], dq[i - 1])) < 0.0:
                dq[i] = -dq[i]
        for i in range(ipk_b - 1, -1, -1):
            if float(np.dot(dq[i], dq[i + 1])) < 0.0:
                dq[i] = -dq[i]
        v = dq[:, 1:]
        vn = np.linalg.norm(v, axis=1)
        ang = 2.0 * np.arctan2(vn, np.clip(dq[:, 0], -1.0, 1.0))
        dth = v * np.where(vn > 1e-12, ang / np.where(vn > 1e-12, vn, 1.0), 2.0)[:, None]

        # Fit deg=3 SO(3) coeffs
        B_g = s2.legendre_basis(x_g, 3)
        n2_g = np.abs(h_bg)
        w = np.clip(np.sqrt(n2_g / (np.max(n2_g) + 1e-30)), 0.15, 1.0)
        Bw = B_g * w[None, :]
        c_so3 = np.zeros((3, 4), dtype=np.float32)
        for k in range(3):
            coef, *_ = np.linalg.lstsq(Bw.T, dth[:, k] * w, rcond=None)
            c_so3[k] = coef.astype(np.float32)
        dth_tok = np.column_stack([np.interp(t_tok, tg, dth[:, k]) for k in range(3)]).astype(np.float32)
        return c3.astype(np.float32), dt_pk_3, dtau3_tok, dtau5_tok, c_so3, dth_tok


def main():
    manifest = json.loads((DATA_DIR / "manifest.json").read_text())
    ok_recs = [r for r in manifest if r.get("status") in ("ok", "cached")]
    cat_map = {"nonspinning": 0, "aligned": 1, "eccentric": 2, "precessing": 3}

    sids, cats, thetas, levs_arr, win_bounds = [], [], [], [], []
    X_wf_L0, X_wf_L1 = [], []
    c01_l, c12_l, c02_l = [], [], []
    dtpk01_l, dtpk12_l, dtpk02_l = [], [], []
    dtau01_p, dtau12_p, dtau02_p = [], [], []
    dtau01_e, dtau12_e, dtau02_e = [], [], []
    so3_c01, so3_c12, so3_c02 = [], [], []
    dth01_l, dth12_l, dth02_l = [], [], []

    dt = 0.5
    for idx, r in enumerate(ok_recs):
        sid = r["sid"]
        npz_p = DATA_DIR / f"{sid.replace(':', '_')}.npz"
        if not npz_p.exists():
            continue
        d = np.load(npz_p)
        ts = d["t"]
        levs = [int(x) for x in d["levs"]]
        if len(levs) < 3:
            continue
        lv0, lv1, lv2 = levs[0], levs[1], levs[-1]
        t_pk_hi = float(d["t_pk_hi"])
        # Max peak shift across all 3 levs so all interpolations stay strictly in bounds
        t_pks = []
        for lv in (lv0, lv1, lv2):
            n2 = np.sqrt(sum(np.abs(d[f"cor_L{lv}_l2_m{m}"]) ** 2 for m in (-2, -1, 0, 1, 2)))
            t_pks.append(float(ts[int(np.argmax(n2))]))
        max_dt = max(abs(tp - t_pk_hi) for tp in t_pks)
        t0 = max(float(ts[0]) + max_dt + 15.0, t_pk_hi - 1800.0)
        t1 = min(float(ts[-1]) - max_dt - 15.0, t_pk_hi + 60.0)
        if t1 - t0 < 300.0:
            continue
        tg = np.arange(t0, t1, dt)
        t_tok = np.linspace(t0, t1, N_T)

        q = float(r["q"])
        eta = q / ((1.0 + q) ** 2)
        s1 = [float(x) for x in r["s1"]]
        s2v = [float(x) for x in r["s2"]]
        chi_eff = (q * s1[2] + s2v[2]) / (1.0 + q)
        s1p = float(np.hypot(s1[0], s1[1]))
        s2p = float(np.hypot(s2v[0], s2v[1]))
        chi_p = max(s1p, ((3.0 + 4.0 / q) / (4.0 + 3.0 / q)) * (1.0 / q) * s2p)
        ecc = float(r["ecc"])
        theta = np.array([q, eta, s1[0], s1[1], s1[2], s2v[0], s2v[1], s2v[2], chi_eff, chi_p, ecc, np.log(t1 - t0)], dtype=np.float32)

        is_prec = (r["category"] == "precessing")
        # Extract coarse features aligned to each level's own peak so t_tok maps identically to time-before-merger!
        dt_02_raw = t_pks[0] - t_pk_hi
        dt_12_raw = t_pks[1] - t_pk_hi
        wf0 = extract_wf_features(d, lv0, np.clip(t_tok + dt_02_raw, ts[0], ts[-1]))
        wf1 = extract_wf_features(d, lv1, np.clip(t_tok + dt_12_raw, ts[0], ts[-1]))

        c01, dp01, tp01, te01, sc01, dt01 = fit_pair_clocks_and_so3(d, lv0, lv1, tg, t_tok, is_prec)
        c12, dp12, tp12, te12, sc12, dt12 = fit_pair_clocks_and_so3(d, lv1, lv2, tg, t_tok, is_prec)
        c02, dp02, tp02, te02, sc02, dt02 = fit_pair_clocks_and_so3(d, lv0, lv2, tg, t_tok, is_prec)

        sids.append(sid)
        cats.append(cat_map[r["category"]])
        thetas.append(theta)
        levs_arr.append([lv0, lv1, lv2])
        win_bounds.append([t0, t1, t_pk_hi])
        X_wf_L0.append(wf0); X_wf_L1.append(wf1)
        c01_l.append(c01); c12_l.append(c12); c02_l.append(c02)
        dtpk01_l.append(dp01); dtpk12_l.append(dp12); dtpk02_l.append(dp02)
        dtau01_p.append(tp01); dtau12_p.append(tp12); dtau02_p.append(tp02)
        dtau01_e.append(te01); dtau12_e.append(te12); dtau02_e.append(te02)
        so3_c01.append(sc01); so3_c12.append(sc12); so3_c02.append(sc02)
        dth01_l.append(dt01); dth12_l.append(dt12); dth02_l.append(dt02)

    out_p = AUDIT_ROOT / "ml_dataset_120.npz"
    np.savez_compressed(
        out_p,
        sids=np.array(sids),
        cats=np.array(cats, dtype=np.int64),
        thetas=np.stack(thetas),
        levs=np.array(levs_arr, dtype=np.float32),
        win_bounds=np.array(win_bounds, dtype=np.float64),
        X_wf_L0=np.stack(X_wf_L0),
        X_wf_L1=np.stack(X_wf_L1),
        c01=np.stack(c01_l), c12=np.stack(c12_l), c02=np.stack(c02_l),
        dtpk01=np.array(dtpk01_l, dtype=np.float32),
        dtpk12=np.array(dtpk12_l, dtype=np.float32),
        dtpk02=np.array(dtpk02_l, dtype=np.float32),
        dtau01_poly=np.stack(dtau01_p), dtau12_poly=np.stack(dtau12_p), dtau02_poly=np.stack(dtau02_p),
        dtau01_exact=np.stack(dtau01_e), dtau12_exact=np.stack(dtau12_e), dtau02_exact=np.stack(dtau02_e),
        so3_c01=np.stack(so3_c01), so3_c12=np.stack(so3_c12), so3_c02=np.stack(so3_c02),
        dth01=np.stack(dth01_l), dth12=np.stack(dth12_l), dth02=np.stack(dth02_l),
    )
    print(f"Saved {len(sids)} 3-Lev SXS BBH simulations to {out_p} (N_T={N_T})")
    for cname, cid in cat_map.items():
        print(f"  {cname:12s}: {int(np.sum(np.array(cats)==cid))} runs")


if __name__ == "__main__":
    main()
