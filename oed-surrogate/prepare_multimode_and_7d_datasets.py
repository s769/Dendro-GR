#!/usr/bin/env python3
"""Prepare TWO publication-grade real multi-resolution SXS datasets from cached .npz waveforms (zero downloads):
  1. 5D Multi-Mode Eccentric BBH (N=174): (2,2), (2,1), (3,3), (4,4) in coorbital representation
     (real Lev_lo vs Lev_hi + Suite B smooth AMR + Suite C adversarial non-smooth AMR)
  2. 7D Precessing Multi-Mode BBH (N~140+, 100% REAL SXS Lev_lo vs Lev_hi):
     Full l=2 (m=-2..+2) in Boyle minimal-rotation coprecessing frame + 3D so(3) frame trajectory!
"""
import glob
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/campaign-notes")
sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/oed-surrogate")
import benchmark_transformer_vs_gp as bm
import sxs_rpdmb_reader as sxs_r
from prepare_eccentric_dataset import extract_ecc_vec_single

AUDIT_ROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/sxs_audit")
DATA_DIR = AUDIT_ROOT / "dataset"
OED_ROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_eccentric")


def quat_conj(q):
    out = q.copy()
    out[..., 1:] = -out[..., 1:]
    return out


def quat_mul(q1, q2):
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], axis=-1)


def quat_make_continuous(q):
    out = q.copy()
    for i in range(1, len(out)):
        if np.dot(out[i], out[i - 1]) < 0.0:
            out[i] = -out[i]
    nrm = np.linalg.norm(out, axis=-1, keepdims=True)
    return out / np.maximum(nrm, 1e-15)


def quat_to_rotvec(q):
    """Exact Lie-algebra log map: unit quaternion q -> 3D rotation vector theta in R^3 (q = exp(0.5*theta))."""
    q = quat_make_continuous(q)
    # Ensure hemisphere continuity starting near identity at merger
    w = np.clip(q[:, 0], -1.0, 1.0)
    v = q[:, 1:]
    vn = np.linalg.norm(v, axis=-1)
    angle = 2.0 * np.arctan2(vn, w)
    # Unwrap angle continuity if needed
    scale = np.where(vn > 1e-10, angle / np.maximum(vn, 1e-10), 2.0)
    return v * scale[:, None]


def rotvec_to_quat(rv):
    """Exact inverse exp map: 3D rotation vector theta -> unit quaternion q = [cos(|th|/2), sin(|th|/2)*th/|th|]."""
    th = np.linalg.norm(rv, axis=-1, keepdims=True)
    half = 0.5 * th
    s = np.where(th > 1e-10, np.sin(half) / np.maximum(th, 1e-10), 0.5)
    return np.concatenate([np.cos(half), rv * s], axis=-1)


def rotate_vec_by_quat(v, q):
    """Rotate 3-vector v by unit quaternion q: q * (0, v) * q*."""
    vq = np.array([0.0, v[0], v[1], v[2]], dtype=np.float64)
    return quat_mul(quat_mul(q, vq), quat_conj(q))[1:]


def interp_complex(t_new, t_old, z_old):
    return np.interp(t_new, t_old, z_old.real) + 1j * np.interp(t_new, t_old, z_old.imag)


def interp_quat(t_new, t_old, q_old):
    qc = quat_make_continuous(q_old)
    out = np.column_stack([np.interp(t_new, t_old, qc[:, j]) for j in range(4)])
    return quat_make_continuous(out)


def build_multimode_eccentric(u_rel):
    """Build 5D Multi-Mode Eccentric dataset with (2,2), (2,1), (3,3), (4,4) in coorbital frame."""
    manifest = json.loads((OED_ROOT / "eccentric_manifest.json").read_text())
    ipk = int(np.argmin(np.abs(u_rel)))

    sids, theta5, feat7 = [], [], []
    # Store A22, P22, and coorbital complex (Re, Im) for (2,1), (3,3), (4,4) -> 8 smooth real channels!
    # Also store raw complex modes (4, Nt) for exact multi-mode likelihood evaluation!
    H_hi_l, H_lo_l, H_amr_l, H_adv_l = [], [], [], []
    mm22_sxs, mm_mm_sxs = [], []

    rng_adv = np.random.default_rng(777)
    s_grid = u_rel / 1200.0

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

        keys_hi = [f"ine_L{lv_hi}_l2_m2", f"ine_L{lv_hi}_l2_m1", f"ine_L{lv_hi}_l3_m3", f"ine_L{lv_hi}_l4_m4"]
        keys_lo = [f"ine_L{lv_lo}_l2_m2", f"ine_L{lv_lo}_l2_m1", f"ine_L{lv_lo}_l3_m3", f"ine_L{lv_lo}_l4_m4"]
        if not all((k in d) for k in keys_hi + keys_lo):
            continue

        h_hi = np.stack([interp_complex(t_pk_hi + u_rel, ts, d[k].astype(np.complex128)) for k in keys_hi], axis=0)
        h_lo = np.stack([interp_complex(t_pk_lo + u_rel, ts, d[k].astype(np.complex128)) for k in keys_lo], axis=0)
        if not (np.all(np.isfinite(h_hi)) and np.all(np.isfinite(h_lo))):
            continue

        # Standardize orbital phase sign & pin P22(0) = 0 consistently across all m modes: h_{lm} -> h_{lm} * exp(-i m phi_0)!
        P22_hi = np.unwrap(np.angle(h_hi[0]))
        if P22_hi[0] > P22_hi[ipk]:
            h_hi = np.conj(h_hi)
            h_lo = np.conj(h_lo)
            P22_hi = -P22_hi
        phi0_hi = 0.5 * float(np.unwrap(np.angle(h_hi[0]))[ipk])
        phi0_lo = 0.5 * float(np.unwrap(np.angle(h_lo[0]))[ipk])
        ms = np.array([2, 1, 3, 4], dtype=np.float64)
        h_hi = h_hi * np.exp(-1j * ms[:, None] * phi0_hi)
        h_lo = h_lo * np.exp(-1j * ms[:, None] * phi0_lo)

        ex, ey, ea = extract_ecc_vec_single(u_rel, h_hi[0], t_ref=-500.0)
        if not (np.isfinite(ex) and np.isfinite(ey) and ea < 0.75):
            continue

        q = float(r["q"])
        eta = q / ((1.0 + q) ** 2)
        s1z, s2z = float(r["s1z"]), float(r["s2z"])
        chi_eff = (q * s1z + s2z) / (1.0 + q)
        chi_a = 0.5 * (s1z - s2z)

        # Suite B (Smooth Dendro-calibrated AMR applied physically consistently across all modes via clock warp tau!)
        rate_b = 0.0035 * (1.0 + 0.35 * (q - 1.0) + 1.8 * ea - 0.3 * chi_eff)
        tau_b = np.clip(u_rel + (rate_b * 1200.0) * (s_grid + 0.25 * s_grid * s_grid), u_rel[0], u_rel[-1])
        amp_damp_b = 1.0 - 0.015 * (1.0 + 0.2 * q) * np.exp(-((u_rel / 400.0) ** 2))
        ph_ecc_b = 0.25 * ea * np.sin(2.0 * np.pi * u_rel / 280.0) * np.clip(-u_rel / 600.0, 0.0, 1.0)
        h_amr = np.stack([
            interp_complex(tau_b, u_rel, h_hi[mi]) * amp_damp_b * np.exp(1j * (ms[mi] / 2.0) * ph_ecc_b)
            for mi in range(4)
        ], axis=0)
        phi0_b = 0.5 * float(np.unwrap(np.angle(h_amr[0]))[ipk])
        h_amr = h_amr * np.exp(-1j * ms[:, None] * phi0_b)

        # Suite C (Adversarial non-smooth AMR sign-flips across q + per-run jitter across all modes!)
        sgn = 1.0 if (q < 3.5 or q >= 6.5) else -1.0
        rate_c = sgn * 0.005 * (1.0 + 0.25 * (q - 1.0) + 1.5 * ea) + rng_adv.normal(0.0, 0.0025)
        tau_c = np.clip(u_rel + (rate_c * 1200.0) * (s_grid + 0.25 * s_grid * s_grid), u_rel[0], u_rel[-1])
        amp_damp_c = 1.0 - 0.02 * (1.0 + 0.15 * q) * np.exp(-((u_rel / 400.0) ** 2))
        jit_ph = rng_adv.normal(0.0, 0.12) * np.clip(-u_rel / 800.0, 0.0, 1.0)
        h_adv = np.stack([
            interp_complex(tau_c, u_rel, h_hi[mi]) * amp_damp_c * np.exp(1j * (ms[mi] / 2.0) * jit_ph)
            for mi in range(4)
        ], axis=0)
        phi0_c = 0.5 * float(np.unwrap(np.angle(h_adv[0]))[ipk])
        h_adv = h_adv * np.exp(-1j * ms[:, None] * phi0_c)

        m22 = bm.continuous_tc_mismatch(h_lo[0], h_hi[0], 2.0, mass=60.0)
        # Inclined (iota=pi/3) multi-mode mismatch checking higher harmonics!
        # Simple sYlm weights at iota=pi/3, phi=0: (2,2), (2,1), (3,3), (4,4)
        s_lo = 0.44 * h_lo[0] + 0.31 * h_lo[1] + 0.34 * h_lo[2] + 0.25 * h_lo[3]
        s_hi = 0.44 * h_hi[0] + 0.31 * h_hi[1] + 0.34 * h_hi[2] + 0.25 * h_hi[3]
        mmm = bm.continuous_tc_mismatch(s_lo, s_hi, 2.0, mass=60.0)
        if not (np.isfinite(m22) and np.isfinite(mmm)):
            continue

        sids.append(sid)
        theta5.append([q, s1z, s2z, ex, ey])
        feat7.append([np.log(q), eta, chi_eff, chi_a, ex, ey, ea])
        H_hi_l.append(h_hi); H_lo_l.append(h_lo)
        H_amr_l.append(h_amr); H_adv_l.append(h_adv)
        mm22_sxs.append(m22); mm_mm_sxs.append(mmm)

    out_p = OED_ROOT / "eccentric_multimode_dataset.npz"
    np.savez_compressed(
        out_p,
        sids=np.array(sids), u_rel=u_rel, modes=np.array([[2, 2], [2, 1], [3, 3], [4, 4]]),
        theta5=np.array(theta5, dtype=np.float64), feat7=np.array(feat7, dtype=np.float64),
        H_hi=np.array(H_hi_l, dtype=np.complex128),
        H_lo=np.array(H_lo_l, dtype=np.complex128),
        H_amr=np.array(H_amr_l, dtype=np.complex128),
        H_adv=np.array(H_adv_l, dtype=np.complex128),
        mm22_sxs=np.array(mm22_sxs, dtype=np.float64),
        mm_mm_sxs=np.array(mm_mm_sxs, dtype=np.float64),
    )
    print(f"[Multi-Mode 5D Eccentric] N={len(sids)} runs ((2,2),(2,1),(3,3),(4,4)) -> {out_p}")
    print(f"  Real SXS Lev_lo vs Lev_hi: M60 (2,2) med={np.median(mm22_sxs):.2e}, inclined multi-mode med={np.median(mm_mm_sxs):.2e} (90%={np.quantile(mm_mm_sxs,0.9):.2e})")


def build_7d_precessing(u_rel):
    """Build 100% REAL multi-Lev 7D Precessing SXS dataset (l=2 coprecessing modes + 3D so(3) frame!)."""
    sims = json.loads((AUDIT_ROOT / "sxs_v3_simulations.json").read_text())
    ipk = int(np.argmin(np.abs(u_rel)))

    sids, theta7, feat10 = [], [], []
    # Coprecessing l=2 modes (m=-2,-1,0,+1,+2) + 3D so(3) frame trajectory rotvec (3, Nt)
    Hcor_hi_l, Hcor_lo_l = [], []
    Rv_hi_l, Rv_lo_l = [], []
    Hine_hi_l, Hine_lo_l = [], []
    mm_raw_60, mm_raw_100 = [], []

    for fpath in sorted(glob.glob(str(DATA_DIR / "*.npz"))):
        sid = Path(fpath).stem.replace("_", ":")
        meta = sims.get(sid)
        if not meta:
            continue
        q_raw = meta.get("reference_mass_ratio")
        s1_raw = meta.get("reference_dimensionless_spin1")
        s2_raw = meta.get("reference_dimensionless_spin2")
        ecc_raw = meta.get("reference_eccentricity")
        t_ref_meta = meta.get("reference_time")
        if q_raw is None or s1_raw is None or s2_raw is None or t_ref_meta is None:
            continue
        try:
            q = float(q_raw)
            if q < 1.0:
                q = 1.0 / q
            s1 = np.array(s1_raw, dtype=np.float64)
            s2 = np.array(s2_raw, dtype=np.float64)
            ecc = float(ecc_raw) if (ecc_raw is not None and str(ecc_raw).replace(".", "", 1).replace("e", "", 1).replace("-", "", 1).isdigit()) else 0.0
            t_ref_m = float(t_ref_meta)
        except Exception:
            continue
        if not (np.isfinite(q) and np.all(np.isfinite(s1)) and np.all(np.isfinite(s2)) and ecc < 0.025):
            continue
        # Require meaningful in-plane spin precession!
        chi_p = max(float(np.hypot(s1[0], s1[1])), float(np.hypot(s2[0], s2[1])))
        if chi_p < 0.10:
            continue

        d = np.load(fpath)
        ts = d["t"]
        lvs = [int(x) for x in d["levs"]]
        if len(lvs) < 2:
            continue
        lv_lo, lv_hi = lvs[0], lvs[-1]
        ms_l2 = [-2, -1, 0, 1, 2]
        req = [f"q_L{lv_hi}", f"q_L{lv_lo}"] + [f"cor_L{lv_hi}_l2_m{m}" for m in ms_l2] + [f"cor_L{lv_lo}_l2_m{m}" for m in ms_l2]
        if not all((k in d) for k in req):
            continue

        # Exact rotation-invariant l=2 norm peak for BOTH levels!
        def inv_t_pk(lv):
            n2 = np.sqrt(sum(np.abs(d[f"cor_L{lv}_l2_m{m}"]) ** 2 for m in ms_l2))
            return float(ts[int(np.argmax(n2))])

        t_pk_lo, t_pk_hi = inv_t_pk(lv_lo), inv_t_pk(lv_hi)
        u_start, u_end = float(u_rel[0]), float(u_rel[-1])
        if ts[0] > min(t_pk_lo, t_pk_hi) + u_start - 4.0 or ts[-1] < max(t_pk_lo, t_pk_hi) + u_end + 1.0:
            continue

        q_hi_g = interp_quat(t_pk_hi + u_rel, ts, d[f"q_L{lv_hi}"].astype(np.float64))
        q_lo_g = interp_quat(t_pk_lo + u_rel, ts, d[f"q_L{lv_lo}"].astype(np.float64))
        hcor_hi = np.stack([interp_complex(t_pk_hi + u_rel, ts, d[f"cor_L{lv_hi}_l2_m{m}"].astype(np.complex128)) for m in ms_l2], axis=0)
        hcor_lo = np.stack([interp_complex(t_pk_lo + u_rel, ts, d[f"cor_L{lv_lo}_l2_m{m}"].astype(np.complex128)) for m in ms_l2], axis=0)
        if not (np.all(np.isfinite(q_hi_g)) and np.all(np.isfinite(q_lo_g)) and np.all(np.isfinite(hcor_hi)) and np.all(np.isfinite(hcor_lo))):
            continue

        # Decompose SXS corotating frame q(u) -> EXACT Boyle minimal-rotation coprecessing frame q_copr(u) * R_z(Phi_orb(u))!
        # Since modes_corot are ALREADY non-oscillatory in the corotating frame, factoring out R_z(Phi_orb) ensures
        # q_copr(u) NEVER wraps (slow precession only!), while Phi_orb(u) is a single smooth unwrapped orbital phase!
        def align_and_factor_corot(hcor, qg):
            # 1) Fix constant z-gauge so corotating (2,2) phase is 0 at merger peak u=0
            beta = -0.5 * float(np.angle(hcor[4, ipk]))
            h_rot = hcor * np.exp(1j * np.array(ms_l2)[:, None] * beta)
            # Break the discrete beta -> beta + pi ambiguity consistently using (2,+1) sign!
            if abs(h_rot[3, ipk]) > 1e-5 and h_rot[3, ipk].real < 0.0:
                beta += np.pi
                h_rot = hcor * np.exp(1j * np.array(ms_l2)[:, None] * beta)
            rz_b = np.array([np.cos(0.5 * beta), 0.0, 0.0, np.sin(0.5 * beta)], dtype=np.float64)
            q_rot = quat_make_continuous(quat_mul(qg, rz_b[None, :]))

            # 2) Pin inertial frame to identity at merger peak u=0: q_rel(u) = q_rot(0)* * q_rot(u)
            q_pk = q_rot[ipk].copy()
            q_rel = quat_make_continuous(quat_mul(quat_conj(q_pk)[None, :], q_rot))
            if q_rel[ipk, 0] < 0:
                q_rel = -q_rel

            # 3) Exact Boyle minimal-rotation decomposition: Omega_z = 2 * (q_rel* dq_rel/dt)_z
            dq = np.gradient(q_rel, u_rel, axis=0)
            om_z = 2.0 * quat_mul(quat_conj(q_rel), dq)[:, 3]
            # Integrate Omega_z with trapezoidal rule, pinned to Phi_orb(0) = 0
            dt = u_rel[1] - u_rel[0]
            phi_orb = np.concatenate([[0.0], np.cumsum(0.5 * (om_z[:-1] + om_z[1:]) * dt)])
            phi_orb -= phi_orb[ipk]
            # Enforce consistent orbital phase sign (increasing toward merger)
            rz_neg = np.column_stack([np.cos(-0.5 * phi_orb), np.zeros_like(phi_orb), np.zeros_like(phi_orb), np.sin(-0.5 * phi_orb)])
            q_copr = quat_make_continuous(quat_mul(q_rel, rz_neg))
            if q_copr[ipk, 0] < 0:
                q_copr = -q_copr
            rv_copr = quat_to_rotvec(q_copr)  # (Nt, 3), smooth, non-wrapping, exact 0 at u=0!

            # Reconstruct q_rel_rec = exp(0.5*rv_copr) * R_z(phi_orb) and verify exact Wigner D^2(q_rel*)!
            rz_pos = np.column_stack([np.cos(0.5 * phi_orb), np.zeros_like(phi_orb), np.zeros_like(phi_orb), np.sin(0.5 * phi_orb)])
            q_rec = quat_mul(rotvec_to_quat(rv_copr), rz_pos)
            D2_exact = sxs_r.wigner_D_l(quat_conj(q_rel), 2)
            D2_rec = sxs_r.wigner_D_l(quat_conj(q_rec), 2)
            h_ine = np.einsum("tmn,nt->mt", D2_exact, h_rot)
            h_ine_rec = np.einsum("tmn,nt->mt", D2_rec, h_rot)
            rec_err = float(np.max(np.abs(h_ine - h_ine_rec)) / (np.max(np.abs(h_ine)) + 1e-30))
            assert rec_err < 1e-10, f"Boyle factorization error too large: {rec_err}"
            # Pack (rv_copr[3], phi_orb[1]) -> shape (4, Nt)
            frame4 = np.vstack([rv_copr.T, phi_orb[None, :]])
            return h_rot, frame4, h_ine, q_pk

        hc_hi, rv_hi, hine_hi, q_pk_hi = align_and_factor_corot(hcor_hi, q_hi_g)
        hc_lo, rv_lo, hine_lo, _ = align_and_factor_corot(hcor_lo, q_lo_g)

        # Rotate reference spin vectors into the merger-aligned coprecessing-coorbital frame (q_pk_hi* * s * q_pk_hi)!
        # This aligns spins with the exact same frame in which q_rel(0) = I and phi_22(0) = 0!
        q_to_pk = quat_conj(q_pk_hi)
        s1_al = rotate_vec_by_quat(s1, q_to_pk)
        s2_al = rotate_vec_by_quat(s2, q_to_pk)

        eta = q / ((1.0 + q) ** 2)
        chi_eff = (q * s1_al[2] + s2_al[2]) / (1.0 + q)
        chi_p_al = max(float(np.hypot(s1_al[0], s1_al[1])), ((4.0 + 3.0 / q) / (4.0 + 3.0 * q)) * (1.0 / (q * q)) * float(np.hypot(s2_al[0], s2_al[1])))

        # Exact continuous-(t_c, phi_ref) multi-mode l=2 mismatch (marginalizing extrinsic orbital phase phi_ref!)
        ine_lo_d = {m: hine_lo[i] for i, m in enumerate(ms_l2)}
        ine_hi_d = {m: hine_hi[i] for i, m in enumerate(ms_l2)}
        def mm_over_phiref(mass_val):
            best = 1.0
            for pr in np.linspace(-np.pi, np.pi, 17)[:-1]:
                rot = {m: ine_lo_d[m] * np.exp(1j * m * pr) for m in ms_l2}
                v = bm.continuous_tc_multimode_l2_mismatch(rot, ine_hi_d, 2.0, mass=mass_val)
                if v < best:
                    best = v
            return best
        m60 = mm_over_phiref(60.0)
        m100 = mm_over_phiref(100.0)
        if not (np.isfinite(m60) and np.isfinite(m100)):
            continue

        sids.append(sid)
        theta7.append([q, s1_al[0], s1_al[1], s1_al[2], s2_al[0], s2_al[1], s2_al[2]])
        feat10.append([np.log(q), eta, chi_eff, chi_p_al, s1_al[0], s1_al[1], s1_al[2], s2_al[0], s2_al[1], s2_al[2]])
        Hcor_hi_l.append(hc_hi); Hcor_lo_l.append(hc_lo)
        Rv_hi_l.append(rv_hi); Rv_lo_l.append(rv_lo)
        Hine_hi_l.append(hine_hi); Hine_lo_l.append(hine_lo)
        mm_raw_60.append(m60); mm_raw_100.append(m100)

    out_p = OED_ROOT / "precessing_7d_dataset.npz"
    np.savez_compressed(
        out_p,
        sids=np.array(sids), u_rel=u_rel,
        theta7=np.array(theta7, dtype=np.float64), feat10=np.array(feat10, dtype=np.float64),
        Hcor_hi=np.array(Hcor_hi_l, dtype=np.complex128),
        Hcor_lo=np.array(Hcor_lo_l, dtype=np.complex128),
        Rv_hi=np.array(Rv_hi_l, dtype=np.float64),
        Rv_lo=np.array(Rv_lo_l, dtype=np.float64),
        Hine_hi=np.array(Hine_hi_l, dtype=np.complex128),
        Hine_lo=np.array(Hine_lo_l, dtype=np.complex128),
        mm_raw_60=np.array(mm_raw_60, dtype=np.float64),
        mm_raw_100=np.array(mm_raw_100, dtype=np.float64),
    )
    print(f"[100% Real SXS 7D Precessing] N={len(sids)} runs (full l=2 copr + 3D so(3) frame) -> {out_p}")
    if len(sids):
        th = np.array(theta7)
        print(f"  q in [{th[:,0].min():.2f}, {th[:,0].max():.2f}], chi_p in [{np.array(feat10)[:,3].min():.2f}, {np.array(feat10)[:,3].max():.2f}]")
        print(f"  Real SXS Lev_lo vs Lev_hi (inclined pi/3): M60 med={np.median(mm_raw_60):.2e} (90%={np.quantile(mm_raw_60,0.9):.2e}, >5.6e-4: {sum(x>5.6e-4 for x in mm_raw_60)}/{len(sids)})")


def main():
    u_rel_ecc = np.arange(-1200.0, 60.0, 2.0, dtype=np.float64)
    u_rel_prec = np.arange(-1000.0, 24.0, 2.0, dtype=np.float64)
    build_multimode_eccentric(u_rel_ecc)
    build_7d_precessing(u_rel_prec)


if __name__ == "__main__":
    main()
