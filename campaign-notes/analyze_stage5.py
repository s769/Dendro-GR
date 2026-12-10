#!/usr/bin/env python3
"""Stage 5 Frontier Dendro-GR Analysis Suite:
  - Experiment 5A: Eccentric IMR ladder (q=2, D=6.5 M, pt_scale in {1.00, 0.96, 0.92, 0.88})
      * 1-clock vs 2-clock & higher-mode (3,3), (4,4) transfer
      * Held-out LOO eccentricity interpolation: Raw Coarse vs Peak-Aligned Fine-only GP vs Clock-GP
      * Stage 3 Full-IMR Bayesian Inference of eccentricity (aLIGO O4 M=100 M_sun, SNR=30)
  - Experiment 5B: Precessing 3D IMR ladder (q=2, D=6.5 M, |chi|=0.6, theta_S in {0, 45, 90, 135 deg})
      * Exact Boyle quadrupole-aligned minimal-rotation coprecessing frame extraction from Dendro Psi4_{2,m}
      * Raw Coarse vs 1D Clock-only vs Clock + SO(3) Frame Correction across all m = -2..+2
      * Held-out LOO tilt-angle theta_S interpolation: Raw Coarse vs Fine-only GP vs Clock+SO(3) GP
      * Stage 3 Full-IMR Bayesian Inference of spin tilt theta_S (aLIGO O4 M=100 M_sun, SNR=30)
"""
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/campaign-notes")
import analyze_stage2 as s2
import run_stage3_inference as s3
import sxs_rpdmb_reader as rpdmb
import audit_sxs_clocks as asc

STAGE4_RUNS = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/stage4/runs")
STAGE5_RUNS = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/stage5/runs")
OUT_DIR = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/stage5")
RADII = [50.0, 60.0, 70.0, 80.0, 90.0, 100.0]


def load_dendro_mode(run_dir: Path, ell: int, m: int, r_idx: int = 0):
    """Load Dendro-GR dgr_GW_l{ell}_m{m}.dat cleanly (deduplicated monotonic time)."""
    p = run_dir / "dat" / f"dgr_GW_l{ell}_m{m}.dat"
    if not p.exists():
        return None, None
    t_list, z_list = [], []
    with p.open("r") as f:
        f.readline()
        for line in f:
            parts = line.split()
            if len(parts) <= 2 + r_idx:
                continue
            t_list.append(float(parts[1]))
            tok = parts[2 + r_idx].strip("()")
            re_s, im_s = tok.split(",")
            z_list.append(complex(float(re_s), float(im_s)))
    if len(t_list) < 20:
        return None, None
    t = np.asarray(t_list, dtype=np.float64)
    vals = np.asarray(z_list, dtype=np.complex128)
    _, idx = np.unique(t, return_index=True)
    t, vals = t[idx], vals[idx]
    r = RADII[r_idx]
    rstar = r + 2.0 * np.log(r / 2.0 - 1.0)
    return t - rstar, r * vals


def load_bh_info(run_dir: Path):
    p = run_dir / "dat" / "dgr_BHLocations.dat"
    if not p.exists():
        return None
    arr = np.loadtxt(p, skiprows=1)
    if arr.ndim == 1:
        arr = arr[None, :]
    _, idx = np.unique(arr[:, 1], return_index=True)
    arr = arr[idx]
    t = arr[:, 1]
    sep = np.sqrt((arr[:, 2] - arr[:, 5]) ** 2 + (arr[:, 3] - arr[:, 6]) ** 2 + (arr[:, 4] - arr[:, 7]) ** 2)
    im = np.where(sep < 0.1)[0]
    t_mrg = float(t[im[0]]) if len(im) else np.nan
    return {"t_end": float(t[-1]), "t_mrg": t_mrg, "t": t, "sep": sep}


def interp_c(u_src, z_src, u_dst):
    return np.interp(u_dst, u_src, z_src.real) + 1j * np.interp(u_dst, u_src, z_src.imag)


# ---------------------------------------------------------------------------
# Boyle (2011, 2013) Quadrupole-Aligned Minimal-Rotation Coprecessing Frame
# ---------------------------------------------------------------------------

def build_L_matrices_l2():
    """Exact 5x5 angular momentum operators L_x, L_y, L_z in l=2, m=(-2,-1,0,1,2) basis."""
    ms = np.array([-2, -1, 0, 1, 2], dtype=np.float64)
    Lz = np.diag(ms).astype(np.complex128)
    Lp = np.zeros((5, 5), dtype=np.complex128)
    Lm = np.zeros((5, 5), dtype=np.complex128)
    for i, m in enumerate(ms):
        if m < 2:
            Lp[i + 1, i] = np.sqrt(6.0 - m * (m + 1.0))
        if m > -2:
            Lm[i - 1, i] = np.sqrt(6.0 - m * (m - 1.0))
    Lx = 0.5 * (Lp + Lm)
    Ly = -0.5j * (Lp - Lm)
    return Lx, Ly, Lz


def extract_coprecessing_frame_l2(ug, h_ine_l2):
    """Extract minimal-rotation coprecessing quaternion q_frame(u) and coprecessing modes h_cop(u)
    purely from inertial l=2 modes h_ine_l2 = {m: complex array (N,)}!
    Convention matches sxs_rpdmb_reader: h_ine = D^2(q_frame^*) @ h_cop, so h_cop = D^2(q_frame) @ h_ine.
    """
    N = len(ug)
    dt = float(ug[1] - ug[0])
    ms = [-2, -1, 0, 1, 2]
    H = np.column_stack([h_ine_l2[m] for m in ms])  # (N, 5)
    Lx, Ly, Lz = build_L_matrices_l2()
    Ls = [Lx, Ly, Lz]
    # Symmetrized <L_a L_b> tensor at each time step (real symmetric 3x3)
    Lab = [[0.5 * (Ls[a] @ Ls[b] + Ls[b] @ Ls[a]) for b in range(3)] for a in range(3)]

    z_axes = np.zeros((N, 3), dtype=np.float64)
    for i in range(N):
        v = H[i]
        nrm = float(np.vdot(v, v).real)
        if nrm < 1e-24:
            z_axes[i] = z_axes[i - 1] if i > 0 else np.array([0.0, 0.0, 1.0])
            continue
        M = np.zeros((3, 3), dtype=np.float64)
        for a in range(3):
            for b in range(a, 3):
                val = float(np.vdot(v, Lab[a][b] @ v).real) / nrm
                M[a, b] = M[b, a] = val
        evals, evecs = np.linalg.eigh(M)
        z = evecs[:, 2]  # dominant principal axis (largest eigenvalue)
        # Disambiguate sign using <L> direction (or continuity with previous step)
        Lvec = np.array([float(np.vdot(v, Ls[a] @ v).real) for a in range(3)])
        if i == 0:
            if float(np.dot(z, Lvec)) < 0.0:
                z = -z
        else:
            if float(np.dot(z, z_axes[i - 1])) < 0.0:
                z = -z
        z_axes[i] = z / (np.linalg.norm(z) + 1e-30)

    # Integrate minimal-rotation frame q_cop(t) starting from z_axes[0]:
    # R(t) maps body z_hat -> z_axes[t], with minimal rotation omega_z = 0 in body frame:
    # Step-by-step parallel transport: dq_step rotates z_axes[i-1] to z_axes[i] along shortest geodesic!
    # Wait: match SXS convention where h_ine = D(q^*) h_cop <=> h_cop = D(q) h_ine!
    # Check active vector rotation: v_ine = R(q) v_cop -> if R(q) e_z = z_axis, then rotating h_ine by q^*?
    # Let's build R_mat(t) (columns = [e_x(t), e_y(t), z_axes(t)]) via parallel transport, then convert SO(3)->SU(2)!
    def mat_to_quat(R):
        # Standard Shepperd conversion for 3x3 orthogonal matrix R
        tr = R[0, 0] + R[1, 1] + R[2, 2]
        if tr > 0:
            s = 0.5 / np.sqrt(tr + 1.0)
            w = 0.25 / s
            x = (R[2, 1] - R[1, 2]) * s
            y = (R[0, 2] - R[2, 0]) * s
            z = (R[1, 0] - R[0, 1]) * s
        elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            w = (R[2, 1] - R[1, 2]) / s
            x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s
            z = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            w = (R[0, 2] - R[2, 0]) / s
            x = (R[0, 1] + R[1, 0]) / s
            y = 0.25 * s
            z = (R[1, 2] + R[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            w = (R[1, 0] - R[0, 1]) / s
            x = (R[0, 2] + R[2, 0]) / s
            y = (R[1, 2] + R[2, 1]) / s
            z = 0.25 * s
        q = np.array([w, x, y, z], dtype=np.float64)
        return q / np.linalg.norm(q)

    # Construct initial orthonormal triad [ex0, ey0, z0]
    z0 = z_axes[0]
    ref = np.array([1.0, 0.0, 0.0]) if abs(z0[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    ex = ref - np.dot(ref, z0) * z0
    ex /= np.linalg.norm(ex)
    ey = np.cross(z0, ex)
    R_cur = np.column_stack([ex, ey, z0])

    q_arr = np.zeros((N, 4), dtype=np.float64)
    q_arr[0] = mat_to_quat(R_cur)
    for i in range(1, N):
        za, zb = z_axes[i - 1], z_axes[i]
        c = np.clip(float(np.dot(za, zb)), -1.0, 1.0)
        v = np.cross(za, zb)
        s = float(np.linalg.norm(v))
        if s > 1e-12:
            axis = v / s
            ang = np.arctan2(s, c)
            K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
            dR = np.eye(3) + np.sin(ang) * K + (1.0 - np.cos(ang)) * (K @ K)
            R_cur = dR @ R_cur
        q = mat_to_quat(R_cur)
        if float(np.dot(q, q_arr[i - 1])) < 0.0:
            q = -q
        q_arr[i] = q

    # Check which sign (q_arr vs q_arr^*) maximizes |h_cop_{2,2}|^2 + |h_cop_{2,-2}|^2!
    h_try1 = np.einsum("nij,nj->ni", rpdmb.wigner_D_l(q_arr, 2), H)
    h_try2 = np.einsum("nij,nj->ni", rpdmb.wigner_D_l(rpdmb.quat_conj(q_arr), 2), H)
    p1 = float(np.sum(np.abs(h_try1[:, 0]) ** 2 + np.abs(h_try1[:, 4]) ** 2))
    p2 = float(np.sum(np.abs(h_try2[:, 0]) ** 2 + np.abs(h_try2[:, 4]) ** 2))
    if p1 >= p2:
        q_frame = q_arr
        h_cop = h_try1
    else:
        q_frame = rpdmb.quat_conj(q_arr)
        h_cop = h_try2
    # Wait: verify exact inverse: D(q_frame^*) @ h_cop == H!
    return q_frame, {m: h_cop[:, i] for i, m in enumerate(ms)}, z_axes


# ---------------------------------------------------------------------------
# Experiment 5A: Eccentric IMR Ladder Analysis + Bayesian Inference of e
# ---------------------------------------------------------------------------

def analyze_5A_eccentric():
    print("\n" + "=" * 98)
    print("EXPERIMENT 5A: DENDRO-GR ECCENTRIC IMR LADDER (q=2, D=6.5 M, L15_14 -> L16_14)")
    print("=" * 98)
    specs = [
        ("e00 (pt=1.00)", 1.00, STAGE4_RUNS / "4B_q2p00_L15_14", STAGE4_RUNS / "4B_q2p00_L16_14"),
        ("e04 (pt=0.96)", 0.96, STAGE5_RUNS / "5A_q2_e04_L15_14", STAGE5_RUNS / "5A_q2_e04_L16_14"),
        ("e08 (pt=0.92)", 0.92, STAGE5_RUNS / "5A_q2_e08_L15_14", STAGE5_RUNS / "5A_q2_e08_L16_14"),
        ("e12 (pt=0.88)", 0.88, STAGE5_RUNS / "5A_q2_e12_L15_14", STAGE5_RUNS / "5A_q2_e12_L16_14"),
    ]
    ready = []
    for label, pt_s, d_lo, d_hi in specs:
        bh_lo = load_bh_info(d_lo)
        bh_hi = load_bh_info(d_hi)
        if bh_lo is None or bh_hi is None:
            print(f"  {label}: missing BHLocations")
            continue
        ok_imr = (not np.isnan(bh_lo["t_mrg"])) and (not np.isnan(bh_hi["t_mrg"])) and (bh_hi["t_end"] > bh_hi["t_mrg"] + 95.0) and (bh_lo["t_end"] > bh_lo["t_mrg"] + 95.0)
        print(f"  {label:14s}: lo t_mrg={bh_lo['t_mrg']:6.2f} (t_end={bh_lo['t_end']:5.1f}) | hi t_mrg={bh_hi['t_mrg']:6.2f} (t_end={bh_hi['t_end']:5.1f}) | IMR ready={ok_imr}")
        if ok_imr:
            ready.append((label, pt_s, d_lo, d_hi, bh_lo, bh_hi))

    if not ready:
        print("  No 5A eccentric pairs IMR-ready yet.")
        return {}

    dt = 0.25
    out = {}
    for label, pt_s, d_lo, d_hi, bh_lo, bh_hi in ready:
        u_lo, p_lo = load_dendro_mode(d_lo, 2, 2, r_idx=0)
        u_hi, p_hi = load_dendro_mode(d_hi, 2, 2, r_idx=0)
        m_lo = u_lo > 45.0
        m_hi = u_hi > 45.0
        upk_lo = float(u_lo[m_lo][np.argmax(np.abs(p_lo[m_lo]))])
        upk_hi = float(u_hi[m_hi][np.argmax(np.abs(p_hi[m_hi]))])
        dt_pk = upk_lo - upk_hi
        u0 = max(45.0, float(u_lo[0]) - dt_pk + 5.0)
        u1 = min(upk_hi + 48.0, float(u_hi[-1]) - 3.0, float(u_lo[-1]) - dt_pk - 3.0)
        ug = np.arange(u0, u1, dt)

        # Direct Psi4 (no FFI edge artifacts) + FFI strain
        p_hi_g = interp_c(u_hi, p_hi, ug)
        p_lo_pk = interp_c(u_lo, p_lo, ug + dt_pk)
        c1, phi0, tau1, pm1, c_phi, c_A, pm2 = asc.fit_eccentric_2clock(u_lo, p_lo, ug, p_hi_g, deg=3)
        mm_raw = s2.mismatch(p_lo_pk, p_hi_g, dt)
        mm_1c = s2.mismatch(pm1, p_hi_g, dt)
        mm_2c = s2.mismatch(pm2, p_hi_g, dt)
        # Strain FFI on MATCHED common u-length (prevents FFI Tukey boundary artifact when lo ran longer than hi!)
        f0 = 0.015
        u_ffi_end = min(float(u_hi[-1]), float(u_lo[-1]) - dt_pk)
        u_ffi_start = max(30.0, float(u_hi[0]), float(u_lo[0]) - dt_pk)
        uh_u = np.arange(u_ffi_start, u_ffi_end, dt)
        ul_u = uh_u + dt_pk
        hl_u = s2.to_strain(interp_c(u_lo, p_lo, ul_u), dt, f0)
        hh_u = s2.to_strain(interp_c(u_hi, p_hi, uh_u), dt, f0)
        hh_g = interp_c(uh_u, hh_u, ug)
        hl_pk = interp_c(ul_u, hl_u, ug + dt_pk)
        hl_1c = s2.apply_clock(ul_u, hl_u, ug, tau1) * np.exp(-1j * phi0)
        mm_raw_h = s2.mismatch(hl_pk, hh_g, dt, mass=100.0)
        mm_1c_h = s2.mismatch(hl_1c, hh_g, dt, mass=100.0)
        # Higher modes (3,3) and (4,4) with SAME (2,2) clock!
        hm_res = {}
        for (ell, m) in ((3, 3), (4, 4)):
            ulm, plm = load_dendro_mode(d_lo, ell, m, r_idx=0)
            uhm, phm = load_dendro_mode(d_hi, ell, m, r_idx=0)
            phm_g = interp_c(uhm, phm, ug)
            plm_pk = interp_c(ulm, plm, ug + dt_pk)
            plm_ck = s2.apply_clock(ulm, plm, ug, tau1) * np.exp(-1j * (m / 2.0) * phi0)
            hm_res[f"{ell},{m}"] = (s2.mismatch(plm_pk, phm_g, dt), s2.mismatch(plm_ck, phm_g, dt))
        print(f"  {label:14s} [u={u0:.0f}..{u1:.0f}, dt_pk={dt_pk:+.2f}M]: Psi4(2,2) raw={mm_raw:.2e} -> 1clk={mm_1c:.2e} ({mm_raw/max(mm_1c,1e-15):.1f}x) -> 2clk={mm_2c:.2e} | M100: {mm_raw_h:.2e}->{mm_1c_h:.2e} ({mm_raw_h/max(mm_1c_h,1e-15):.1f}x) | (3,3): {hm_res['3,3'][0]:.2e}->{hm_res['3,3'][1]:.2e} | (4,4): {hm_res['4,4'][0]:.2e}->{hm_res['4,4'][1]:.2e}")
        out[label] = {
            "pt_scale": pt_s, "upk_lo": upk_lo, "upk_hi": upk_hi, "dt_pk": dt_pk,
            "c1": c1.tolist(), "phi0": phi0, "mm_raw": mm_raw, "mm_1c": mm_1c, "mm_2c": mm_2c,
            "mm_raw_M100": mm_raw_h, "mm_1c_M100": mm_1c_h,
            "hm": {k: list(v) for k, v in hm_res.items()},
        }

    # If >= 3 eccentric pairs are IMR-ready, run strict LOO interpolation & Stage 3 Bayesian inference!
    if len(ready) >= 3:
        print("\n  [5A HELD-OUT LOO ECCENTRICITY INTERPOLATION: Raw Coarse vs Fine-only GP vs Clock-GP]")
        # Extract uniform peak-aligned strain waveforms for all ready points on common u_rel in [-60, +45] M
        u_rel = np.arange(-55.0, 45.0, dt)
        pts = np.array([x[1] for x in ready])
        wf_lo, wf_hi, c_lin, c_cub, dtpks = [], [], [], [], []
        for label, pt_s, d_lo, d_hi, _, _ in ready:
            u_lo, p_lo = load_dendro_mode(d_lo, 2, 2, r_idx=0)
            u_hi, p_hi = load_dendro_mode(d_hi, 2, 2, r_idx=0)
            ul_u = np.arange(max(30.0, float(u_lo[0])), float(u_lo[-1]), dt)
            uh_u = np.arange(max(30.0, float(u_hi[0])), float(u_hi[-1]), dt)
            hl_u = s2.to_strain(interp_c(u_lo, p_lo, ul_u), dt, 0.015)
            hh_u = s2.to_strain(interp_c(u_hi, p_hi, uh_u), dt, 0.015)
            upk_l = float(ul_u[ul_u > 45.0][np.argmax(np.abs(hl_u[ul_u > 45.0]))])
            upk_h = float(uh_u[uh_u > 45.0][np.argmax(np.abs(hh_u[uh_u > 45.0]))])
            hh_r = interp_c(uh_u - upk_h, hh_u, u_rel)
            hl_r = interp_c(ul_u - upk_l, hl_u, u_rel)
            wf_lo.append((ul_u - upk_l, hl_u, hl_r))
            wf_hi.append(hh_r)
            c1_l, _, _, _ = asc.fit_sxs_clock_strain(ul_u - upk_l, hl_u, u_rel, hh_r, deg=1, amp_weight=0.15)
            c3_l, _, _, _ = asc.fit_sxs_clock_strain(ul_u - upk_l, hl_u, u_rel, hh_r, deg=3, amp_weight=0.15)
            c_lin.append(c1_l); c_cub.append(c3_l); dtpks.append(upk_l - upk_h)
        c_lin = np.array(c_lin); c_cub = np.array(c_cub)
        x_rel = 2.0 * (u_rel - u_rel[0]) / (u_rel[-1] - u_rel[0]) - 1.0
        B1, B3 = s2.legendre_basis(x_rel, 1), s2.legendre_basis(x_rel, 3)

        # Peak-aligned fine amplitude & unwrapped phase for Fine-only GP baseline
        A_hi = np.array([np.abs(h) for h in wf_hi])
        P_hi = np.array([np.unwrap(np.angle(h)) - np.unwrap(np.angle(h))[np.argmin(np.abs(u_rel))] for h in wf_hi])

        out["loo"] = {}
        for i in range(1, len(ready) - 1):  # interior held-out points
            tr = [j for j in range(len(ready)) if j != i]
            Xtr = pts[tr, None]; Xte = pts[i : i + 1, None]
            # Fine-only GP
            Ap = np.column_stack([s2.gp_fit_predict(Xtr, A_hi[tr, k], Xte)[0] for k in range(len(u_rel))])[0]
            Pp = np.column_stack([s2.gp_fit_predict(Xtr, P_hi[tr, k], Xte)[0] for k in range(len(u_rel))])[0]
            h_fine_gp = np.maximum(Ap, 0.0) * np.exp(1j * Pp)
            # Clock-GP (deg=1 and deg=3)
            c1p = np.array([s2.gp_fit_predict(Xtr, c_lin[tr, k], Xte)[0][0] for k in range(2)])
            c3p = np.array([s2.gp_fit_predict(Xtr, c_cub[tr, k], Xte)[0][0] for k in range(4)])
            ul_r, hl_u, hl_r = wf_lo[i]
            h_clk1 = s2.apply_clock(ul_r, hl_u, u_rel, u_rel + c1p @ B1)
            h_clk3 = s2.apply_clock(ul_r, hl_u, u_rel, u_rel + c3p @ B3)
            mm_r = s2.mismatch(hl_r, wf_hi[i], dt, mass=100.0)
            mm_f = s2.mismatch(h_fine_gp, wf_hi[i], dt, mass=100.0)
            mm_1 = s2.mismatch(h_clk1, wf_hi[i], dt, mass=100.0)
            mm_3 = s2.mismatch(h_clk3, wf_hi[i], dt, mass=100.0)
            lbl = ready[i][0]
            print(f"    Held-out {lbl:14s} (M100): Raw={mm_r:.2e} | Fine-only GP={mm_f:.2e} | Clock-GP(deg1)={mm_1:.2e} | Clock-GP(deg3)={mm_3:.2e}")
            out["loo"][lbl] = {"raw_M100": mm_r, "fine_gp_M100": mm_f, "clk1_gp_M100": mm_1, "clk3_gp_M100": mm_3}

        # Stage 3 Full-IMR Bayesian Inference over pt_scale (eccentricity) at aLIGO M100, SNR=30!
        hold_i = 1
        print(f"\n  [5A STAGE 3 IMR BAYESIAN INFERENCE (inj {ready[hold_i][0]}, aLIGO M100, SNR=30)]")
        pt_grid = np.linspace(float(np.min(pts)), float(np.max(pts)), 81)
        h_data = wf_hi[hold_i]
        A_lo_all = np.array([np.abs(x[2]) for x in wf_lo])
        P_lo_all = np.array([np.unwrap(np.angle(x[2])) - np.unwrap(np.angle(x[2]))[np.argmin(np.abs(u_rel))] for x in wf_lo])
        X_all, X_g = pts[:, None], pt_grid[:, None]
        A_or = np.column_stack([s2.gp_fit_predict(X_all, A_hi[:, k], X_g)[0] for k in range(len(u_rel))])
        P_or = np.column_stack([s2.gp_fit_predict(X_all, P_hi[:, k], X_g)[0] for k in range(len(u_rel))])
        A_co = np.column_stack([s2.gp_fit_predict(X_all, A_lo_all[:, k], X_g)[0] for k in range(len(u_rel))])
        P_co = np.column_stack([s2.gp_fit_predict(X_all, P_lo_all[:, k], X_g)[0] for k in range(len(u_rel))])
        lp_or = np.array([s3.log_like_marg_t_phi_d(h_data, np.maximum(A_or[g], 0) * np.exp(1j * P_or[g]), dt, 30.0, 100.0)[0] for g in range(len(pt_grid))])
        lp_co = np.array([s3.log_like_marg_t_phi_d(h_data, np.maximum(A_co[g], 0) * np.exp(1j * P_co[g]), dt, 30.0, 100.0)[0] for g in range(len(pt_grid))])

        anc = [j for j in range(len(ready)) if j != hold_i]
        X_tr = pts[anc, None]
        A_fg = np.column_stack([s2.gp_fit_predict(X_tr, A_hi[anc, k], X_g)[0] for k in range(len(u_rel))])
        P_fg = np.column_stack([s2.gp_fit_predict(X_tr, P_hi[anc, k], X_g)[0] for k in range(len(u_rel))])
        lp_fg = np.array([s3.log_like_marg_t_phi_d(h_data, np.maximum(A_fg[g], 0) * np.exp(1j * P_fg[g]), dt, 30.0, 100.0)[0] for g in range(len(pt_grid))])
        c_gp_g = np.column_stack([s2.gp_fit_predict(X_tr, c_cub[anc, k], X_g)[0] for k in range(4)])
        lp_ck = []
        for g in range(len(pt_grid)):
            h_cg = np.maximum(A_co[g], 0) * np.exp(1j * P_co[g])
            h_mg = s2.apply_clock(u_rel, h_cg, u_rel, u_rel + c_gp_g[g] @ B3)
            lp_ck.append(s3.log_like_marg_t_phi_d(h_data, h_mg, dt, 30.0, 100.0)[0])
        lp_ck = np.array(lp_ck)
        out["bayesian"] = {}
        for lbl_b, lp in [("Oracle Fine", lp_or), ("Coarse-only (0f)", lp_co), (f"Fine-only GP ({len(anc)}f)", lp_fg), (f"Clock-GP ({len(anc)}f)", lp_ck)]:
            pm = s3.posterior_metrics(pt_grid, lp, lp_or, pts[hold_i])
            print(f"    {lbl_b:26s} | mu={pm['mu']:+.4f} +/- {pm['std']:.4f} | bias={pm['std_bias']:+.2f}s | D_KL={pm['kl']:.3e}")
            out["bayesian"][lbl_b] = pm
    return out


# ---------------------------------------------------------------------------
# Experiment 5B: Precessing 3D IMR Ladder Analysis (Clock + SO(3))
# ---------------------------------------------------------------------------

def analyze_5B_precessing():
    print("\n" + "=" * 98)
    print("EXPERIMENT 5B: DENDRO-GR PRECESSING 3D IMR LADDER (q=2, D=6.5 M, |chi|=0.6, L15_14 -> L16_14)")
    print("=" * 98)
    specs = [
        ("p000 (0 deg)",   0.0,   STAGE4_RUNS / "4B_q2p00_cp0p6_L15_14", STAGE4_RUNS / "4B_q2p00_cp0p6_L16_14"),
        ("p045 (45 deg)",  45.0,  STAGE5_RUNS / "5B_q2_p045_L15_14",     STAGE5_RUNS / "5B_q2_p045_L16_14"),
        ("p090 (90 deg)",  90.0,  STAGE5_RUNS / "5B_q2_p090_L15_14",     STAGE5_RUNS / "5B_q2_p090_L16_14"),
        ("p135 (135 deg)", 135.0, STAGE5_RUNS / "5B_q2_p135_L15_14",     STAGE5_RUNS / "5B_q2_p135_L16_14"),
    ]
    ready = []
    for label, th_deg, d_lo, d_hi in specs:
        bh_lo = load_bh_info(d_lo)
        bh_hi = load_bh_info(d_hi)
        if bh_lo is None or bh_hi is None:
            print(f"  {label:15s}: not started yet")
            continue
        ok_imr = (not np.isnan(bh_lo["t_mrg"])) and (not np.isnan(bh_hi["t_mrg"])) and (bh_hi["t_end"] > bh_hi["t_mrg"] + 95.0) and (bh_lo["t_end"] > bh_lo["t_mrg"] + 95.0)
        print(f"  {label:15s}: lo t_mrg={bh_lo['t_mrg']:6.2f} (t_end={bh_lo['t_end']:5.1f}) | hi t_mrg={bh_hi['t_mrg']:6.2f} (t_end={bh_hi['t_end']:5.1f}) | IMR ready={ok_imr}")
        if ok_imr:
            ready.append((label, th_deg, d_lo, d_hi))

    if len(ready) <= 1:
        print("  Waiting for tilted 5B precessing runs (p045/p090/p135) to complete IMR.")
        return {}

    dt = 0.25
    ms = [-2, -1, 0, 1, 2]
    out = {}
    for label, th_deg, d_lo, d_hi in ready:
        # Load all m = -2..+2 modes
        lo_m, hi_m = {}, {}
        for m in ms:
            u_lo, p_lo = load_dendro_mode(d_lo, 2, m, r_idx=0)
            u_hi, p_hi = load_dendro_mode(d_hi, 2, m, r_idx=0)
            lo_m[m] = (u_lo, p_lo)
            hi_m[m] = (u_hi, p_hi)
        # Frame-invariant l=2 norm to find peak times
        u_lo0 = lo_m[2][0]; u_hi0 = hi_m[2][0]
        ul_u = np.arange(max(35.0, float(u_lo0[0])), float(u_lo0[-1]), dt)
        uh_u = np.arange(max(35.0, float(u_hi0[0])), float(u_hi0[-1]), dt)
        ine_lo_u = {m: interp_c(lo_m[m][0], lo_m[m][1], ul_u) for m in ms}
        ine_hi_u = {m: interp_c(hi_m[m][0], hi_m[m][1], uh_u) for m in ms}
        n2_lo = np.sqrt(sum(np.abs(ine_lo_u[m]) ** 2 for m in ms))
        n2_hi = np.sqrt(sum(np.abs(ine_hi_u[m]) ** 2 for m in ms))
        upk_lo = float(ul_u[ul_u > 45.0][np.argmax(n2_lo[ul_u > 45.0])])
        upk_hi = float(uh_u[uh_u > 45.0][np.argmax(n2_hi[uh_u > 45.0])])
        dt_pk = upk_lo - upk_hi
        u0 = max(48.0, float(ul_u[0]) - dt_pk + 5.0)
        u1 = min(upk_hi + 48.0, float(uh_u[-1]) - 3.0, float(ul_u[-1]) - dt_pk - 3.0)
        ug = np.arange(u0, u1, dt)

        # Extract exact minimal-rotation coprecessing frames for lo and hi
        q_lo, cop_lo, z_lo = extract_coprecessing_frame_l2(ul_u, ine_lo_u)
        q_hi, cop_hi, z_hi = extract_coprecessing_frame_l2(uh_u, ine_hi_u)
        # Fit orbital clock tau(u) on coprecessing (2,2) + |omega_orb| carrier!
        h_lo_c = cop_lo[2]; h_hi_c = cop_hi[2]
        h_hi_cg = interp_c(uh_u, h_hi_c, ug)
        c_orb, phi0_orb, tau, _ = asc.fit_sxs_clock_strain(ul_u, h_lo_c, ug, h_hi_cg, deg=3, amp_weight=0.2)

        # Warp coprecessing modes & q_lo by tau(u), then fit deg=3 SO(3) body-frame residual!
        def interp_q_u(ts_q, qs, te):
            q = qs.copy()
            dots = np.sum(q[1:] * q[:-1], axis=1)
            q[1:] *= np.cumprod(np.where(dots < 0, -1.0, 1.0))[:, None]
            qo = np.column_stack([np.interp(te, ts_q, q[:, k]) for k in range(4)])
            return qo / np.linalg.norm(qo, axis=1, keepdims=True)

        q_hi_g = interp_q_u(uh_u, q_hi, ug)
        q_lo_w = interp_q_u(ul_u, q_lo, tau)
        cor_w = np.column_stack([s2.apply_clock(ul_u, cop_lo[m], ug, tau) * np.exp(-1j * (m / 2.0) * phi0_orb) for m in ms])
        # Align constant z-gauge between cor_w and cop_hi_g (exact invariance!)
        cor_hi_g = np.column_stack([interp_c(uh_u, cop_hi[m], ug) for m in ms])
        ipk_g = int(np.argmin(np.abs(ug - upk_hi)))
        b0 = 0.5 * float(np.angle(cor_hi_g[ipk_g, 4] / (cor_w[ipk_g, 4] + 1e-30)))
        ms_arr = np.array(ms)
        best_b = min((b0, b0 + np.pi), key=lambda b: float(np.linalg.norm(cor_w * np.exp(1j * ms_arr[None, :] * b) - cor_hi_g)))
        cor_w_al = cor_w * np.exp(1j * ms_arr[None, :] * best_b)
        qz = rpdmb.quat_exp_vec(np.array([[0.0, 0.0, best_b / 2.0]]))
        q_lo_w_al = rpdmb.quat_mul(q_lo_w, np.repeat(qz, len(ug), axis=0))

        dq = rpdmb.quat_mul(rpdmb.quat_conj(q_lo_w_al), q_hi_g)
        if dq[ipk_g, 0] < 0.0:
            dq[ipk_g] = -dq[ipk_g]
        for i in range(ipk_g + 1, len(dq)):
            if float(np.dot(dq[i], dq[i - 1])) < 0.0: dq[i] = -dq[i]
        for i in range(ipk_g - 1, -1, -1):
            if float(np.dot(dq[i], dq[i + 1])) < 0.0: dq[i] = -dq[i]
        v = dq[:, 1:]; vn = np.linalg.norm(v, axis=1)
        ang = 2.0 * np.arctan2(vn, np.clip(dq[:, 0], -1.0, 1.0))
        dth = v * np.where(vn > 1e-12, ang / np.where(vn > 1e-12, vn, 1.0), 2.0)[:, None]

        x = 2.0 * (ug - ug[0]) / (ug[-1] - ug[0]) - 1.0
        B = s2.legendre_basis(x, 3)
        n2_g = np.linalg.norm(cor_hi_g, axis=1)
        w = np.clip(np.sqrt(n2_g / (np.max(n2_g) + 1e-30)), 0.15, 1.0)
        Bw = B * w[None, :]
        dth_fit = np.zeros_like(dth)
        c_so3 = np.zeros((3, 4))
        for k in range(3):
            coef, *_ = np.linalg.lstsq(Bw.T, dth[:, k] * w, rcond=None)
            c_so3[k] = coef
            dth_fit[:, k] = coef @ B

        ine_fin = {m: interp_c(uh_u, ine_hi_u[m], ug) for m in ms}
        ine_raw = {m: interp_c(ul_u, ine_lo_u[m], ug + dt_pk) for m in ms}
        h_clk = np.einsum("nij,nj->ni", rpdmb.wigner_D_l(rpdmb.quat_conj(q_lo_w_al), 2), cor_w_al)
        ine_clk = {m: h_clk[:, i] for i, m in enumerate(ms)}
        q_corr = rpdmb.quat_mul(q_lo_w_al, rpdmb.quat_exp_vec(0.5 * dth_fit))
        h_so3 = np.einsum("nij,nj->ni", rpdmb.wigner_D_l(rpdmb.quat_conj(q_corr), 2), cor_w_al)
        ine_so3 = {m: h_so3[:, i] for i, m in enumerate(ms)}

        mm_raw = asc.multimode_l2_mismatch(ine_raw, ine_fin, dt)
        mm_clk = asc.multimode_l2_mismatch(ine_clk, ine_fin, dt)
        mm_so3 = asc.multimode_l2_mismatch(ine_so3, ine_fin, dt)
        tilt_max = float(np.degrees(np.max(np.arccos(np.clip(z_hi[:, 2], -1.0, 1.0)))))
        print(f"  {label:15s} [u={u0:.0f}..{u1:.0f}, dt_pk={dt_pk:+.2f}M, max_L_tilt={tilt_max:.1f} deg]: l=2 raw={mm_raw:.2e} -> clk={mm_clk:.2e} ({mm_raw/max(mm_clk,1e-15):.1f}x) -> clk+SO(3)={mm_so3:.2e} ({mm_raw/max(mm_so3,1e-15):.1f}x)")
        out[label] = {
            "theta_S_deg": th_deg, "dt_pk": dt_pk, "max_L_tilt_deg": tilt_max,
            "c_orb": c_orb.tolist(), "c_so3": c_so3.tolist(),
            "mm_raw_l2": mm_raw, "mm_clk_l2": mm_clk, "mm_so3_l2": mm_so3,
        }

    # If >= 3 precessing tilts are IMR-ready, run strict LOO tilt-angle interpolation!
    if len(ready) >= 3:
        print("\n  [5B HELD-OUT LOO SPIN-TILT INTERPOLATION: Raw Coarse vs Clock-only GP vs Clock+SO(3) GP]")
        thetas = np.array([x[1] for x in ready])
        c_orbs = np.array([out[x[0]]["c_orb"] for x in ready])
        c_so3s = np.array([out[x[0]]["c_so3"] for x in ready]).reshape(len(ready), 12)
        out["loo"] = {}
        for i in range(1, len(ready) - 1):
            tr = [j for j in range(len(ready)) if j != i]
            Xtr = thetas[tr, None]; Xte = thetas[i : i + 1, None]
            c_orb_p = np.array([s2.gp_fit_predict(Xtr, c_orbs[tr, k], Xte)[0][0] for k in range(4)])
            c_so3_p = np.array([s2.gp_fit_predict(Xtr, c_so3s[tr, k], Xte)[0][0] for k in range(12)]).reshape(3, 4)
            # Re-evaluate held-out waveform i using predicted c_orb_p and c_so3_p
            lbl, th_deg, d_lo, d_hi = ready[i]
            lo_m = {m: load_dendro_mode(d_lo, 2, m, r_idx=0) for m in ms}
            hi_m = {m: load_dendro_mode(d_hi, 2, m, r_idx=0) for m in ms}
            ul_u = np.arange(max(35.0, float(lo_m[2][0][0])), float(lo_m[2][0][-1]), dt)
            uh_u = np.arange(max(35.0, float(hi_m[2][0][0])), float(hi_m[2][0][-1]), dt)
            ine_lo_u = {m: interp_c(lo_m[m][0], lo_m[m][1], ul_u) for m in ms}
            ine_hi_u = {m: interp_c(hi_m[m][0], hi_m[m][1], uh_u) for m in ms}
            n2_lo = np.sqrt(sum(np.abs(ine_lo_u[m]) ** 2 for m in ms))
            n2_hi = np.sqrt(sum(np.abs(ine_hi_u[m]) ** 2 for m in ms))
            upk_lo = float(ul_u[ul_u > 45.0][np.argmax(n2_lo[ul_u > 45.0])])
            upk_hi = float(uh_u[uh_u > 45.0][np.argmax(n2_hi[uh_u > 45.0])])
            dt_pk = upk_lo - upk_hi
            u0 = max(48.0, float(ul_u[0]) - dt_pk + 5.0)
            u1 = min(upk_hi + 48.0, float(uh_u[-1]) - 3.0, float(ul_u[-1]) - dt_pk - 3.0)
            ug = np.arange(u0, u1, dt)
            q_lo, cop_lo, _ = extract_coprecessing_frame_l2(ul_u, ine_lo_u)
            x = 2.0 * (ug - ug[0]) / (ug[-1] - ug[0]) - 1.0
            B = s2.legendre_basis(x, 3)
            tau_p = np.clip(ug + c_orb_p @ B, ul_u[0], ul_u[-1])
            q_tmp = q_lo.copy()
            dots = np.sum(q_tmp[1:] * q_tmp[:-1], axis=1)
            q_tmp[1:] *= np.cumprod(np.where(dots < 0, -1.0, 1.0))[:, None]
            q_w = np.column_stack([np.interp(tau_p, ul_u, q_tmp[:, k]) for k in range(4)])
            q_w /= np.linalg.norm(q_w, axis=1, keepdims=True)
            cor_w = np.column_stack([s2.apply_clock(ul_u, cop_lo[m], ug, tau_p) for m in ms])
            dth_p = (c_so3_p @ B).T
            q_corr = rpdmb.quat_mul(q_w, rpdmb.quat_exp_vec(0.5 * dth_p))
            ine_fin = {m: interp_c(uh_u, ine_hi_u[m], ug) for m in ms}
            ine_raw = {m: interp_c(ul_u, ine_lo_u[m], ug + dt_pk) for m in ms}
            h_clk = np.einsum("nij,nj->ni", rpdmb.wigner_D_l(rpdmb.quat_conj(q_w), 2), cor_w)
            h_so3 = np.einsum("nij,nj->ni", rpdmb.wigner_D_l(rpdmb.quat_conj(q_corr), 2), cor_w)
            mm_r = asc.multimode_l2_mismatch(ine_raw, ine_fin, dt)
            mm_c = asc.multimode_l2_mismatch({m: h_clk[:, j] for j, m in enumerate(ms)}, ine_fin, dt)
            mm_s = asc.multimode_l2_mismatch({m: h_so3[:, j] for j, m in enumerate(ms)}, ine_fin, dt)
            print(f"    Held-out {lbl:15s}: Raw={mm_r:.2e} | Clock-GP={mm_c:.2e} | Clock+SO(3)-GP={mm_s:.2e}")
            out["loo"][lbl] = {"raw_l2": mm_r, "clk_gp_l2": mm_c, "so3_gp_l2": mm_s}
    return out


def main():
    r5a = analyze_5A_eccentric()
    r5b = analyze_5B_precessing()
    (OUT_DIR / "stage5_analysis.json").write_text(json.dumps({"5A_eccentric": r5a, "5B_precessing": r5b}, indent=2))


if __name__ == "__main__":
    main()
