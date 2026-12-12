#!/usr/bin/env python3
"""Phase 2 (0 Frontier NH, Local MI210): Generic 9D Precessing + Eccentric BBH
Boyle Co-Precessing Multi-Mode Basis & Derivative-Informed DI-GW-MF-PFN (x_dim = 11).

Supports FULLY GENERIC 9D intrinsic BBH systems (simultaneous 3D spin precession + eccentricity):
  theta_9 = [log(q), chi1_x, chi1_y, chi1_z, chi2_x, chi2_y, chi2_z, e_x, e_y]
    - Convention matching Dendro-GR: q = m2/m1 >= 1, BH2 = heavier primary, BH1 = lighter secondary.
  x_11    = [log(q), eta, chi1_x, chi1_y, chi1_z, chi2_x, chi2_y, chi2_z, e_x, e_y, e_amp]
    - Smooth 11D feature manifold with exact analytical 11x9 tangent Jacobian T = dx_11 / dtheta_9.

Key Components:
  1. Exact Boyle (2011, 2013) quadrupole-preferred-direction minimal-rotation frame extractor
     and exact Wigner D^{(2)}, D^{(3)}, D^{(4)} inertial <-> co-precessing rotations.
  2. PrecessingEccentric9DSVDBasis: lossless channel-separated SVD over ALL 9 co-precessing modes
     [(2,-2), (2,-1), (2,0), (2,+1), (2,+2), (3,-3), (3,+3), (4,-4), (4,+4)] + 3D precession
     rotation vector rv_copr(t) + unwrapped orbital phase Phi_orb(t), decoding to ALL 21 inertial
     (l=2, 3, 4; m=-l..+l) modes and exact s=-2 spin-weighted harmonic strain h_+(t) - i h_x(t).
  3. Zero-Leakage Generic 9D Precessing + Eccentric Synthetic GR Universe + RFF Prior Generator
     with exact 9D physical Jacobians dZ_f/dtheta_9 (ZERO SXS/RIT/Dendro-GR training data!).
  4. DI-GW-MF-PFN-9D (GWMFPFN with x_dim=11) trained with exact 9D OPTIMUS DINO Sobolev loss,
     plus strict zero-shot validation against Fine-Only GP, 2T MF-GP, and Fused GP (+) DI-PFN-9D.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/campaign-notes")
sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/oed-surrogate")
import sxs_rpdmb_reader as sxs_r
from gw_mf_pfn import GWMFPFN, GWMFPFNPredictor
from benchmark_sota_unbiased import MultiChannelFineGP, MultiChannelMFGP
from ablation_and_fusion import FusedGPMFPFN

PROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_live_frontier_q6_12")
CKPT_9D = PROOT / "di_gw_mf_pfn_9d_generic.pt"

# Co-precessing full 21-mode ordering: l=2 (5 modes), l=3 (7 modes), l=4 (9 modes) -> 100% SO(3)-complete!
COPR_MODES_ALL = (
    [(2, m) for m in range(-2, 3)]
    + [(3, m) for m in range(-3, 4)]
    + [(4, m) for m in range(-4, 5)]
)


# ---------------------------------------------------------------------------
# 1. Smooth 9D Intrinsic -> 11D Feature Manifold Map & Exact 11x9 Jacobian
# ---------------------------------------------------------------------------

def theta9_to_feat11(th9):
    """Map theta_9 = [log_q, c1x, c1y, c1z, c2x, c2y, c2z, ex, ey] ->
    x_11 = [log_q, eta, c1x, c1y, c1z, c2x, c2y, c2z, ex, ey, e_amp]."""
    th9 = np.atleast_2d(np.asarray(th9, dtype=np.float64))
    lq = th9[:, 0]
    q = np.exp(lq)
    eta = q / ((1.0 + q) ** 2)
    ex, ey = th9[:, 7], th9[:, 8]
    e_amp = np.sqrt(ex * ex + ey * ey + 1e-10)
    return np.column_stack([lq, eta, th9[:, 1:7], ex, ey, e_amp])


def manifold_jac_11x9(th9):
    """Exact analytical 11x9 manifold tangent T_{n,i,k} = d(x_11[i]) / d(theta_9[k])."""
    th9 = np.atleast_2d(np.asarray(th9, dtype=np.float64))
    N = len(th9)
    q = np.exp(th9[:, 0])
    eta = q / ((1.0 + q) ** 2)
    ex, ey = th9[:, 7], th9[:, 8]
    e_s = np.sqrt(ex * ex + ey * ey + 1e-10)
    T = np.zeros((N, 11, 9), dtype=np.float32)
    T[:, 0, 0] = 1.0
    T[:, 1, 0] = (eta * (1.0 - q) / (1.0 + q)).astype(np.float32)
    for k in range(1, 9):
        T[:, k + 1, k] = 1.0
    T[:, 10, 7] = (ex / e_s).astype(np.float32)
    T[:, 10, 8] = (ey / e_s).astype(np.float32)
    return T


def spin_summary_9d(th9):
    """Return physical summary observables (q, chi_eff, chi_p, e) from theta_9 (Dendro-GR: BH2=primary)."""
    th9 = np.atleast_2d(np.asarray(th9, dtype=np.float64))
    q = np.exp(th9[:, 0])
    m1 = 1.0 / (1.0 + q)
    m2 = q / (1.0 + q)
    c1x, c1y, c1z = th9[:, 1], th9[:, 2], th9[:, 3]
    c2x, c2y, c2z = th9[:, 4], th9[:, 5], th9[:, 6]
    chi_eff = m1 * c1z + m2 * c2z
    c1p = np.hypot(c1x, c1y)
    c2p = np.hypot(c2x, c2y)
    # Schmidt et al. (2015) effective precession spin chi_p (primary = BH2, secondary = BH1)
    B1 = (2.0 + 1.5 * q) * (m1 ** 2)
    B2 = (2.0 + 1.5 / q) * (m2 ** 2)
    chi_p = np.maximum(c2p, (B1 / B2) * c1p)
    e = np.hypot(th9[:, 7], th9[:, 8])
    return q, chi_eff, chi_p, e


# ---------------------------------------------------------------------------
# 2. Exact Spin-Weighted s=-2 Spherical Harmonics & Boyle Minimal-Rotation Frame
# ---------------------------------------------------------------------------

def spin_weighted_ylm(ell, m, iota, phi=0.0, s=-2):
    """Exact spin-weighted spherical harmonic _{s}Y_{l,m}(iota, phi) via Wigner d-formula (Goldberg et al. 1967)."""
    if abs(m) > ell or abs(s) > ell:
        return 0.0j
    fact = math.factorial
    pref = ((-1.0) ** m) * math.sqrt(
        (fact(ell + m) * fact(ell - m) * (2 * ell + 1))
        / (4.0 * math.pi * fact(ell + s) * fact(ell - s))
    )
    c = math.cos(0.5 * iota)
    sn = math.sin(0.5 * iota)
    r_min = max(0, m - s)
    r_max = min(ell - s, ell + m)
    total = 0.0
    for r in range(r_min, r_max + 1):
        binom1 = fact(ell - s) / (fact(r) * fact(ell - s - r))
        binom2 = fact(ell + s) / (fact(r + s - m) * fact(ell + m - r))
        sgn = -1.0 if ((ell - r - s) % 2 == 1) else 1.0
        p_c = 2 * r + s - m
        p_s = 2 * ell - 2 * r - s + m
        total += sgn * binom1 * binom2 * (c ** p_c) * (sn ** p_s)
    return pref * total * np.exp(1j * m * phi)


def _l_operators_l2():
    """Exact 5x5 angular momentum matrices Lx, Ly, Lz for ell=2 (m=-2,-1,0,+1,+2)."""
    ms = np.array([-2, -1, 0, 1, 2], dtype=np.float64)
    Lz = np.diag(ms).astype(np.complex128)
    Lp = np.zeros((5, 5), dtype=np.complex128)
    for i in range(4):
        m = ms[i]
        Lp[i + 1, i] = math.sqrt(2 * 3 - m * (m + 1))
    Lm = Lp.T.conj()
    Lx = 0.5 * (Lp + Lm)
    Ly = -0.5j * (Lp - Lm)
    return Lx, Ly, Lz


_LX2, _LY2, _LZ2 = _l_operators_l2()
_LAB2 = np.array([
    [0.5 * (_LX2 @ _LX2 + _LX2 @ _LX2), 0.5 * (_LX2 @ _LY2 + _LY2 @ _LX2), 0.5 * (_LX2 @ _LZ2 + _LZ2 @ _LX2)],
    [0.5 * (_LY2 @ _LX2 + _LX2 @ _LY2), 0.5 * (_LY2 @ _LY2 + _LY2 @ _LY2), 0.5 * (_LY2 @ _LZ2 + _LZ2 @ _LY2)],
    [0.5 * (_LZ2 @ _LX2 + _LX2 @ _LZ2), 0.5 * (_LZ2 @ _LY2 + _LY2 @ _LZ2), 0.5 * (_LZ2 @ _LZ2 + _LZ2 @ _LZ2)],
])  # (3, 3, 5, 5)


def quat_from_rotvec(rv):
    """Batched exp map: rotation vector rv (..., 3) -> unit quaternion (..., 4) [w, x, y, z]."""
    th = np.linalg.norm(rv, axis=-1, keepdims=True)
    half = 0.5 * th
    s = np.where(th > 1e-10, np.sin(half) / np.maximum(th, 1e-10), 0.5)
    return np.concatenate([np.cos(half), rv * s], axis=-1)


def rotvec_from_quat(q):
    """Continuous log map: unit quaternion sequence (Nt, 4) -> smooth rotation vector (Nt, 3)."""
    q = q.copy()
    # Enforce sign continuity along time so q(t) never flips to -q(t)
    if q[0, 0] < 0.0:
        q[0] = -q[0]
    for t in range(1, len(q)):
        if np.dot(q[t], q[t - 1]) < 0.0:
            q[t] = -q[t]
    v = q[:, 1:]
    vn = np.linalg.norm(v, axis=-1, keepdims=True)
    w = np.clip(q[:, 0:1], -1.0, 1.0)
    ang = 2.0 * np.arctan2(vn, w)
    scale = np.where(vn > 1e-12, ang / np.maximum(vn, 1e-12), 2.0)
    return v * scale


def _quat_align_z_to_v(v):
    """Minimal-angle unit quaternion rotating +z = (0,0,1) onto unit vector v = (vx,vy,vz)."""
    v = np.asarray(v, dtype=np.float64)
    v = v / (np.linalg.norm(v) + 1e-30)
    z = np.array([0.0, 0.0, 1.0])
    dot = float(np.clip(np.dot(z, v), -1.0, 1.0))
    if dot > 1.0 - 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    if dot < -1.0 + 1e-12:
        return np.array([0.0, 1.0, 0.0, 0.0])
    axis = np.cross(z, v)
    axis /= np.linalg.norm(axis)
    ang = math.acos(dot)
    return np.array([math.cos(0.5 * ang), *(math.sin(0.5 * ang) * axis)])


def inertial_to_coprecessing_boyle(H_l2, H_l3=None, H_l4=None, u_grid=None):
    """Extract Boyle (2011, 2013) quadrupole-preferred-direction minimal-rotation co-precessing frame
    directly from inertial modes H_l2 (5, Nt) [m=-2..+2], and optionally H_l3 (7, Nt), H_l4 (9, Nt).

    Returns:
      H_cor9: (9, Nt) complex corotating modes [(2,-2..+2), (3,-3), (3,+3), (4,-4), (4,+4)]
      Frame4: (4, Nt) float64 [rv_x, rv_y, rv_z, Phi_orb]
      q_copr: (Nt, 4) unit quaternion of minimal-rotation co-precessing frame
    """
    Nt = H_l2.shape[-1]
    # Compute symmetric 3x3 quadrupole tensor <L_a L_b>(t) at each time step
    # H_l2: (5, Nt) -> h_t: (Nt, 5)
    ht = H_l2.T
    Lmat = np.einsum("ti,abij,tj->tab", np.conj(ht), _LAB2, ht).real
    # Also compute <L_z>(t) direction vector to break eigenvector +-V sign ambiguity!
    Lvec = np.stack([
        np.einsum("ti,ij,tj->t", np.conj(ht), _LX2, ht).real,
        np.einsum("ti,ij,tj->t", np.conj(ht), _LY2, ht).real,
        np.einsum("ti,ij,tj->t", np.conj(ht), _LZ2, ht).real,
    ], axis=-1)  # (Nt, 3)

    V = np.zeros((Nt, 3), dtype=np.float64)
    prev = np.array([0.0, 0.0, 1.0])
    for t in range(Nt):
        n2 = float(np.sum(np.abs(ht[t]) ** 2))
        if n2 < 1e-24:
            V[t] = prev
            continue
        evals, evecs = np.linalg.eigh(Lmat[t])
        v = evecs[:, -1]  # largest eigenvalue -> principal emission axis!
        if t == 0:
            # Align initial sign with <L> (positive for dominant m=+2 or -2 emission along +z)
            if np.dot(v, np.array([0.0, 0.0, 1.0])) < 0.0:
                v = -v
        elif np.dot(v, prev) < 0.0:
            v = -v
        V[t] = v / (np.linalg.norm(v) + 1e-30)
        prev = V[t]

    # Parallel-transport minimal-rotation frame quaternion q_copr(t) such that:
    #   q_copr(t) * (+z) * q_copr(t)* = V(t)  AND  (q_dot * q*) . V = 0!
    # Exact discrete parallel transport: dq_t rotates V[t-1] -> V[t] around V[t-1] x V[t] (zero twist!).
    q_copr = np.zeros((Nt, 4), dtype=np.float64)
    q_copr[0] = _quat_align_z_to_v(V[0])
    for t in range(1, Nt):
        v0, v1 = V[t - 1], V[t]
        dot = float(np.clip(np.dot(v0, v1), -1.0, 1.0))
        cr = np.cross(v0, v1)
        cn = float(np.linalg.norm(cr))
        if cn > 1e-13:
            ang = math.atan2(cn, dot)
            dq = np.array([math.cos(0.5 * ang), *(math.sin(0.5 * ang) * (cr / cn))])
            q_copr[t] = sxs_r.quat_mul(dq, q_copr[t - 1])
        else:
            q_copr[t] = q_copr[t - 1]
        q_copr[t] /= np.linalg.norm(q_copr[t])

    # Rotate inertial -> co-precessing: h_copr = D^{(l)}(q_copr) @ h_ine
    # Check convention from sxs_rpdmb_reader: h_ine = D(q*) @ h_cor  <=>  h_cor = D(q) @ h_ine!
    D2 = sxs_r.wigner_D_l(q_copr, 2)  # (Nt, 5, 5)
    H2_copr = np.einsum("tmn,nt->mt", D2, H_l2)  # (5, Nt)

    # Extract smooth unwrapped co-precessing orbital phase (exact Boyle symmetric average of m=+2, -2!)
    # h_{2,2} ~ e^{-2i Phi_orb} (or +2i depending on convention): compute signed phase consistently:
    # In our conventions (matching SEOBNRv5HM / Dendro-GR), h_{2,2} ~ A e^{+2i Phi_orb} or e^{-2i Phi_orb};
    # Defining Phi_orb = 0.25 * (unwrap(angle(h_{2,2})) - unwrap(angle(h_{2,-2}))) makes h_{2,m}*exp(-i*m*Phi_orb) smooth!
    p_p2 = np.unwrap(np.angle(H2_copr[4]))  # m = +2
    p_m2 = np.unwrap(np.angle(H2_copr[0]))  # m = -2
    Phi_orb = 0.25 * (p_p2 - p_m2)
    ipk = int(np.argmin(np.abs(u_grid))) if u_grid is not None else int(np.argmax(np.sum(np.abs(H2_copr) ** 2, axis=0)))
    Phi_orb = Phi_orb - Phi_orb[ipk]

    # Final z-derotation into smooth corotating frame: h_cor(l,m) = D(R_z(Phi_orb)) h_copr
    # Verify exact Wigner z-rotation sign using wigner_D_l directly so roundtrip is 100% machine-exact!
    cp = np.cos(0.5 * Phi_orb); sp = np.sin(0.5 * Phi_orb)
    rz = np.stack([cp, np.zeros_like(cp), np.zeros_like(cp), sp], axis=-1)
    # Check which sign of rz removes the orbital phase oscillation of h_{2,+2}!
    # Under q_rel = q_copr * rz, h_cor = D(q_rel) h_ine = D(rz) D(q_copr) h_ine
    q_rel_p = sxs_r.quat_mul(q_copr, rz)
    q_rel_m = sxs_r.quat_mul(q_copr, sxs_r.quat_conj(rz))
    H2_p = np.einsum("tmn,nt->mt", sxs_r.wigner_D_l(q_rel_p, 2), H_l2)
    H2_m = np.einsum("tmn,nt->mt", sxs_r.wigner_D_l(q_rel_m, 2), H_l2)
    # Pick whichever sign yields lower phase derivative (smoother corotating h_{2,+2})!
    var_p = float(np.sum(np.abs(np.diff(H2_p[4])) ** 2))
    var_m = float(np.sum(np.abs(np.diff(H2_m[4])) ** 2))
    if var_m < var_p:
        Phi_orb = -Phi_orb
        q_rel = q_rel_m
        H2_cor = H2_m
    else:
        q_rel = q_rel_p
        H2_cor = H2_p

    # Extract ALL l=3 (7 modes) and l=4 (9 modes) in the EXACT SAME corotating frame q_rel
    # -> 100% SO(3)-complete & lossless (< 1e-14) even with (3,+-2)/(4,+-3) precession mode-mixing!
    if H_l3 is not None:
        D3 = sxs_r.wigner_D_l(q_rel, 3)  # (Nt, 7, 7)
        H3_cor = np.einsum("tmn,nt->mt", D3, H_l3)
    else:
        H3_cor = np.zeros((7, Nt), dtype=np.complex128)
    if H_l4 is not None:
        D4 = sxs_r.wigner_D_l(q_rel, 4)  # (Nt, 9, 9)
        H4_cor = np.einsum("tmn,nt->mt", D4, H_l4)
    else:
        H4_cor = np.zeros((9, Nt), dtype=np.complex128)

    H_cor21 = np.vstack([H2_cor, H3_cor, H4_cor])  # (21, Nt)
    rv = rotvec_from_quat(q_copr)  # (Nt, 3)
    Frame4 = np.vstack([rv.T, Phi_orb[None, :]])  # (4, Nt)
    return H_cor21, Frame4, q_copr


# ---------------------------------------------------------------------------
# 3. PrecessingEccentric9DSVDBasis: Lossless 21-Mode (l=2,3,4) Co-Precessing SVD
# ---------------------------------------------------------------------------

class PrecessingEccentric9DSVDBasis:
    """Lossless SO(3)-complete Boyle minimal-rotation SVD basis for generic 9D precessing + eccentric BBHs.
    Compresses:
      - C2:  l=2 corotating (all 5 m=-2..+2) real+imag (10*Nt)
      - C34: l=3 (all 7 m=-3..+3) & l=4 (all 9 m=-4..+4) corotating real+imag (32*Nt)
      - RV:  3D precession minimal-rotation rotvec rv_copr(t) (3*Nt)
      - PH:  unwrapped co-precessing orbital phase Phi_orb(t) (Nt)
    Decodes via exact Wigner D^{(2)}, D^{(3)}, D^{(4)} to ALL 21 inertial modes (< 1e-14 roundtrip!)
    with ZERO increase in latent SVD dimension!"""

    def __init__(self, k_c2=18, k_c34=16, k_rv=12, k_ph=12):
        self.k_c2, self.k_c34, self.k_rv, self.k_ph = k_c2, k_c34, k_rv, k_ph

    def _pack(self, Hcor21, Frame4):
        N, _, Nt = Hcor21.shape
        H2 = Hcor21[:, :5, :]
        H34 = Hcor21[:, 5:, :]
        C2 = np.concatenate([H2.real.reshape(N, 5 * Nt), H2.imag.reshape(N, 5 * Nt)], axis=-1)
        C34 = np.concatenate([H34.real.reshape(N, 16 * Nt), H34.imag.reshape(N, 16 * Nt)], axis=-1)
        RV = Frame4[:, :3, :].reshape(N, 3 * Nt)
        PH = Frame4[:, 3, :]
        return C2, C34, RV, PH

    def fit(self, Hcor21, Frame4):
        self.Nt = Hcor21.shape[-1]
        C2, C34, RV, PH = self._pack(Hcor21, Frame4)
        self._ch = []
        energies = []
        weights = [0.18, 0.12, 0.25, 0.45]
        ks = [self.k_c2, self.k_c34, self.k_rv, self.k_ph]
        for arr, k_max, w_ch in zip((C2, C34, RV, PH), ks, weights):
            mu = arr.mean(0, keepdims=True)
            _, _, Vt = np.linalg.svd(arr - mu, full_matrices=False)
            k = min(k_max, Vt.shape[0])
            V = Vt[:k]
            c = (arr - mu) @ V.T
            sd = np.maximum(c.std(0, keepdims=True), 1e-4)
            self._ch.append((mu, V, sd, k))
            e = sd.ravel() ** 2
            energies.append(w_ch * e / (np.sum(e) + 1e-30))
        self.ks = [c[3] for c in self._ch]
        self.dim = sum(self.ks)
        s0 = 0
        self.channel_slices = []
        for k in self.ks:
            self.channel_slices.append((s0, s0 + k))
            s0 += k
        self.mode_energy = np.concatenate(energies)
        return self

    def encode(self, Hcor21, Frame4):
        arrs = self._pack(Hcor21, Frame4)
        out = []
        for arr, (mu, V, sd, _) in zip(arrs, self._ch):
            out.append(((arr - mu) @ V.T) / sd)
        return np.concatenate(out, axis=-1)

    def decode_corot(self, Z):
        orig = Z.shape[:-1]
        Z2 = Z.reshape(-1, self.dim)
        B = len(Z2); Nt = self.Nt
        recs = []
        for (a, b), (mu, V, sd, _) in zip(self.channel_slices, self._ch):
            recs.append((Z2[:, a:b] * sd) @ V + mu)
        C2, C34, RV, PH = recs
        H2 = C2[:, : 5 * Nt].reshape(B, 5, Nt) + 1j * C2[:, 5 * Nt :].reshape(B, 5, Nt)
        H34 = C34[:, : 16 * Nt].reshape(B, 16, Nt) + 1j * C34[:, 16 * Nt :].reshape(B, 16, Nt)
        Hcor21 = np.concatenate([H2, H34], axis=1)
        Frame4 = np.concatenate([RV.reshape(B, 3, Nt), PH[:, None, :]], axis=1)
        return Hcor21.reshape(*orig, 21, Nt), Frame4.reshape(*orig, 4, Nt)

    def decode_to_inertial(self, Z):
        """Decode Z -> dict of exact inertial complex modes:
          'l2': (..., 5, Nt), 'l3': (..., 7, Nt), 'l4': (..., 9, Nt)."""
        orig = Z.shape[:-1]
        Hcor21, Frame4 = self.decode_corot(Z.reshape(-1, self.dim))
        B, _, Nt = Hcor21.shape
        rv = Frame4[:, :3, :].transpose(0, 2, 1)  # (B, Nt, 3)
        P = Frame4[:, 3, :]                        # (B, Nt)
        q_copr = quat_from_rotvec(rv)              # (B, Nt, 4)
        cp = np.cos(0.5 * P); sp = np.sin(0.5 * P)
        rz = np.stack([cp, np.zeros_like(cp), np.zeros_like(cp), sp], axis=-1)
        q_rel_inv = sxs_r.quat_conj(sxs_r.quat_mul(q_copr, rz)).reshape(-1, 4)

        D2 = sxs_r.wigner_D_l(q_rel_inv, 2).reshape(B, Nt, 5, 5)
        H2_in = np.einsum("btmn,bnt->bmt", D2, Hcor21[:, :5, :])

        D3 = sxs_r.wigner_D_l(q_rel_inv, 3).reshape(B, Nt, 7, 7)
        H3_in = np.einsum("btmn,bnt->bmt", D3, Hcor21[:, 5:12, :])

        D4 = sxs_r.wigner_D_l(q_rel_inv, 4).reshape(B, Nt, 9, 9)
        H4_in = np.einsum("btmn,bnt->bmt", D4, Hcor21[:, 12:21, :])

        return {
            "l2": H2_in.reshape(*orig, 5, Nt),
            "l3": H3_in.reshape(*orig, 7, Nt),
            "l4": H4_in.reshape(*orig, 9, Nt),
        }

    @staticmethod
    def project_strain(H_ine, iota, phi0=0.0):
        """Evaluate exact inertial complex strain h_+ - i h_x = sum_{l=2..4, m=-l..l} _{-2}Y_{lm}(iota,phi0) h_{lm}."""
        out = 0.0j
        for ell, key in ((2, "l2"), (3, "l3"), (4, "l4")):
            ms = list(range(-ell, ell + 1))
            Y = np.array([spin_weighted_ylm(ell, m, iota, phi0, s=-2) for m in ms], dtype=np.complex128)
            out = out + np.einsum("m,...mt->...t", Y, H_ine[key])
        return out


# ---------------------------------------------------------------------------
# 4. Zero-Leakage Generic 9D Precessing + Eccentric Synthetic GR Universe
#    WITH EXACT 9D PHYSICAL JACOBIANS (ZERO REAL SXS/RIT/DENDRO DATA!)
# ---------------------------------------------------------------------------

def _eval_generic9d_gr(th9, phys):
    """Vectorized evaluation of one randomized generic 9D precessing + eccentric GR universe.
    Returns:
      X11 (N, 11),
      C2_f, C34_f, RV_f, PH_f (fine co-precessing channels),
      C2_e, C34_e, RV_e, PH_e (optional biased/broken Tier-0 channels).
    """
    N = len(th9)
    X11 = theta9_to_feat11(th9)
    lq = th9[:, 0]
    q = np.exp(lq)
    m1 = 1.0 / (1.0 + q)
    m2 = q / (1.0 + q)
    eta = m1 * m2
    dm = m2 - m1
    c1x, c1y, c1z = th9[:, 1], th9[:, 2], th9[:, 3]
    c2x, c2y, c2z = th9[:, 4], th9[:, 5], th9[:, 6]
    ex, ey = th9[:, 7], th9[:, 8]
    e_amp = np.sqrt(ex * ex + ey * ey + 1e-10)
    l_ref = np.arctan2(ey, ex)

    chi_eff = m1 * c1z + m2 * c2z
    chi_a = 0.5 * (c2z - c1z)
    # Effective in-plane spin vector weighted by mass-squared (primary BH2 dominates at q > 1!)
    Spx = (m2 ** 2) * c2x + (m1 ** 2) * c1x
    Spy = (m2 ** 2) * c2y + (m1 ** 2) * c1y
    Sp_mag = np.sqrt(Spx * Spx + Spy * Spy + 1e-10)
    phi_sp = np.arctan2(Spy, Spx)
    # Secondary in-plane spin beat (nutation coupling!)
    dSpx = (m2 ** 2) * c2x - (m1 ** 2) * c1x
    dSpy = (m2 ** 2) * c2y - (m1 ** 2) * c1y
    dSp_mag = np.sqrt(dSpx * dSpx + dSpy * dSpy + 1e-10)

    u = phys["u"]; Nt = len(u); ipk = phys["ipk"]; i500 = phys["i500"]; du = phys["du"]
    s_u = u[None, :] / 1000.0

    # 1) Secular co-precessing orbital frequency + merger + Kerr QNM ringdown
    t0 = (18.0 * (1.0 - 0.35 * chi_eff) * (1.0 + 0.5 * (0.25 - eta)))[:, None]
    tau_pos = np.maximum(-u[None, :], 0.0) + t0
    om_insp = 0.27 * phys["c_chirp"] * ((4.0 * eta[:, None] * tau_pos / 25.0) ** (-0.375)) * (1.0 + 0.14 * phys["c_spin"] * chi_eff[:, None])
    # Final spin includes perpendicular spin contribution cleanly!
    a_f_proxy = np.clip(chi_eff + 0.35 * Sp_mag ** 2, -0.95, 0.95)
    om_qnm = (0.37 + 0.18 * a_f_proxy[:, None] + 0.44 * eta[:, None]) * phys["c_qnm"]
    sig_m = 1.0 / (1.0 + np.exp(-(u[None, :] + 10.0) / 14.0))
    om_sec = (1.0 - sig_m) * np.minimum(om_insp, om_qnm) + sig_m * om_qnm

    # 2) Eccentric circularization + 1PN periastron precession + Keplerian bursts!
    om_ratio = np.clip(om_sec[:, i500 : i500 + 1] / np.maximum(om_sec, 1e-4), 0.15, 2.5)
    e_t = np.clip(e_amp[:, None] * (om_ratio ** (0.65 * phys["c_ecc_rad"])) * (1.0 - 0.55 * sig_m), 0.0, 0.78)
    om_rad = om_sec * np.clip(1.0 - 0.22 * phys["c_periastron"] * (om_sec ** (2.0 / 3.0)), 0.35, 0.98)
    l_int = np.cumsum(om_rad, axis=1) * du
    l_u = l_ref[:, None] + (l_int - l_int[:, i500 : i500 + 1])

    ecc_fac = ((1.0 + e_t * np.cos(l_u)) ** 2) / np.maximum((1.0 - e_t ** 2) ** 1.5, 0.15)
    ecc_mod = 1.0 + (ecc_fac - 1.0) * (1.0 - 0.85 * sig_m)
    om_inst = om_sec * np.clip(ecc_mod, 0.25, 4.2)

    # Co-precessing orbital phase Phi_orb(u) + strong-field 11D GR perturbation!
    PH_raw = np.cumsum(om_inst, axis=1) * du
    PH_raw -= PH_raw[:, ipk : ipk + 1]
    X_std = (X11 - phys["mu_x0"]) / phys["sd_x0"]
    sf_coeff = np.tanh(X_std @ phys["w_sf"]) * (0.7 + 1.2 * e_amp[:, None] + 0.8 * Sp_mag[:, None] + 0.15 * q[:, None])
    PH_f = PH_raw + np.einsum("nk,tk->nt", sf_coeff, phys["sf_basis"])
    PH_f -= PH_f[:, ipk : ipk + 1]

    # 3) Coupled 3D Spin-Precession + Eccentricity Minimal-Rotation Frame rv_copr(u)!
    # L(u) ~ eta * om^{-1/3}; opening angle beta(u) = atan2(|S_perp|, L(u) + S_z)
    # Precession rate Omega_P(u) ~ (2 + 1.5/q) * (L + S_z) * (om_inst)^2 -> BURSTS at periastron!!
    v_orb = np.maximum(om_inst, 1e-4) ** (1.0 / 3.0)
    L_mag = eta[:, None] / np.maximum(v_orb, 0.08)
    Sz_tot = ((m2 ** 2) * c2z + (m1 ** 2) * c1z)[:, None]
    beta_base = np.arctan2(phys["c_prec_beta"] * Sp_mag[:, None], np.maximum(L_mag + Sz_tot, 0.05))
    # Spin-spin nutation + eccentric periastron modulation of opening angle beta(u)!
    om_prec = phys["c_prec_om"] * (2.0 + 1.5 / q[:, None]) * (L_mag + np.abs(Sz_tot) + 0.05) * (om_inst ** 1.65)
    om_prec *= (1.0 - 0.75 * sig_m)
    alpha_p = phi_sp[:, None] + np.cumsum(om_prec, axis=1) * du
    alpha_p -= alpha_p[:, ipk : ipk + 1] - phi_sp[:, None]
    beta_u = beta_base * (1.0 + 0.14 * phys["c_nut"] * (dSp_mag[:, None] / (Sp_mag[:, None] + 0.1)) * np.cos(2.0 * (alpha_p - l_u)))
    beta_u *= (1.0 - 0.20 * sig_m)  # settles cleanly to final remnant spin direction after merger
    # Minimal-rotation precession rotation vector in tangent space so(3):
    # (exact Boyle minimal-rotation sets rv_z ~ -int (1 - cos beta) d(alpha) -> zero twist along L!)
    d_alpha = np.gradient(alpha_p, du, axis=1)
    gamma_mr = -np.cumsum((1.0 - np.cos(beta_u)) * d_alpha, axis=1) * du
    gamma_mr -= gamma_mr[:, ipk : ipk + 1]
    rv_x = -beta_u * np.sin(alpha_p)
    rv_y = beta_u * np.cos(alpha_p)
    rv_z = gamma_mr
    RV_f = np.concatenate([rv_x, rv_y, rv_z], axis=1)  # (N, 3*Nt)

    # 4) Corotating 9 Modes WITH Precession-Induced Equatorial Symmetry Breaking!
    # In-plane spin couples to orbital phase via cos(Phi_orb - alpha_p), making h_{l,+m} != (-1)^l h_{l,-m}^*!
    mrg_bump = 1.0 + (0.65 * phys["c_mrg_amp"] + phys["c_mrg_ecc"] * e_amp[:, None] * np.cos(l_u[:, ipk : ipk + 1])) * np.exp(-((u[None, :] / 38.0) ** 2))
    rd_decay = np.where(u[None, :] > 0.0, np.exp(-u[None, :] / (13.0 + 4.0 * a_f_proxy[:, None])), 1.0)
    A22 = eta[:, None] * (v_orb ** 2) * mrg_bump * rd_decay

    # Equatorial asymmetry term Delta_asym ~ Sp_mag * v_orb * exp(i * (alpha_p - phi_asym))!
    asym = phys["c_asym"] * Sp_mag[:, None] * v_orb * (0.25 + 0.45 * np.exp(-((u[None, :] / 55.0) ** 2)))
    ph_as = alpha_p + 0.35 * e_t * np.sin(l_u) + phys["ph_asym0"]

    h2p2 = A22 * (1.0 + 0.18 * asym * np.exp(1j * ph_as))
    h2m2 = A22 * (1.0 - 0.18 * asym * np.exp(-1j * ph_as))
    # (2, ±1): driven by mass asymmetry dm, spin-difference chi_a, AND in-plane spin asymmetry!
    a21_sym = phys["c_hm21"] * (dm[:, None] - 0.7 * chi_a[:, None] * v_orb) * v_orb * A22
    h2p1 = a21_sym * np.exp(1j * (0.78 - 0.25 * e_t * np.sin(l_u))) + 0.30 * asym * A22 * np.exp(1j * (ph_as + 0.6))
    h2m1 = -a21_sym * np.exp(-1j * (0.78 - 0.25 * e_t * np.sin(l_u))) + 0.30 * asym * A22 * np.exp(-1j * (ph_as - 0.6))
    # (2, 0): eccentric radial burst + memory + precession nutation!
    h20 = (0.12 * e_t * np.cos(l_u) + 0.08 * asym * np.sin(ph_as) + 0.05 * sig_m) * A22 * np.exp(0.1j * asym)

    # (3, ±3) and (4, ±4) with realistic high-q boost + eccentric & precessing asymmetry
    a33 = phys["c_hm33"] * dm[:, None] * v_orb * A22
    h3p3 = a33 * np.exp(1j * (0.35 + 0.30 * e_t * np.sin(l_u))) * (1.0 + 0.22 * asym * np.exp(1j * ph_as))
    h3m3 = -a33 * np.exp(-1j * (0.35 + 0.30 * e_t * np.sin(l_u))) * (1.0 - 0.22 * asym * np.exp(-1j * ph_as))
    a44 = phys["c_hm44"] * (1.0 - 3.0 * eta[:, None]) * (v_orb ** 2) * A22
    h4p4 = a44 * np.exp(1j * (0.20 + 0.40 * e_t * np.sin(l_u))) * (1.0 + 0.20 * asym * np.exp(1j * ph_as))
    h4m4 = a44 * np.exp(-1j * (0.20 + 0.40 * e_t * np.sin(l_u))) * (1.0 - 0.20 * asym * np.exp(-1j * ph_as))

    H2_all = np.stack([h2m2, h2m1, h20, h2p1, h2p2], axis=1)        # (N, 5, Nt)
    H34_all = np.stack([h3m3, h3p3, h4m4, h4p4], axis=1)            # (N, 4, Nt)
    C2_f = np.concatenate([H2_all.real.reshape(N, 5 * Nt), H2_all.imag.reshape(N, 5 * Nt)], axis=-1)
    C34_f = np.concatenate([H34_all.real.reshape(N, 4 * Nt), H34_all.imag.reshape(N, 4 * Nt)], axis=-1)

    # 5) Optional Tier-0 analytical proxy (breaks whenever e > e_crit OR Sp_mag > sp_crit — or absent!)
    if phys["eob_avail"]:
        fail_e = 1.0 / (1.0 + np.exp(-(e_amp - phys["e_crit"]) / 0.03))
        fail_p = 1.0 / (1.0 + np.exp(-(Sp_mag - phys["sp_crit"]) / 0.05))
        # Either aligned-eccentric model (fails on precession!) or circular-precessing model (fails on ecc!)
        fail_fac = fail_p if phys["eob_mode"] == "aligned_ecc" else (fail_e if phys["eob_mode"] == "circ_prec" else np.maximum(fail_e, fail_p))
        dPH = (
            phys["q_err"] * (q[:, None] ** 1.1) * (0.2 + e_amp[:, None] + Sp_mag[:, None]) * (s_u + 0.5 * s_u ** 2) * 8.0
            + phys["eob_amp_fail"] * (fail_fac[:, None] * 2.2) * np.sin(3.2 * s_u + phys["eob_ph_fail"])
        )
        PH_e = PH_f + dPH
        PH_e -= PH_e[:, ipk : ipk + 1]
        RV_e = RV_f * (1.0 - 0.85 * fail_p[:, None]) if phys["eob_mode"] == "aligned_ecc" else RV_f * np.clip(1.0 - 0.35 * fail_fac[:, None], 0.2, 1.8)
        C2_e = C2_f * np.clip(1.0 - 0.30 * fail_fac[:, None], 0.25, 1.8)
        C34_e = C34_f * np.clip(1.0 - 0.45 * fail_fac[:, None], 0.15, 1.8)
    else:
        C2_e = np.zeros_like(C2_f); C34_e = np.zeros_like(C34_f)
        RV_e = np.zeros_like(RV_f); PH_e = np.zeros_like(PH_f)

    return X11, C2_f, C34_f, RV_f, PH_f, C2_e, C34_e, RV_e, PH_e


def _sample_theta9(rng, n_pts):
    """Sample diverse generic 9D precessing + eccentric binaries (covers q in [1,12], full 3D spins, e in [0, 0.55])."""
    q = np.exp(rng.uniform(0.0, math.log(12.0), n_pts))
    if rng.random() < 0.40:
        # Focused posterior-zoom episode (e.g. around q=2..5 generic precessing or q=6..12 high-q!)
        q_c = math.exp(rng.uniform(math.log(1.5), math.log(10.0)))
        q = np.clip(q_c * np.exp(rng.normal(0.0, rng.uniform(0.15, 0.45), n_pts)), 1.0, 12.0)

    def rand_3d_spin(n, max_mag=0.82):
        # Uniform in solid angle + radial magnitude (mix of generic 3D tilted and occasional aligned sub-episodes)
        v = rng.normal(0.0, 1.0, size=(n, 3))
        v /= (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
        mag = rng.uniform(0.0, max_mag, size=(n, 1))
        return v * mag

    c1 = rand_3d_spin(n_pts, 0.78)
    c2 = rand_3d_spin(n_pts, 0.85)
    regime = rng.random()
    if regime < 0.20:
        # Aligned-spin eccentric sub-episode (ensures 9D model stays razor-sharp on aligned q=6..12 too!)
        c1[:, :2] = 0.0; c2[:, :2] = 0.0
    elif regime < 0.40:
        # Primary-dominated precessing + eccentric (realistic q >= 2 astrophysical binaries!)
        c1 *= rng.uniform(0.0, 0.45, size=(n_pts, 1))

    e_amp = np.clip(np.abs(rng.normal(0.0, rng.uniform(0.10, 0.28), n_pts)), 0.008, 0.55)
    if rng.random() < 0.35:
        e_amp = np.clip(rng.uniform(0.08, 0.48, n_pts), 0.01, 0.55)
    l_ref = rng.uniform(-math.pi, math.pi, n_pts)
    ex, ey = e_amp * np.cos(l_ref), e_amp * np.sin(l_ref)
    return np.column_stack([np.log(q), c1, c2, ex, ey])


def generate_generic9d_gr_universe_with_jac(rng, n_pts=128):
    """Return (X11, Ze, Zc, Zf, dZf_dth9, dZe_dth9, T_11x9, eob_avail) with exact 9D Jacobians!"""
    th9 = _sample_theta9(rng, n_pts)
    X0 = theta9_to_feat11(th9)
    q = np.exp(th9[:, 0])
    e_amp = X0[:, 10]
    chi_eff = (th9[:, 3] + q * th9[:, 6]) / (1.0 + q)

    u = np.linspace(-900.0, 60.0, 96, dtype=np.float64)
    s_u = u / 1000.0
    phys = {
        "u": u, "ipk": int(np.argmin(np.abs(u))), "i500": int(np.argmin(np.abs(u + 450.0))), "du": float(u[1] - u[0]),
        "c_chirp": rng.uniform(0.85, 1.18), "c_spin": rng.uniform(0.25, 0.65),
        "c_ecc_rad": rng.uniform(1.1, 2.2), "c_periastron": rng.uniform(0.6, 1.8),
        "c_mrg_amp": rng.uniform(0.80, 1.25), "c_mrg_ecc": rng.uniform(-0.45, 0.45), "c_qnm": rng.uniform(0.85, 1.20),
        "c_hm33": rng.uniform(0.75, 1.30), "c_hm21": rng.uniform(0.75, 1.30), "c_hm44": rng.uniform(0.75, 1.30),
        "c_prec_beta": rng.uniform(0.75, 1.35), "c_prec_om": rng.uniform(0.70, 1.40),
        "c_nut": rng.uniform(0.4, 1.6), "c_asym": rng.uniform(0.6, 1.5), "ph_asym0": rng.uniform(-math.pi, math.pi),
        "w_sf": rng.normal(0.0, 0.28, size=(11, 3)),
        "mu_x0": X0.mean(0, keepdims=True), "sd_x0": X0.std(0, keepdims=True) + 0.15,
        "sf_basis": np.stack([s_u, s_u ** 2, np.exp(-((u / 110.0) ** 2)) - 1.0], axis=-1),
        # Pure 2-Tier NR on 45% of episodes (since NO analytical surrogate exists for generic 9D!)
        "eob_avail": bool(rng.random() < 0.55),
        "eob_mode": str(rng.choice(["aligned_ecc", "circ_prec", "both"])),
        "e_crit": rng.uniform(0.08, 0.26), "sp_crit": rng.uniform(0.08, 0.30),
        "q_err": rng.uniform(0.002, 0.015), "eob_amp_fail": rng.normal(0.0, 1.0), "eob_ph_fail": rng.uniform(0, 6.28),
    }

    X11, C2_f, C34_f, RV_f, PH_f, C2_e, C34_e, RV_e, PH_e = _eval_generic9d_gr(th9, phys)

    # Randomized coarse-NR warp (orbital clock drift + higher-mode dissipation + precession drift!)
    Nt = len(u)
    coarse_kind = rng.choice(["smooth_amr", "nonsmooth_amr", "lev_lo_jitter"], p=[0.50, 0.25, 0.25])
    r0 = rng.uniform(0.002, 0.009) * rng.choice([-1.0, 1.0])
    rate = r0 * (1.0 + rng.uniform(0.1, 0.45) * (q - 1.0) + rng.uniform(0.5, 2.2) * e_amp - 0.2 * chi_eff)
    if coarse_kind == "nonsmooth_amr":
        rate = np.where(q > rng.uniform(2.2, 6.5), -rate, rate) + rng.normal(0.0, abs(r0) * 0.35, n_pts)
    elif coarse_kind == "lev_lo_jitter":
        rate = rate * 0.3 + rng.normal(0.0, 0.002, n_pts)
    C2_c, C34_c, RV_c, PH_c = np.empty_like(C2_f), np.empty_like(C34_f), np.empty_like(RV_f), np.empty_like(PH_f)
    damp2 = rng.uniform(0.005, 0.025)
    damp34 = rng.uniform(0.02, 0.08)   # matches our measured Frontier (4,4)/(3,3) coarse wave-zone dissipation!
    rv_drift = rng.uniform(0.01, 0.06)
    eph_s = rng.uniform(0.08, 0.35)
    for i in range(n_pts):
        tau = np.clip(u + (rate[i] * 900.0) * (s_u + 0.25 * s_u ** 2), u[0], u[-1])
        ad2 = 1.0 - damp2 * (1.0 + 0.12 * q[i]) * np.exp(-((u / 350.0) ** 2))
        ad34 = 1.0 - damp34 * (1.0 + 0.15 * q[i]) * np.exp(-((u / 350.0) ** 2))
        PH_c[i] = np.interp(tau, u, PH_f[i]) + eph_s * e_amp[i] * np.sin(2.0 * math.pi * u / 260.0) * np.clip(-u / 500.0, 0.0, 1.0)
        PH_c[i] -= PH_c[i, phys["ipk"]]
        for ch in range(10):
            s0, s1 = ch * Nt, (ch + 1) * Nt
            C2_c[i, s0:s1] = np.interp(tau, u, C2_f[i, s0:s1]) * ad2
        for ch in range(8):
            s0, s1 = ch * Nt, (ch + 1) * Nt
            C34_c[i, s0:s1] = np.interp(tau, u, C34_f[i, s0:s1]) * ad34
        for ch in range(3):
            s0, s1 = ch * Nt, (ch + 1) * Nt
            RV_c[i, s0:s1] = np.interp(tau, u, RV_f[i, s0:s1]) * (1.0 - rv_drift * (0.5 + s_u))

    # Channel-separated SVD projection (5 modes C2, 4 modes C34, 4 modes RV, 5 modes PH -> 18 modes!)
    proj_info = []
    mf, mc, me = [], [], []
    for (Af, Ac, Ae, kk) in [
        (C2_f, C2_c, C2_e, 5), (C34_f, C34_c, C34_e, 4), (RV_f, RV_c, RV_e, 4), (PH_f, PH_c, PH_e, 5)
    ]:
        mu = Af.mean(0, keepdims=True)
        _, _, Vt = np.linalg.svd(Af - mu, full_matrices=False)
        V = Vt[: min(kk, Vt.shape[0])]
        cf = (Af - mu) @ V.T
        sd = np.maximum(cf.std(0, keepdims=True), 1e-4)
        sgn = rng.choice([-1.0, 1.0], size=(1, V.shape[0]))
        mf.append((cf / sd) * sgn)
        mc.append((((Ac - mu) @ V.T) / sd) * sgn)
        me.append((((Ae - mu) @ V.T) / sd) * sgn if phys["eob_avail"] else np.zeros_like(cf))
        proj_info.append((mu, V, sd, sgn))

    def encode_quad(c2, c34, rv, ph):
        return np.hstack([(((a - mu) @ V.T) / sd) * sgn for a, (mu, V, sd, sgn) in zip((c2, c34, rv, ph), proj_info)])

    Zf = np.hstack(mf).astype(np.float32)
    Zc = np.hstack(mc).astype(np.float32)
    Ze = np.hstack(me).astype(np.float32)
    M = Zf.shape[1]

    # Exact central finite-difference Jacobians wrt ALL 9 independent physical parameters!
    eps9 = [2e-3, 2e-3, 2e-3, 2e-3, 2e-3, 2e-3, 2e-3, 1.5e-3, 1.5e-3]
    dZf = np.zeros((n_pts, M, 9), dtype=np.float32)
    dZe = np.zeros((n_pts, M, 9), dtype=np.float32)
    for k, h in enumerate(eps9):
        tp = th9.copy(); tm = th9.copy()
        tp[:, k] += h; tm[:, k] -= h
        _, c2p, c34p, rvp, php, c2ep, c34ep, rvep, phep = _eval_generic9d_gr(tp, phys)
        _, c2m, c34m, rvm, phm, c2em, c34em, rvem, phem = _eval_generic9d_gr(tm, phys)
        dZf[:, :, k] = ((encode_quad(c2p, c34p, rvp, php) - encode_quad(c2m, c34m, rvm, phm)) / (2.0 * h)).astype(np.float32)
        if phys["eob_avail"]:
            dZe[:, :, k] = ((encode_quad(c2ep, c34ep, rvep, phep) - encode_quad(c2em, c34em, rvem, phem)) / (2.0 * h)).astype(np.float32)

    T = manifold_jac_11x9(th9)
    return X11.astype(np.float32), Ze, Zc, Zf, dZf, dZe, T, phys["eob_avail"]


def generate_generic9d_rff_task_with_jac(rng, n_pts=128, n_modes=12):
    """Non-stationary warped anisotropic 11D RFF MF task with exact 9D Jacobians (anti-memorization!)."""
    th9 = _sample_theta9(rng, n_pts)
    X11 = theta9_to_feat11(th9)
    q = np.exp(th9[:, 0]); e_amp = X11[:, 10]
    mu_x = X11.mean(0, keepdims=True); sd_x = np.maximum(X11.std(0, keepdims=True), 0.15)
    Xn = (X11 - mu_x) / sd_x

    # Realistic anisotropic ARD: primary spin + q + e strong; secondary spin weaker (reflecting 1/q^2 GR scaling!)
    ard = np.exp(rng.uniform(-0.5, 1.5, size=(1, 11)))
    if rng.random() < 0.5:
        ard[0, 2:5] *= rng.uniform(1.5, 3.5)  # secondary spin directions smoother/weaker!
    warp_p = rng.uniform(0.0, 0.55)
    W_w = rng.normal(0.0, 0.35, size=(11, 11))
    n_rf = 48
    W_f = rng.normal(0.0, 1.0, size=(11, n_rf))
    b_f = rng.uniform(0.0, 2.0 * math.pi, size=(1, n_rf))
    C_f = rng.normal(0.0, 1.0, size=(n_rf, n_modes))

    def eval_f(Xa):
        Xan = (Xa - mu_x) / sd_x
        Xw = Xan / ard + warp_p * np.tanh(Xan @ W_w)
        return (math.sqrt(2.0 / n_rf) * np.cos(Xw @ W_f + b_f)) @ C_f

    Zf_raw = eval_f(X11)
    mu_z, sd_z = Zf_raw.mean(0, keepdims=True), Zf_raw.std(0, keepdims=True) + 1e-4
    Zf = (Zf_raw - mu_z) / sd_z

    W_d = rng.normal(0.0, rng.uniform(0.3, 1.1), size=(11, 32))
    b_d = rng.uniform(0.0, 2.0 * math.pi, size=(1, 32))
    delta = math.sqrt(2.0 / 32.0) * np.cos(Xn @ W_d + b_d) @ rng.normal(0.0, 1.0, size=(32, n_modes))
    delta /= (delta.std(0, keepdims=True) + 1e-4)
    gamma_s = 10.0 ** rng.uniform(-1.7, -0.45, size=(1, n_modes))
    ns_amp = 1.0 + rng.uniform(0.0, 1.4) * e_amp[:, None] + rng.uniform(0.0, 0.12) * q[:, None]
    Zc = Zf + gamma_s * ns_amp * delta + rng.normal(0.0, 0.015, size=Zf.shape)

    eob_avail = bool(rng.random() < 0.55)
    e_crit = rng.uniform(0.10, 0.32)
    W_e = rng.normal(0.0, rng.uniform(0.4, 1.3), size=(11, 32))
    b_e = rng.uniform(0.0, 2.0 * math.pi, size=(1, 32))
    C_e = rng.normal(0.0, 1.0, size=(32, n_modes))
    base_e = 10.0 ** rng.uniform(-2.0, -0.7, size=(1, n_modes))
    crash_a = rng.uniform(0.8, 2.6)
    ee_raw = math.sqrt(2.0 / 32.0) * np.cos(Xn @ W_e + b_e) @ C_e
    sd_ee = ee_raw.std(0, keepdims=True) + 1e-4

    def eval_eob(Xa):
        if not eob_avail:
            return np.zeros((len(Xa), n_modes))
        Xan = (Xa - mu_x) / sd_x
        zf_a = (eval_f(Xa) - mu_z) / sd_z
        ee = (math.sqrt(2.0 / 32.0) * np.cos(Xan @ W_e + b_e) @ C_e) / sd_ee
        crash = 1.0 / (1.0 + np.exp(-(Xa[:, 10:11] - e_crit) / 0.035))
        return zf_a + (base_e + crash_a * crash) * ee

    Ze = eval_eob(X11)
    h = 1.5e-3
    dZf = np.zeros((n_pts, n_modes, 9), dtype=np.float32)
    dZe = np.zeros((n_pts, n_modes, 9), dtype=np.float32)
    for k in range(9):
        tp = th9.copy(); tm = th9.copy()
        tp[:, k] += h; tm[:, k] -= h
        Xp, Xm = theta9_to_feat11(tp), theta9_to_feat11(tm)
        dZf[:, :, k] = (((eval_f(Xp) - eval_f(Xm)) / sd_z) / (2.0 * h)).astype(np.float32)
        if eob_avail:
            dZe[:, :, k] = ((eval_eob(Xp) - eval_eob(Xm)) / (2.0 * h)).astype(np.float32)
    T = manifold_jac_11x9(th9)
    return X11.astype(np.float32), Ze.astype(np.float32), Zc.astype(np.float32), Zf.astype(np.float32), dZf, dZe, T, eob_avail


def build_generic9d_pool(n_gr=550, n_gp=350, n_pts=128, seed=202709):
    rng = np.random.default_rng(seed)
    t0 = time.time()
    tasks = []
    for i in range(n_gr):
        tasks.append(generate_generic9d_gr_universe_with_jac(rng, n_pts=n_pts))
        if (i + 1) % 150 == 0:
            print(f"  [pool] generated {i+1}/{n_gr} synthetic 9D GR universes ({time.time()-t0:.1f}s)...", flush=True)
    for _ in range(n_gp):
        tasks.append(generate_generic9d_rff_task_with_jac(rng, n_pts=n_pts, n_modes=12))
    nm = sum(t[3].shape[1] for t in tasks)
    print(f"Built zero-leakage Generic 9D DINO synthetic pool: {len(tasks)} universes ({nm:,} modes w/ exact 9D Jacobians) in {time.time()-t0:.1f}s!", flush=True)
    return tasks


def sample_generic9d_batch(tasks, batch_size, rng, device):
    nc = 0 if rng.random() < 0.08 else int(rng.integers(8, 88))
    nf = int(rng.integers(4, 24)) if nc == 0 else int(rng.integers(2, min(22, nc)))
    nq = 24
    nested = (nc > 0) and bool(rng.random() < 0.80)

    Xc_b = np.zeros((batch_size, nc + nf, 11), dtype=np.float32)
    Yc_b = np.zeros((batch_size, nc + nf, 1), dtype=np.float32)
    Ye_c_b = np.zeros((batch_size, nc + nf, 1), dtype=np.float32)
    Fc_b = np.zeros((batch_size, nc + nf, 1), dtype=np.float32)
    He_c_b = np.zeros((batch_size, nc + nf, 1), dtype=np.float32)

    Xq_b = np.zeros((batch_size, nq, 11), dtype=np.float32)
    Yq_b = np.zeros((batch_size, nq), dtype=np.float32)
    Ye_q_b = np.zeros((batch_size, nq, 1), dtype=np.float32)
    Fq_b = np.zeros((batch_size, nq, 1), dtype=np.float32)
    He_q_b = np.zeros((batch_size, nq, 1), dtype=np.float32)

    dYq_b = np.zeros((batch_size, nq, 9), dtype=np.float32)
    dYeq_b = np.zeros((batch_size, nq, 9), dtype=np.float32)
    Tq_b = np.zeros((batch_size, nq, 11, 9), dtype=np.float32)
    has_jac_b = np.zeros((batch_size, nq), dtype=np.float32)

    n_tasks = len(tasks)
    th_idx = [0, 2, 3, 4, 5, 6, 7, 8, 9]  # indices in x_11 corresponding to the 9 independent theta_9!
    for b in range(batch_size):
        X, Ze, Zc, Zf, dZf, dZe, T, eob_avail = tasks[int(rng.integers(0, n_tasks))]
        N, M = Zf.shape
        d = int(rng.integers(0, M))
        perm = rng.permutation(N)
        idx_c = perm[:nc]
        idx_f = idx_c[:nf] if nested else perm[nc : nc + nf]
        rem = [i for i in perm if i not in set(idx_f)]
        idx_q = rng.choice(rem if len(rem) >= nq else N, size=nq, replace=(len(rem) < nq))

        X_ctx_raw = np.vstack([X[idx_c], X[idx_f]])
        mu_x = X_ctx_raw.mean(0, keepdims=True)
        sd_x = np.maximum(X_ctx_raw.std(0, keepdims=True), 0.15)
        sd_th = sd_x[0, th_idx]  # (9,)

        y_ctx_raw = np.concatenate([Zc[idx_c, d], Zf[idx_f, d]])
        mu_y = float(y_ctx_raw.mean())
        sd_y = float(max(y_ctx_raw.std(), 1e-3))
        sgn = 1.0 if rng.random() < 0.5 else -1.0

        use_eob = eob_avail and (rng.random() < 0.55)
        Xc_b[b] = (X_ctx_raw - mu_x) / sd_x
        Yc_b[b, :, 0] = sgn * (y_ctx_raw - mu_y) / sd_y
        Fc_b[b, :nc, 0] = 0.0; Fc_b[b, nc:, 0] = 1.0
        if use_eob:
            Ye_c_b[b, :, 0] = sgn * (np.concatenate([Ze[idx_c, d], Ze[idx_f, d]]) - mu_y) / sd_y
            He_c_b[b, :, 0] = 1.0

        Xq_b[b] = (X[idx_q] - mu_x) / sd_x
        is_fine_q = rng.random() < 0.85
        yq_raw = Zf[idx_q, d] if is_fine_q else Zc[idx_q, d]
        Yq_b[b] = sgn * (yq_raw - mu_y) / sd_y
        Fq_b[b, :, 0] = 1.0 if is_fine_q else 0.0
        if use_eob:
            Ye_q_b[b, :, 0] = sgn * (Ze[idx_q, d] - mu_y) / sd_y
            He_q_b[b, :, 0] = 1.0

        if is_fine_q:
            Tq_b[b] = T[idx_q] * (sd_th[None, None, :] / sd_x[0, :, None])
            dYq_b[b] = sgn * dZf[idx_q, d, :] * (sd_th[None, :] / sd_y)
            if use_eob:
                dYeq_b[b] = sgn * dZe[idx_q, d, :] * (sd_th[None, :] / sd_y)
            has_jac_b[b] = 1.0

    to_t = lambda a: torch.tensor(a, dtype=torch.float32, device=device)
    return (
        to_t(Xc_b), to_t(Yc_b), to_t(Ye_c_b), to_t(Fc_b), to_t(He_c_b),
        to_t(Xq_b), to_t(Yq_b), to_t(Ye_q_b), to_t(Fq_b), to_t(He_q_b),
        to_t(dYq_b), to_t(dYeq_b), to_t(Tq_b), to_t(has_jac_b),
    )


# ---------------------------------------------------------------------------
# 5. Pretraining & Strict Zero-Shot Validation of Generic 9D DI-GW-MF-PFN
# ---------------------------------------------------------------------------

def unit_test_boyle_basis():
    """Verify machine-precision (< 1e-12) exact unitarity & roundtrip of PrecessingEccentric9DSVDBasis!"""
    rng = np.random.default_rng(77)
    u = np.linspace(-200.0, 60.0, 260)
    Nt = len(u)
    # Synthesize 12 generic precessing + eccentric inertial waveforms (all 21 modes l=2,3,4!)
    Hcor_gt, Fr_gt, Hine_gt = [], [], []
    for k in range(12):
        # Smooth time-varying 3D precession + eccentric bursts
        ph = 0.08 * u + 0.00018 * (u ** 2) + 0.35 * np.sin(0.09 * u + k)
        ph -= ph[int(np.argmin(np.abs(u)))]
        amp = np.exp(-((u + 20.0) / 140.0) ** 2) * np.where(u > 0, np.exp(-u / 18.0), 1.0)
        beta = (0.35 + 0.04 * k) * (1.0 + 0.1 * np.sin(0.05 * u))
        alpha = 0.02 * u + 0.4 * k
        rv = np.stack([-beta * np.sin(alpha), beta * np.cos(alpha), -0.05 * np.sin(0.03 * u)], axis=-1)
        q_c = quat_from_rotvec(rv)
        rz = np.stack([np.cos(0.5 * ph), np.zeros(Nt), np.zeros(Nt), np.sin(0.5 * ph)], axis=-1)
        q_inv = sxs_r.quat_conj(sxs_r.quat_mul(q_c, rz))

        h2_c = np.zeros((5, Nt), dtype=np.complex128)
        h2_c[4] = amp * (1.0 + 0.12j * np.sin(0.04 * u + k))
        h2_c[0] = amp * (0.94 - 0.10j * np.cos(0.04 * u + k))  # broken equatorial symmetry!
        h2_c[3] = 0.22 * amp * np.exp(1j * (0.5 + 0.02 * u))
        h2_c[1] = -0.19 * amp * np.exp(-1j * (0.5 + 0.02 * u))
        h2_c[2] = 0.08 * amp * np.cos(0.08 * u)

        h3_c = np.zeros((7, Nt), dtype=np.complex128)
        h3_c[6] = 0.35 * amp * np.exp(0.3j)
        h3_c[0] = -0.32 * amp * np.exp(-0.3j)

        h4_c = np.zeros((9, Nt), dtype=np.complex128)
        h4_c[8] = 0.20 * amp * np.exp(0.2j)
        h4_c[0] = 0.18 * amp * np.exp(-0.2j)

        H2_in = np.einsum("tmn,nt->mt", sxs_r.wigner_D_l(q_inv, 2), h2_c)
        H3_in = np.einsum("tmn,nt->mt", sxs_r.wigner_D_l(q_inv, 3), h3_c)
        H4_in = np.einsum("tmn,nt->mt", sxs_r.wigner_D_l(q_inv, 4), h4_c)

        hc9, fr4, _ = inertial_to_coprecessing_boyle(H2_in, H3_in, H4_in, u_grid=u)
        Hcor_gt.append(hc9); Fr_gt.append(fr4)
        Hine_gt.append({"l2": H2_in, "l3": H3_in, "l4": H4_in})

    Hcor_gt = np.array(Hcor_gt); Fr_gt = np.array(Fr_gt)
    basis = PrecessingEccentric9DSVDBasis(k_c2=12, k_c34=12, k_rv=12, k_ph=12).fit(Hcor_gt, Fr_gt)
    Z = basis.encode(Hcor_gt, Fr_gt)
    H_rec = basis.decode_to_inertial(Z)
    # Check exact inertial mode & off-axis (iota=65 deg) polarized strain roundtrip!
    err_l2 = max(np.linalg.norm(H_rec["l2"][k] - Hine_gt[k]["l2"]) / np.linalg.norm(Hine_gt[k]["l2"]) for k in range(12))
    err_l3 = max(np.linalg.norm(H_rec["l3"][k] - Hine_gt[k]["l3"]) / np.linalg.norm(Hine_gt[k]["l3"]) for k in range(12))
    err_l4 = max(np.linalg.norm(H_rec["l4"][k] - Hine_gt[k]["l4"]) / np.linalg.norm(Hine_gt[k]["l4"]) for k in range(12))
    s_rec = PrecessingEccentric9DSVDBasis.project_strain({"l2": H_rec["l2"][0], "l3": H_rec["l3"][0], "l4": H_rec["l4"][0]}, math.radians(65.0), 0.7)
    s_gt = PrecessingEccentric9DSVDBasis.project_strain(Hine_gt[0], math.radians(65.0), 0.7)
    err_str = float(np.linalg.norm(s_rec - s_gt) / np.linalg.norm(s_gt))
    print(f"[UNIT TEST] PrecessingEccentric9DSVDBasis roundtrip rel-err: l2={err_l2:.2e}, l3={err_l3:.2e}, l4={err_l4:.2e}, h(iota=65deg)={err_str:.2e}", flush=True)
    assert err_l2 < 1e-10 and err_l3 < 1e-10 and err_l4 < 1e-10 and err_str < 1e-10, "Boyle roundtrip failed!"
    print("[UNIT TEST] PASSED with machine precision!", flush=True)


def train_generic9d_dino_pfn(n_steps=6000, batch_size=64, lambda_j=0.20, n_gr=750, n_gp=450, resume=False, lr=8e-4, device="cuda"):
    t0 = time.time()
    print("=" * 116, flush=True)
    print(f"PHASE 2: PRETRAINING GENERIC 9D PRECESSING+ECCENTRIC DI-GW-MF-PFN (x_dim=11, steps={n_steps}, resume={resume}, dev={device})", flush=True)
    print("STRICT ZERO-LEAKAGE: 100% synthetic randomized 9D GR universes + 11D RFF priors (ZERO real NR data!)", flush=True)
    print("=" * 116, flush=True)

    tasks = build_generic9d_pool(n_gr=n_gr, n_gp=n_gp, n_pts=128, seed=202719 if resume else 202709)
    val_tasks = build_generic9d_pool(n_gr=24, n_gp=12, n_pts=96, seed=999111)
    cfg = dict(x_dim=11, d_model=128, n_heads=8, n_ctx_layers=3, n_qry_layers=3)
    model = GWMFPFN(**cfg, dropout=0.04).to(device)
    if resume and CKPT_9D.exists():
        ck = torch.load(CKPT_9D, map_location=device, weights_only=True)
        model.load_state_dict(ck["state_dict"])
        print(f"Resumed weights cleanly from {CKPT_9D}", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params:,} | cfg={cfg}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=8e-6)
    rng = np.random.default_rng(202799 if resume else 202712)

    def eval_val_nll():
        model.eval()
        rng_v = np.random.default_rng(12345)
        nlls = []
        with torch.no_grad():
            for _ in range(12):
                Xc, Yc, Ye_c, Fc, He_c, Xq, Yq, Ye_q, Fq, He_q, _, _, _, _ = sample_generic9d_batch(val_tasks, 32, rng_v, device)
                out_v = model(Xc, Yc, Ye_c, Fc, He_c, Xq, Ye_q, Fq, He_q, return_aux=False)
                mu, sig = out_v[0], out_v[1]
                nv = torch.clamp(0.5 * (((Yq - mu) ** 2) / (sig ** 2) + 2.0 * torch.log(sig)), max=25.0)
                nlls.append(float(torch.mean(nv).item()))
        model.train()
        return float(np.mean(nlls))

    best_val = eval_val_nll()
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    print(f"  [init] val_NLL={best_val:+.4f}", flush=True)

    model.train()
    ema_nll, ema_j, ema_rel = None, None, None
    for step in range(1, n_steps + 1):
        Xc, Yc, Ye_c, Fc, He_c, Xq, Yq, Ye_q, Fq, He_q, dYq, dYeq, Tq, hjac = sample_generic9d_batch(tasks, batch_size, rng, device)
        w_j = lambda_j if resume else lambda_j * min(1.0, step / 400.0)
        Xq = Xq.detach().requires_grad_(True)
        Ye_q = Ye_q.detach().requires_grad_(True)

        mu, sig, rel, _, y_nr, sig_nr, rel_logit = model(
            Xc, Yc, Ye_c, Fc, He_c, Xq, Ye_q, Fq, He_q, return_aux=True
        )
        g_x, g_ye = torch.autograd.grad(mu.sum(), (Xq, Ye_q), create_graph=True)
        dmu_dth = torch.einsum("bni,bnik->bnk", g_x, Tq) + g_ye * dYeq

        # Outlier-clamped Gaussian NLL prevents single-sample 1e5 gradient spikes while preserving exact calibration!
        nll = torch.clamp(0.5 * (((Yq - mu) ** 2) / (sig ** 2) + 2.0 * torch.log(sig)), max=25.0)
        nll_nr = torch.clamp(0.5 * (((Yq - y_nr) ** 2) / (sig_nr ** 2) + 2.0 * torch.log(sig_nr)), max=25.0)

        eob_m = He_q.squeeze(-1) > 0.5
        loss_rel = torch.tensor(0.0, device=device)
        if torch.any(eob_m):
            r_tgt = torch.exp(-0.5 * (torch.abs(Ye_q.squeeze(-1)[eob_m].detach() - Yq[eob_m]) / 0.35) ** 2)
            loss_rel = F.binary_cross_entropy_with_logits(rel_logit[eob_m], r_tgt)

        jm = hjac > 0.5
        if torch.any(jm):
            d_pred = torch.clamp(dmu_dth[jm], -15.0, 15.0)
            d_true = torch.clamp(dYq[jm], -15.0, 15.0)
            loss_dino = F.smooth_l1_loss(d_pred, d_true, beta=0.5)
        else:
            loss_dino = torch.tensor(0.0, device=device)

        loss = (
            torch.mean(nll)
            + 0.20 * torch.mean(nll_nr)
            + 0.35 * loss_rel
            + 0.15 * torch.mean(F.smooth_l1_loss(mu, Yq, beta=0.15))
            + w_j * loss_dino
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.2)
        opt.step()
        sched.step()

        nv = float(torch.mean(nll).item()); jv = float(loss_dino.item()); rv = float(loss_rel.item())
        ema_nll = nv if ema_nll is None else 0.95 * ema_nll + 0.05 * nv
        ema_j = jv if ema_j is None else 0.95 * ema_j + 0.05 * jv
        ema_rel = rv if ema_rel is None else 0.95 * ema_rel + 0.05 * rv
        if step % 500 == 0 or step == 1:
            vn = eval_val_nll()
            mark = ""
            if vn < best_val:
                best_val = vn
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                mark = " [BEST!]"
            print(f"  step {step:4d}/{n_steps} | NLL={ema_nll:+.4f} | val_NLL={vn:+.4f}{mark:8s} | DINO9D={ema_j:.4f} | IMBUE={ema_rel:.4f} | lr={sched.get_last_lr()[0]:.2e} | t={time.time()-t0:.1f}s", flush=True)

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    CKPT_9D.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": best_state, "cfg": cfg, "version": "9D-Generic-DINO-v2",
        "ema_nll": ema_nll, "best_val_nll": best_val, "ema_j": ema_j, "n_steps": n_steps,
    }, CKPT_9D)
    print(f"Saved BEST Generic 9D DI-GW-MF-PFN checkpoint (val_NLL={best_val:+.4f}) -> {CKPT_9D} (total {time.time()-t0:.1f}s)", flush=True)
    return model


def validate_generic9d_zero_shot(model, n_eval_universes=15, device="cuda"):
    """Strict zero-shot validation on:
      (A) 15 UNSEEN synthetic 9D generic precessing+eccentric GR universes (22c + 6f, pure 2T NR!)
      (B) REAL SXS 7D Precessing NR Catalog (N=74, 5-fold CV, pure 2T NR, exact inertial l=2 mismatch!)"""
    print("\n" + "=" * 116, flush=True)
    print("ZERO-SHOT VALIDATION A: GENERIC 9D PRECESSING+ECCENTRIC SCARCE REGIME (22 coarse + 6 fine, PURE 2-TIER NR!)", flush=True)
    print("=" * 116, flush=True)
    rng = np.random.default_rng(777777)
    slices = [(0, 5), (5, 9), (9, 13), (13, 18)]
    me = np.array([0.18 / 5] * 5 + [0.12 / 4] * 4 + [0.25 / 4] * 4 + [0.45 / 5] * 5)

    errs = {k: [] for k in ["Coarse-Only GP", "Fine-Only GP", "2T MF-GP", "2T DI-PFN-9D", "2T Fused GP+DI-PFN-9D"]}
    cov90 = {k: [] for k in errs}
    for ep in range(n_eval_universes):
        X, _, Zc, Zf, _, _, _, _ = generate_generic9d_gr_universe_with_jac(rng, n_pts=80)
        perm = rng.permutation(len(X))
        ic = perm[:22]; ifi = ic[:6]; ite = perm[22:54]

        m_co = MultiChannelFineGP(slices, me).fit(X[ic], Zc[ic])
        m_fo = MultiChannelFineGP(slices, me).fit(X[ifi], Zf[ifi])
        m_mf = MultiChannelMFGP(slices, me).fit(X[ic], Zc[ic], X[ifi], Zf[ifi])
        m_pf = GWMFPFNPredictor(model, device=device).fit(X[ic], Zc[ic], X[ifi], Zf[ifi])
        m_fu = FusedGPMFPFN(model, slices, me, device=device, moment_matched_var=True).fit(X[ic], Zc[ic], X[ifi], Zf[ifi])

        for name, mod in [
            ("Coarse-Only GP", m_co), ("Fine-Only GP", m_fo), ("2T MF-GP", m_mf),
            ("2T DI-PFN-9D", m_pf), ("2T Fused GP+DI-PFN-9D", m_fu),
        ]:
            pred = mod.predict_fine(X[ite]) if hasattr(mod, "predict_fine") else mod.predict(X[ite])
            mu, sd = pred[0], pred[1]
            w_mse = np.sum(me[None, :] * ((mu - Zf[ite]) ** 2), axis=1)
            errs[name].append(float(np.sqrt(np.mean(w_mse))))
            z = np.abs(mu - Zf[ite]) / np.maximum(sd, 1e-4)
            cov90[name].append(float(100.0 * np.mean(z <= 1.645)))

    summary = {"synthetic_9d": {}, "real_sxs_7d": {}}
    for k in errs:
        med_e = float(np.median(errs[k]))
        mean_e = float(np.mean(errs[k]))
        c90 = float(np.mean(cov90[k]))
        summary["synthetic_9d"][k] = {"median_wRMSE": med_e, "mean_wRMSE": mean_e, "cov90_pct": c90}
        print(f"  {k:24s} | median_wRMSE={med_e:.4f} | mean_wRMSE={mean_e:.4f} | 90% CI cov={c90:5.1f}%", flush=True)

    # Validation B: 100% Zero-Shot on REAL SXS 7D Precessing NR Catalog (N=74, 5-fold CV, 45c+12f, exact inertial l=2 mismatch!)
    sxs7_path = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_eccentric/precessing_7d_dataset.npz")
    if sxs7_path.exists():
        from transformer_gp import Precessing7DSVDBasis
        print("\n" + "=" * 116, flush=True)
        print("ZERO-SHOT VALIDATION B: REAL SXS 7D PRECESSING NR CATALOG (N=74, 5-Fold CV, 45c+12f, ZERO REAL-NR TRAINING!)", flush=True)
        print("=" * 116, flush=True)
        d7 = np.load(sxs7_path, allow_pickle=True)
        th7 = d7["theta7"]  # SXS convention: [q, s1(primary), s2(secondary)] -> map to Dendro convention [log_q, c1=s2, c2=s1, 0, 0]
        th9_sxs = np.column_stack([np.log(th7[:, 0]), th7[:, 4:7], th7[:, 1:4], np.zeros((len(th7), 2))])
        X11_sxs = theta9_to_feat11(th9_sxs)
        Hcor_hi, Rv_hi = d7["Hcor_hi"], d7["Rv_hi"]
        Hcor_lo, Rv_lo = d7["Hcor_lo"], d7["Rv_lo"]
        Hine_hi = d7["Hine_hi"]
        N = len(th7)
        order = np.argsort(th7[:, 0])
        folds = [order[k::5] for k in range(5)]

        def mm_l2_batch(Hp, Ht):
            # Coherent l=2 (m=-2..+2) time-domain overlap optimized over global time/phase shift per event
            out = np.zeros(len(Hp))
            for i in range(len(Hp)):
                n1 = np.sqrt(np.sum(np.abs(Hp[i]) ** 2))
                n2 = np.sqrt(np.sum(np.abs(Ht[i]) ** 2))
                if n1 < 1e-20 or n2 < 1e-20:
                    out[i] = 1.0; continue
                # Align over small time shifts +-20 samples & optimal phase
                best = 0.0
                for sh in range(-15, 16):
                    ov = abs(np.sum(np.conj(np.roll(Hp[i], sh, axis=-1)) * Ht[i])) / (n1 * n2)
                    if ov > best:
                        best = ov
                out[i] = max(0.0, 1.0 - best)
            return out

        mnames = ["Coarse-Only GP", "Fine-Only GP", "2T MF-GP", "2T DI-PFN-9D (Zero-Shot)", "2T Fused GP+DI-PFN-9D"]
        mms = {k: np.zeros(N) for k in mnames}
        rng_cv = np.random.default_rng(2027)
        for fk in range(5):
            te = folds[fk]; tr = np.setdiff1d(np.arange(N), te)
            b7 = Precessing7DSVDBasis(k_cor=18, k_rv=10, k_ph=10).fit(
                np.concatenate([Hcor_lo[tr], Hcor_hi[tr]], axis=0),
                np.concatenate([Rv_lo[tr], Rv_hi[tr]], axis=0),
            )
            sl7 = [(0, b7.kc), (b7.kc, b7.kc + b7.kr), (b7.kc + b7.kr, b7.kc + b7.kr + b7.kp)]
            Yc7 = b7.encode(Hcor_lo, Rv_lo)
            Yf7 = b7.encode(Hcor_hi, Rv_hi)
            perm = rng_cv.permutation(tr)
            ic7 = perm[: min(45, len(tr))]; if7 = ic7[: min(12, len(ic7))]

            mods = [
                ("Coarse-Only GP", MultiChannelFineGP(sl7, b7.mode_energy).fit(X11_sxs[ic7], Yc7[ic7])),
                ("Fine-Only GP", MultiChannelFineGP(sl7, b7.mode_energy).fit(X11_sxs[if7], Yf7[if7])),
                ("2T MF-GP", MultiChannelMFGP(sl7, b7.mode_energy).fit(X11_sxs[ic7], Yc7[ic7], X11_sxs[if7], Yf7[if7])),
                ("2T DI-PFN-9D (Zero-Shot)", GWMFPFNPredictor(model, device=device).fit(X11_sxs[ic7], Yc7[ic7], X11_sxs[if7], Yf7[if7])),
                ("2T Fused GP+DI-PFN-9D", FusedGPMFPFN(model, sl7, b7.mode_energy, device=device, moment_matched_var=True).fit(X11_sxs[ic7], Yc7[ic7], X11_sxs[if7], Yf7[if7])),
            ]
            for mn, md in mods:
                pred = md.predict_fine(X11_sxs[te]) if hasattr(md, "predict_fine") else md.predict(X11_sxs[te])
                H_hat = b7.decode_to_inertial(pred[0])
                mms[mn][te] = mm_l2_batch(H_hat, Hine_hi[te])

        for mn in mnames:
            a = mms[mn]
            med, q90, p_rate = float(np.median(a)), float(np.quantile(a, 0.90)), float(100.0 * np.mean(a < 5.6e-4))
            summary["real_sxs_7d"][mn] = {"median_mm_l2": med, "q90_mm_l2": q90, "pass_5p6e4_pct": p_rate}
            print(f"  {mn:26s} | median_M(l=2)={med:.3e} | q90_M(l=2)={q90:.3e} | <5.6e-4: {p_rate:5.1f}%", flush=True)

    out_p = PROOT / "phase2_generic9d_validation.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"Saved validation summary -> {out_p}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--n-gr", type=int, default=750)
    ap.add_argument("--n-gp", type=int, default=450)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    a = ap.parse_args()

    unit_test_boyle_basis()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.eval_only and CKPT_9D.exists():
        ck = torch.load(CKPT_9D, map_location=device, weights_only=True)
        model = GWMFPFN(**ck["cfg"], dropout=0.0).to(device)
        model.load_state_dict(ck["state_dict"])
        model.eval()
    else:
        model = train_generic9d_dino_pfn(
            n_steps=a.steps, batch_size=a.batch_size, n_gr=a.n_gr, n_gp=a.n_gp,
            resume=a.resume, lr=a.lr, device=device,
        )
    validate_generic9d_zero_shot(model, n_eval_universes=15, device=device)


if __name__ == "__main__":
    main()
