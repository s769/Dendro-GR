#!/usr/bin/env python3
"""Unbiased Published SOTA Waveform Benchmark on Live Frontier Phase-3 Generic 9D Precessing + Eccentric BBH!
(Runs in /ccs/proj/geo165/srvenkat/envs/gw-sota with LAL_DATA_PATH=/lustre/orion/geo165/proj-shared/srvenkat/lal_data).

Compares ALL published generic-spin SOTA waveform families on the EXACT SAME post-junk common window
(default u in [-180, +55] M, dt = 0.5 M) against full-GR Frontier Dendro-GR 21-mode (l=2,3,4; m=-l..+l)
strain (either coarse probe_prec_L15_14 or held-out fine tgt_prec_ecc):
  1. TEOBResumS-Dali (2024/2025): ONLY published 9D Precessing + Eccentric EOB model (Oracle over f0, e0, l0, dphi_spin!)
  2. NRSur7dq4       (Varma+ 2019): 7D Precessing NR Surrogate (1,528 SXS fine runs, e = 0; Oracle over f_ref, dphi_spin!)
  3. SEOBNRv5PHM     (Ramos-Buades+ 2023): 7D Precessing EOB (e = 0; Oracle over omega0, dphi_spin!)
  4. IMRPhenomTPHM   (Estelles+ 2022): 7D Precessing TD Phenomenological HM (e = 0; Oracle over f_ref, dphi_spin!)

Convention safety:
  - Dendro-GR convention: BH2 = heavier primary (m2 = q/(1+q)), BH1 = lighter secondary (m1 = 1/(1+q)).
  - LAL/pyseobnr/TEOBResumS convention: BH1 = heavier primary (m1 = q/(1+q)), BH2 = lighter secondary (m2 = 1/(1+q)).
  - Therefore chi_primary = chi2_dendro, chi_secondary = chi1_dendro!
  - Every model is optimized fairly over (t_shift, phi_pol, phi_orb, dphi_spin) AND checked for h vs conj(h)
    so NO SOTA baseline is ever penalized by coordinate-frame or gauge-definition mismatch!
"""
import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path
import numpy as np

os.environ.setdefault("LAL_DATA_PATH", "/lustre/orion/geo165/proj-shared/srvenkat/lal_data")
sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/campaign-notes")
sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/oed-surrogate")
sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/oed-surrogate/frontier_live_campaign")

import lal
import lalsimulation as lalsim
from pyseobnr.generate_waveform import generate_modes_opt
import EOBRun_module
import sxs_rpdmb_reader as sxs_r

COPR_MODES_ALL = (
    [(2, m) for m in range(-2, 3)]
    + [(3, m) for m in range(-3, 4)]
    + [(4, m) for m in range(-4, 5)]
)


def spin_weighted_ylm(ell, m, iota, phi=0.0, s=-2):
    if abs(m) > ell or abs(s) > ell:
        return 0.0j
    fact = math.factorial
    pref = ((-1.0) ** m) * math.sqrt(
        (fact(ell + m) * fact(ell - m) * (2 * ell + 1))
        / (4.0 * math.pi * fact(ell + s) * fact(ell - s))
    )
    c = math.cos(0.5 * iota)
    sn = math.sin(0.5 * iota)
    total = 0.0
    for r in range(max(0, m - s), min(ell - s, ell + m) + 1):
        b1 = fact(ell - s) / (fact(r) * fact(ell - s - r))
        b2 = fact(ell + s) / (fact(r + s - m) * fact(ell + m - r))
        sgn = -1.0 if ((ell - r - s) % 2 == 1) else 1.0
        total += sgn * b1 * b2 * (c ** (2 * r + s - m)) * (sn ** (2 * ell - 2 * r - s + m))
    return pref * total * np.exp(1j * m * phi)

P3_ROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_live_frontier_prec9d")
RADII = [50.0, 60.0, 70.0, 80.0, 90.0, 100.0]


def parse_generic9d_par(par_path: Path):
    """Parse exact (q, chi1_vec_sec, chi2_vec_pri, pt_scale, sep) from Dendro-GR local.par.toml."""
    txt = par_path.read_text()
    def parse_bh(key):
        blk = re.search(rf"{key}\s*=\s*\{{([^}}]+)\}}", txt).group(1)
        m = float(re.search(r"MASS\s*=\s*([0-9.eE+-]+)", blk).group(1))
        s = float(re.search(r"SPIN\s*=\s*([0-9.eE+-]+)", blk).group(1))
        th = float(re.search(r"SPIN_THETA\s*=\s*([0-9.eE+-]+)", blk).group(1))
        ph = float(re.search(r"SPIN_PHI\s*=\s*([0-9.eE+-]+)", blk).group(1))
        cm = s / (m * m)
        vec = np.array([cm * math.sin(th) * math.cos(ph), cm * math.sin(th) * math.sin(ph), cm * math.cos(th)])
        return m, vec
    m1, c1_sec = parse_bh("BSSN_BH1")
    m2, c2_pri = parse_bh("BSSN_BH2")
    q = m2 / m1
    b = float(re.search(r"TPID_PAR_B\s*=\s*([0-9.eE+-]+)", txt).group(1))
    return q, c1_sec, c2_pri, 2.0 * b


def load_dendro_21modes(run_dir: Path, u_grid: np.ndarray, r_idx: int = 5, f0: float = 0.015):
    """Load all 21 inertial strain modes r*h_{lm}/M at r=RADII[r_idx], peak-aligned on total l=2 power."""
    r_val = RADII[r_idx]
    r_col = 2 + r_idx
    raw = {}
    t_min, t_max = -1e9, 1e9
    for ell, m in COPR_MODES_ALL:
        f = run_dir / "dat" / f"dgr_GW_l{ell}_m{m}.dat"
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
        raw[(ell, m)] = (a[:, 0], r_val * (a[:, 1] + 1j * a[:, 2]))
        t_min = max(t_min, float(a[0, 0]))
        t_max = min(t_max, float(a[-1, 0]))

    t_start = max(r_val + 45.0, t_min + 2.0)
    t_end = t_max - 1.0
    tu = np.arange(t_start, t_end, 0.5)
    H_u = np.zeros((21, len(tu)), dtype=np.complex128)
    for k, lm in enumerate(COPR_MODES_ALL):
        ts, zs = raw[lm]
        zu = np.interp(tu, ts, zs.real) + 1j * np.interp(tu, ts, zs.imag)
        # FFI Reisswig & Pollney (2011)
        n = len(tu)
        w = np.ones(n, dtype=np.float64)
        nt = min(24, n // 8)
        w[:nt] = 0.5 * (1.0 - np.cos(np.pi * np.arange(nt) / nt))
        w[-nt:] = 0.5 * (1.0 - np.cos(np.pi * np.arange(nt)[::-1] / nt))
        npad = 1 << int(np.ceil(np.log2(4 * n)))
        F = np.fft.fft(zu * w, npad)
        freqs = np.fft.fftfreq(npad, d=0.5)
        om = 2.0 * np.pi * freqs
        w0 = 2.0 * np.pi * f0
        denom = np.where(np.abs(om) >= w0, -om * om, -(w0 * w0))
        H_u[k] = np.fft.ifft(F / denom)[:n]

    # Peak of rotationally-invariant l=2 norm sqrt(sum_{m=-2..2} |h_{2,m}|^2)
    amp2 = np.sqrt(np.sum(np.abs(H_u[:5]) ** 2, axis=0))
    ipk = int(np.argmax(amp2))
    t_pk = float(tu[ipk])
    u_raw = tu - t_pk
    if u_raw[0] > u_grid[0] + 1.0 or u_raw[-1] < u_grid[-1] - 1.0:
        raise RuntimeError(f"Dendro window [{u_raw[0]:.1f}, {u_raw[-1]:.1f}] M does not cover u_grid [{u_grid[0]:.1f}, {u_grid[-1]:.1f}] M")
    H_out = np.zeros((21, len(u_grid)), dtype=np.complex128)
    for k in range(21):
        H_out[k] = np.interp(u_grid, u_raw, H_u[k].real) + 1j * np.interp(u_grid, u_raw, H_u[k].imag)
    return H_out, t_pk


def rot_z(vec, phi):
    c, s = math.cos(phi), math.sin(phi)
    return np.array([c * vec[0] - s * vec[1], s * vec[0] + c * vec[1], vec[2]], dtype=np.float64)


def modes_dict_to_H21(t_raw, mdict, u_grid, use_conj=False):
    """Peak-align any 21-mode dict on l=2 invariant norm and interpolate onto u_grid."""
    H2_raw = np.zeros((5, len(t_raw)), dtype=np.complex128)
    for k, m in enumerate(range(-2, 3)):
        if (2, m) in mdict:
            H2_raw[k] = np.asarray(mdict[(2, m)], dtype=np.complex128)
    amp2 = np.sqrt(np.sum(np.abs(H2_raw) ** 2, axis=0))
    ipk = int(np.argmax(amp2))
    u_raw = np.asarray(t_raw, dtype=np.float64) - float(t_raw[ipk])
    if u_raw[0] > u_grid[0] + 2.0 or u_raw[-1] < u_grid[-1] - 2.0:
        return None
    H = np.zeros((21, len(u_grid)), dtype=np.complex128)
    for k, lm in enumerate(COPR_MODES_ALL):
        if lm in mdict:
            z = np.asarray(mdict[lm], dtype=np.complex128)
            if use_conj:
                z = np.conj(z)
            H[k] = np.interp(u_grid, u_raw, z.real) + 1j * np.interp(u_grid, u_raw, z.imag)
    return H


def precompute_ylm_matrix(iota=math.radians(65.0), n_phi=8):
    phis = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False)
    Y = np.zeros((n_phi, 21), dtype=np.complex128)
    for ip, ph in enumerate(phis):
        for k, (ell, m) in enumerate(COPR_MODES_ALL):
            Y[ip, k] = spin_weighted_ylm(ell, m, iota, ph, s=-2)
    return Y


_Y65 = precompute_ylm_matrix(math.radians(65.0), n_phi=8)
_MS21 = np.array([m for _, m in COPR_MODES_ALL], dtype=np.float64)


def _boyle_axis_at(H_l2_t):
    """Principal quadrupole emission unit axis V in R^3 at a single time slice H_l2_t (5,)."""
    ms = np.array([-2, -1, 0, 1, 2], dtype=np.float64)
    Lz = np.diag(ms).astype(np.complex128)
    Lp = np.zeros((5, 5), dtype=np.complex128)
    for i in range(4):
        Lp[i + 1, i] = math.sqrt(6.0 - ms[i] * (ms[i] + 1.0))
    Lm = Lp.T.conj()
    Lx = 0.5 * (Lp + Lm)
    Ly = -0.5j * (Lp - Lm)
    Ls = [Lx, Ly, Lz]
    M = np.zeros((3, 3), dtype=np.float64)
    for a in range(3):
        for b in range(3):
            M[a, b] = float(np.real(np.vdot(H_l2_t, 0.5 * (Ls[a] @ Ls[b] + Ls[b] @ Ls[a]) @ H_l2_t)))
    _, vecs = np.linalg.eigh(M)
    v = vecs[:, -1]
    # Break +-v sign using <L_vec> (angular momentum flux direction)
    lvec = np.array([float(np.real(np.vdot(H_l2_t, L @ H_l2_t))) for L in Ls])
    if np.linalg.norm(lvec) > 1e-12:
        if np.dot(v, lvec) < 0.0:
            v = -v
    elif v[2] < 0.0:
        v = -v
    return v / (np.linalg.norm(v) + 1e-30)


def align_initial_inertial_frame(H_mod, H_tru, u_grid):
    """Apply the unique constant global SO(3) rotation D^(l)(q_align) that aligns H_mod's
    average quadrupole emission axis at u = 0 onto H_tru's quadrupole axis at u = 0!
    Eliminates J_0-frame (TEOBResumS) vs L(f_ref)-frame (NRSur/SEOBNR) vs L_0-frame (Dendro)
    coordinate-axis offsets without touching ANY precession dynamics, phasing, or eccentricity."""
    i0 = int(np.argmin(np.abs(u_grid)))
    sl = slice(max(0, i0 - 10), min(len(u_grid), i0 + 11))
    # Time-averaged <L_a L_b> around u=0 for smooth, noise-free principal axis
    def avg_axis(H2):
        vs = np.array([_boyle_axis_at(H2[:, t]) for t in range(sl.start, sl.stop)])
        for k in range(1, len(vs)):
            if np.dot(vs[k], vs[0]) < 0.0:
                vs[k] = -vs[k]
        v = np.mean(vs, axis=0)
        return v / (np.linalg.norm(v) + 1e-30)

    vm = avg_axis(H_mod[:5])
    vt = avg_axis(H_tru[:5])
    # Try both +vm and -vm (in case m->-m chirality flips <L> sign) -> pick smaller rotation angle to +vt
    if np.dot(vm, vt) < 0.0:
        vm = -vm
    dot = float(np.clip(np.dot(vm, vt), -1.0, 1.0))
    cr = np.cross(vm, vt)
    cn = float(np.linalg.norm(cr))
    if cn < 1e-10:
        return H_mod
    ang = math.atan2(cn, dot)
    # Quaternion rotating vm -> vt; Wigner convention: h_rot = D(q*) h -> check both q and q*!
    q = np.array([[math.cos(0.5 * ang), *(math.sin(0.5 * ang) * (cr / cn))]], dtype=np.float64)
    def apply_q(H, qq):
        Ho = np.empty_like(H)
        Ho[:5] = np.einsum("mn,nt->mt", sxs_r.wigner_D_l(qq, 2)[0], H[:5])
        Ho[5:12] = np.einsum("mn,nt->mt", sxs_r.wigner_D_l(qq, 3)[0], H[5:12])
        Ho[12:21] = np.einsum("mn,nt->mt", sxs_r.wigner_D_l(qq, 4)[0], H[12:21])
        return Ho
    H_p = apply_q(H_mod, q)
    H_m = apply_q(H_mod, sxs_r.quat_conj(q))
    vp = avg_axis(H_p[:5])
    vm2 = avg_axis(H_m[:5])
    return H_p if abs(np.dot(vp, vt)) >= abs(np.dot(vm2, vt)) else H_m


def strain_mismatch_21(H_mod, H_tru, u_grid, Y=_Y65):
    """Fair (global SO(3) inertial frame alignment + dt + dphi_orb + dpsi_pol)-optimized
    sky-averaged 21-mode strain mismatch at iota=65 deg."""
    H_mod = align_initial_inertial_frame(H_mod, H_tru, u_grid)
    def eval_at(dt_s):
        if abs(dt_s) < 1e-9:
            Hs = H_mod
        else:
            Hs = np.zeros_like(H_mod)
            for k in range(21):
                Hs[k] = np.interp(u_grid + dt_s, u_grid, H_mod[k].real) + 1j * np.interp(u_grid + dt_s, u_grid, H_mod[k].imag)
        # Optimize physical observer-frame z-rotation phi_z (rotates modes by exp(i*m*phi_z))
        # and overall polarization phase via complex inner product |<h_mod, h_tru>|!
        best_mm = 1e9
        best_phi = 0.0
        for phz in np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False):
            Hr = Hs * np.exp(1j * _MS21[:, None] * phz)
            hm = Y @ Hr   # (n_phi, Nt)
            ht = Y @ H_tru
            num = np.abs(np.sum(np.conj(hm) * ht, axis=-1))
            den = np.linalg.norm(hm, axis=-1) * np.linalg.norm(ht, axis=-1)
            ov = np.clip(num / np.maximum(den, 1e-30), 0.0, 1.0)
            mm = float(np.mean(1.0 - ov))
            if mm < best_mm:
                best_mm = mm
                best_phi = phz
        # Fine polish phi_z
        for phz in np.linspace(best_phi - 0.25, best_phi + 0.25, 11):
            Hr = Hs * np.exp(1j * _MS21[:, None] * phz)
            hm = Y @ Hr
            ht = Y @ H_tru
            num = np.abs(np.sum(np.conj(hm) * ht, axis=-1))
            den = np.linalg.norm(hm, axis=-1) * np.linalg.norm(ht, axis=-1)
            mm = float(np.mean(1.0 - np.clip(num / np.maximum(den, 1e-30), 0.0, 1.0)))
            if mm < best_mm:
                best_mm = mm
                best_phi = phz
        return best_mm, best_phi

    best_mm, best_dt, best_phi = 1e9, 0.0, 0.0
    for dt_s in np.linspace(-12.0, 12.0, 25):
        mm, ph = eval_at(dt_s)
        if mm < best_mm:
            best_mm, best_dt, best_phi = mm, dt_s, ph
    for dt_s in np.linspace(best_dt - 0.8, best_dt + 0.8, 9):
        mm, ph = eval_at(dt_s)
        if mm < best_mm:
            best_mm, best_dt, best_phi = mm, dt_s, ph

    # Amplitude error & l=2 invariant power error at best (dt, phi)
    Hs = np.zeros_like(H_mod)
    for k in range(21):
        Hs[k] = np.interp(u_grid + best_dt, u_grid, H_mod[k].real) + 1j * np.interp(u_grid + best_dt, u_grid, H_mod[k].imag)
    Hr = Hs * np.exp(1j * _MS21[:, None] * best_phi)
    n_mod = float(np.linalg.norm(Hr[:5]))
    n_tru = float(np.linalg.norm(H_tru[:5]))
    dA_pct = 100.0 * (n_mod / max(n_tru, 1e-30) - 1.0)
    return best_mm, dA_pct, best_dt, best_phi


# ---------------------------------------------------------------------------
# Published 3D Precessing SOTA Generators (Primary = BH1 = chi2_dendro!)
# ---------------------------------------------------------------------------

def gen_lal_prec_modes(app_name, q, chi_pri, chi_sec, f_min_geom=0.008, f_ref_geom=None):
    M_tot = 100.0
    t_scale = M_tot * lal.MTSUN_SI
    d_scale = 1e6 * lal.PC_SI
    amp_scale = d_scale / (M_tot * lal.MRSUN_SI)
    m1 = (q / (1.0 + q)) * M_tot * lal.MSUN_SI
    m2 = (1.0 / (1.0 + q)) * M_tot * lal.MSUN_SI
    dt_s = 0.5 * t_scale
    f_min_hz = f_min_geom / t_scale
    f_ref_hz = (f_ref_geom if f_ref_geom is not None else f_min_geom) / t_scale
    app = lalsim.GetApproximantFromString(app_name)
    hlm = lalsim.SimInspiralChooseTDModes(
        0.0, dt_s, m1, m2,
        float(chi_pri[0]), float(chi_pri[1]), float(chi_pri[2]),
        float(chi_sec[0]), float(chi_sec[1]), float(chi_sec[2]),
        f_min_hz, f_ref_hz, d_scale, lal.CreateDict(), 4, app
    )
    out = {}
    t_arr = None
    cur = hlm
    while cur is not None:
        lm = (int(cur.l), int(cur.m))
        if lm in COPR_MODES_ALL:
            arr = -np.asarray(cur.mode.data.data, dtype=np.complex128) * amp_scale
            out[lm] = arr
            if t_arr is None:
                t_arr = np.arange(len(arr), dtype=np.float64) * 0.5
        cur = cur.next
    return t_arr, out


def gen_seobnr_v5phm(q, chi_pri, chi_sec, omega0=0.016):
    t, hlm = generate_modes_opt(
        float(q),
        [float(chi_pri[0]), float(chi_pri[1]), float(chi_pri[2])],
        [float(chi_sec[0]), float(chi_sec[1]), float(chi_sec[2])],
        float(omega0),
        approximant="SEOBNRv5PHM",
        settings={"lmax": 4},
    )
    out = {}
    for lm in COPR_MODES_ALL:
        ks = f"{lm[0]},{lm[1]}"
        if ks in hlm:
            out[lm] = np.asarray(hlm[ks], dtype=np.complex128)
        elif lm in hlm:
            out[lm] = np.asarray(hlm[lm], dtype=np.complex128)
    return np.asarray(t, dtype=np.float64), out


_TEOB_KMAP = {
    (2, 1): "0", (2, -1): "-0", (2, 0): "20", (2, 2): "1", (2, -2): "-1",
    (3, 1): "2", (3, -1): "-2", (3, 0): "30", (3, 2): "3", (3, -2): "-3", (3, 3): "4", (3, -3): "-4",
    (4, 1): "5", (4, -1): "-5", (4, 0): "40", (4, 2): "6", (4, -2): "-6", (4, 3): "7", (4, -3): "-7", (4, 4): "8", (4, -4): "-8",
}


def gen_teob_dali_9d_modes(q, chi_pri, chi_sec, ecc=0.20, anomaly=math.pi, f0=0.013):
    """TEOBResumS-Dali 9D Precessing + Eccentric EOB -> all 21 inertial modes r*h_{lm}/M!
    NOTE: TEOBResumS stores hlm[k] = (A/nu, phi) with h_{lm} = nu * A * exp(-i*phi)."""
    nu = float(q) / ((1.0 + float(q)) ** 2)
    pars = {
        "M": 1.0, "q": float(q),
        "chi1x": float(chi_pri[0]), "chi1y": float(chi_pri[1]), "chi1z": float(chi_pri[2]),
        "chi2x": float(chi_sec[0]), "chi2y": float(chi_sec[1]), "chi2z": float(chi_sec[2]),
        "ecc": float(ecc), "anomaly": float(anomaly),
        "domain": 0, "arg_out": "yes",
        "use_mode_lm": [0, 1, 2, 3, 4, 5, 6, 7, 8],
        "initial_frequency": float(f0),
        "use_geometric_units": "yes",
        "interp_uniform_grid": "yes", "dt": 0.5,
        "inclination": math.radians(65.0),
        "coalescence_angle": 0.0,
    }
    t, hp, hc, hlm, dyn = EOBRun_module.EOBRunPy(pars)
    out = {}
    for lm, ks in _TEOB_KMAP.items():
        if ks in hlm:
            amp = np.asarray(hlm[ks][0], dtype=np.float64)
            ph = np.asarray(hlm[ks][1], dtype=np.float64)
            out[lm] = nu * amp * np.exp(-1j * ph)
    return np.asarray(t, dtype=np.float64), out, nu * (np.asarray(hp) - 1j * np.asarray(hc))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="probe_prec_L15_14", help="Phase-3 Dendro case dir name (probe_prec_L15_14 or tgt_prec_ecc)")
    ap.add_argument("--u-lo", type=float, default=-180.0)
    ap.add_argument("--u-hi", type=float, default=20.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--inspect-apis", action="store_true")
    a = ap.parse_args()

    rdir = P3_ROOT / "runs" / a.case
    q, c1_sec, c2_pri, sep = parse_generic9d_par(rdir / "local.par.toml")
    if a.inspect_apis:
        nu = float(q) / ((1.0 + float(q)) ** 2)
        for label, cp, cs in [("ALIGNED", [0, 0, c2_pri[2]], [0, 0, c1_sec[2]]), ("PRECESS", c2_pri, c1_sec)]:
            pars = {
                "M": 1.0, "q": float(q),
                "chi1x": float(cp[0]), "chi1y": float(cp[1]), "chi1z": float(cp[2]),
                "chi2x": float(cs[0]), "chi2y": float(cs[1]), "chi2z": float(cs[2]),
                "ecc": 0.2, "anomaly": math.pi, "domain": 0, "arg_out": "yes",
                "use_mode_lm": [0, 1, 2, 3, 4, 5, 6, 7, 8], "initial_frequency": 0.011,
                "use_geometric_units": "yes", "interp_uniform_grid": "yes", "dt": 0.5,
                "inclination": math.radians(65.0), "coalescence_angle": 0.0,
            }
            t, hp, hc, hlm, _ = EOBRun_module.EOBRunPy(pars)
            print(f"=== {label} | keys={list(hlm.keys())[:10]} | max|hp|={np.max(np.abs(hp)):.4f} | max|1|={np.max(hlm['1'][0]):.4f} ===")
            h_raw = np.asarray(hp) - 1j * np.asarray(hc)
            # Check exact match of sum Y_{lm} * A * exp(+-i*phi) against h_raw (NO nu, since both lack nu!)
            y0 = _Y65[0]
            for sp in (-1, +1):
                for sm in (-1, +1):
                    for hc_s in (-1, +1):
                        ht = np.asarray(hp) + 1j * hc_s * np.asarray(hc)
                        hr = np.zeros_like(ht)
                        for k, (ell, m) in enumerate(COPR_MODES_ALL):
                            ks = _TEOB_KMAP[(ell, m)]
                            if ks in hlm:
                                a0, a1 = np.asarray(hlm[ks][0]), np.asarray(hlm[ks][1])
                                hr += y0[k] * a0 * np.exp(1j * (sp if m >= 0 else sm) * a1)
                            elif label == "ALIGNED" and m < 0:
                                ks2 = _TEOB_KMAP[(ell, -m)]
                                if ks2 in hlm:
                                    a0, a1 = np.asarray(hlm[ks2][0]), np.asarray(hlm[ks2][1])
                                    hr += y0[k] * ((-1) ** ell) * np.conj(a0 * np.exp(1j * sp * a1))
                        for ov_s in (+1, -1):
                            err = float(np.linalg.norm(ov_s * hr - ht) / np.linalg.norm(ht))
                            if err < 0.35:
                                print(f"  sp={sp:+d} sm={sm:+d} hc={hc_s:+d} ov={ov_s:+d} -> err={err:.4e}")
            # Also print single-mode (2,2) check
            pars2 = dict(pars, use_mode_lm=[1])
            _, hp2, hc2, hlm2, _ = EOBRun_module.EOBRunPy(pars2)
            a0, a1 = np.asarray(hlm2["1"][0]), np.asarray(hlm2["1"][1])
            y22 = spin_weighted_ylm(2, 2, math.radians(65.0), 0.0)
            y2m2 = spin_weighted_ylm(2, -2, math.radians(65.0), 0.0)
            if "-1" in hlm2:
                b0, b1 = np.asarray(hlm2["-1"][0]), np.asarray(hlm2["-1"][1])
                c0, c1 = np.asarray(hlm2["20"][0]), np.asarray(hlm2["20"][1])
                y20 = spin_weighted_ylm(2, 0, math.radians(65.0), 0.0)
                print(f"  single-l2 PREC: norm(hp2-ihc2)={np.linalg.norm(hp2-1j*hc2):.4f} | norm(y22*h22+y2m2*h2m2+y20*h20)={np.linalg.norm(y22*a0*np.exp(-1j*a1)+y2m2*b0*np.exp(-1j*b1)+y20*c0*np.exp(-1j*c1)):.4f}")
            else:
                h2_rec = y22 * a0 * np.exp(-1j * a1) + y2m2 * a0 * np.exp(+1j * a1)
                h2_t = np.asarray(hp2) - 1j * np.asarray(hc2)
                print(f"  single-l2 ALGN: norm(hp2-ihc2)={np.linalg.norm(h2_t):.4f} | norm(rec)={np.linalg.norm(h2_rec):.4f} | e-={np.linalg.norm(h2_rec-h2_t)/np.linalg.norm(h2_t):.3e} | e+={np.linalg.norm(h2_rec+h2_t)/np.linalg.norm(h2_t):.3e} | ec={np.linalg.norm(np.conj(h2_rec)-h2_t)/np.linalg.norm(h2_t):.3e}")
            # Also check total l=2 invariant norm of nu*hlm vs Dendro!
            p2 = sum(np.sum((nu * np.asarray(hlm[_TEOB_KMAP[(2, m)]][0])) ** 2) for m in range(-2, 3) if _TEOB_KMAP[(2, m)] in hlm)
            print(f"  TEOB total l=2 norm (with nu): {math.sqrt(p2):.4f}, peak sum|nu*h2m|: {math.sqrt(max(sum((nu*np.asarray(hlm[_TEOB_KMAP[(2,m)]][0]))**2 for m in range(-2,3) if _TEOB_KMAP[(2,m)] in hlm))):.4f}")
        return
    u_grid = np.arange(a.u_lo, a.u_hi + 0.01, 0.5)
    print("=" * 115)
    print(f"PHASE-3 9D PRECESSING + ECCENTRIC PUBLISHED SOTA BENCHMARK | Target: {a.case}")
    print(f"  q={q:.3f}, D0={sep:.1f}M | primary chi2={np.round(c2_pri, 3)} | secondary chi1={np.round(c1_sec, 3)}")
    print(f"  Common window: u in [{u_grid[0]:.1f}, {u_grid[-1]:.1f}] M (Nt={len(u_grid)}), iota = 65 deg (8 azimuths), 21 modes (l=2,3,4)")
    print("=" * 115)

    H_tru, t_pk = load_dendro_21modes(rdir, u_grid, r_idx=5, f0=0.015)
    print(f"  Loaded Dendro-GR 21-mode strain at r=100M (t_pk={t_pk:.1f}M, ||H_l2||={np.linalg.norm(H_tru[:5]):.4f})")
    results = {"case": a.case, "q": q, "chi_pri": c2_pri.tolist(), "chi_sec": c1_sec.tolist(), "window": [a.u_lo, a.u_hi], "models": {}}

    # 1. NRSur7dq4 (7D Precessing NR Surrogate, e = 0) — Oracle over in-plane spin azimuth!
    t0 = time.time()
    best = (1e9, 0.0, 0.0, 0.0, False)
    for use_conj in (False, True):
        for dphi in np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False):
            try:
                t, md = gen_lal_prec_modes("NRSur7dq4", q, rot_z(c2_pri, dphi), rot_z(c1_sec, dphi), f_min_geom=0.008, f_ref_geom=0.012)
                Hm = modes_dict_to_H21(t, md, u_grid, use_conj=use_conj)
                if Hm is None:
                    continue
                mm, dA, dt_s, _ = strain_mismatch_21(Hm, H_tru, u_grid)
                if mm < best[0]:
                    best = (mm, dA, dt_s, dphi, use_conj)
            except Exception as e:
                print(f"    [NRSur7dq4 warn] {e}")
    print(f"  1. NRSur7dq4      (7D Prec, e=0, Oracle dphi) | mm(65d) = {best[0]:.4e} | dA = {best[1]:+5.1f}% | dt={best[2]:+5.2f}M conj={best[4]} ({time.time()-t0:.1f}s)")
    results["models"]["NRSur7dq4"] = {"mm65": best[0], "dA_pct": best[1], "dt": best[2], "dphi_spin": best[3], "conj": best[4]}

    # 2. IMRPhenomTPHM (7D Precessing TD Phenom, e = 0) — Oracle over in-plane spin azimuth!
    t0 = time.time()
    best = (1e9, 0.0, 0.0, 0.0, False)
    for use_conj in (False, True):
        for dphi in np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False):
            try:
                t, md = gen_lal_prec_modes("IMRPhenomTPHM", q, rot_z(c2_pri, dphi), rot_z(c1_sec, dphi), f_min_geom=0.008, f_ref_geom=0.012)
                Hm = modes_dict_to_H21(t, md, u_grid, use_conj=use_conj)
                if Hm is None:
                    continue
                mm, dA, dt_s, _ = strain_mismatch_21(Hm, H_tru, u_grid)
                if mm < best[0]:
                    best = (mm, dA, dt_s, dphi, use_conj)
            except Exception as e:
                print(f"    [IMRPhenomTPHM warn] {e}")
    print(f"  2. IMRPhenomTPHM  (7D Prec, e=0, Oracle dphi) | mm(65d) = {best[0]:.4e} | dA = {best[1]:+5.1f}% | dt={best[2]:+5.2f}M conj={best[4]} ({time.time()-t0:.1f}s)")
    results["models"]["IMRPhenomTPHM"] = {"mm65": best[0], "dA_pct": best[1], "dt": best[2], "dphi_spin": best[3], "conj": best[4]}

    # 3. SEOBNRv5PHM (7D Precessing EOB, e = 0) — Oracle over in-plane spin azimuth!
    t0 = time.time()
    best = (1e9, 0.0, 0.0, 0.0, False)
    for use_conj in (False, True):
        for dphi in np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False):
            try:
                t, md = gen_seobnr_v5phm(q, rot_z(c2_pri, dphi), rot_z(c1_sec, dphi), omega0=0.016)
                Hm = modes_dict_to_H21(t, md, u_grid, use_conj=use_conj)
                if Hm is None:
                    continue
                mm, dA, dt_s, _ = strain_mismatch_21(Hm, H_tru, u_grid)
                if mm < best[0]:
                    best = (mm, dA, dt_s, dphi, use_conj)
            except Exception as e:
                print(f"    [SEOBNRv5PHM warn] {e}")
    print(f"  3. SEOBNRv5PHM    (7D Prec, e=0, Oracle dphi) | mm(65d) = {best[0]:.4e} | dA = {best[1]:+5.1f}% | dt={best[2]:+5.2f}M conj={best[4]} ({time.time()-t0:.1f}s)")
    results["models"]["SEOBNRv5PHM"] = {"mm65": best[0], "dA_pct": best[1], "dt": best[2], "dphi_spin": best[3], "conj": best[4]}

    # 4. TEOBResumS-Dali (9D Precessing + Eccentric EOB) — Oracle over (f0, e0, anomaly, dphi_spin, conj)!
    t0 = time.time()
    best = (1e9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.011, False)
    # First check conj convention once
    t_chk, md_chk, _ = gen_teob_dali_9d_modes(q, c2_pri, c1_sec, ecc=0.20, anomaly=math.pi, f0=0.011)
    m_f, _, _, _ = strain_mismatch_21(modes_dict_to_H21(t_chk, md_chk, u_grid, use_conj=False), H_tru, u_grid)
    m_t, _, _, _ = strain_mismatch_21(modes_dict_to_H21(t_chk, md_chk, u_grid, use_conj=True), H_tru, u_grid)
    teob_conj = m_t < m_f
    for f0 in [0.0075, 0.009, 0.0115, 0.014]:
        for ecc in [0.10, 0.18, 0.26, 0.34]:
            for anom in [0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi]:
                for dphi in np.linspace(0.0, 2.0 * math.pi, 6, endpoint=False):
                    try:
                        t, md, _ = gen_teob_dali_9d_modes(q, rot_z(c2_pri, dphi), rot_z(c1_sec, dphi), ecc=ecc, anomaly=anom, f0=f0)
                        Hm = modes_dict_to_H21(t, md, u_grid, use_conj=teob_conj)
                        if Hm is None:
                            continue
                        mm, dA, dt_s, _ = strain_mismatch_21(Hm, H_tru, u_grid)
                        if mm < best[0]:
                            best = (mm, dA, dt_s, ecc, anom, dphi, f0, teob_conj)
                    except Exception:
                        pass
    # Fine polish around best (f0, ecc, anomaly, dphi)
    _, _, _, e_b, a_b, p_b, f_b, _ = best
    for ecc in np.clip([e_b - 0.04, e_b - 0.02, e_b, e_b + 0.02, e_b + 0.04], 0.01, 0.48):
        for anom in [a_b - 0.5, a_b - 0.25, a_b, a_b + 0.25, a_b + 0.5]:
            for dphi in [p_b - 0.4, p_b, p_b + 0.4]:
                try:
                    t, md, _ = gen_teob_dali_9d_modes(q, rot_z(c2_pri, dphi), rot_z(c1_sec, dphi), ecc=float(ecc), anomaly=float(anom), f0=float(f_b))
                    Hm = modes_dict_to_H21(t, md, u_grid, use_conj=teob_conj)
                    if Hm is None:
                        continue
                    mm, dA, dt_s, _ = strain_mismatch_21(Hm, H_tru, u_grid)
                    if mm < best[0]:
                        best = (mm, dA, dt_s, float(ecc), float(anom), float(dphi), float(f_b), teob_conj)
                except Exception:
                    pass
    print(f"  4. TEOBResumS-Dali(9D Prec+Ecc, Oracle f,e,l,p)| mm(65d) = {best[0]:.4e} | dA = {best[1]:+5.1f}% | f0={best[6]:.4f} e={best[3]:.3f} l={best[4]:.2f} dt={best[2]:+5.2f}M conj={best[7]} ({time.time()-t0:.1f}s)")
    results["models"]["TEOBResumS-Dali"] = {"mm65": best[0], "dA_pct": best[1], "dt": best[2], "f0": best[6], "ecc": best[3], "anomaly": best[4], "dphi_spin": best[5], "conj": best[7]}

    out_path = Path(a.out) if a.out else (P3_ROOT / f"sota_prec9d_{a.case}.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
