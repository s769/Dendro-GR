#!/usr/bin/env python3
"""Zero-dependency vectorized NumPy decoder for SXS v3.0.0 RPDMB HDF5 waveforms.

Reads `Lev{N}:Strain_N2.h5` directly into:
  - t: retarded time array (float64, shape (N,))
  - log_frame: corotating frame logarithm (float64, shape (N, 3)) -> R(t) = exp(log_frame(t)) in SO(3)
  - q_frame: unit quaternion (w, x, y, z) (float64, shape (N, 4)) of the corotating frame
  - modes_corot: dict[(l, m)] -> complex128 array (N,) in the corotating frame (l = 2..ell_max)
  - modes_inertial_l2: dict[(2, m)] -> complex128 array (N,) rotated to the inertial frame (exact Wigner D^2)
  - omega_orb: instantaneous angular velocity vector (float64, shape (N, 3)) of the corotating frame
"""
import bz2
import numpy as np


def unshuffle_u64(b, shuffle_widths):
    b = np.asarray(b, dtype=np.uint64).ravel()
    n = b.size
    a = np.zeros(n, dtype=np.uint64)
    idx = np.arange(n, dtype=np.uint64)
    rev = list(reversed([int(w) for w in shuffle_widths]))
    b_bit0 = 0
    mask_shift = 0
    for w in rev:
        mask = np.uint64((1 << w) - 1)
        b_bit = np.uint64(b_bit0) + np.uint64(w) * idx
        bi = b_bit >> np.uint64(6)
        bb = b_bit & np.uint64(63)
        masked = (b[bi] >> bb) & mask
        ov = (bb + np.uint64(w)) > np.uint64(64)
        if np.any(ov):
            bi_ov = bi[ov]
            bb_ov = bb[ov]
            masked[ov] |= (b[bi_ov + np.uint64(1)] << (np.uint64(64) - bb_ov)) & mask
        a |= masked << np.uint64(mask_shift)
        b_bit0 += w * n
        mask_shift += w
    return a


def quat_exp_vec(v):
    """Exponential map from pure imaginary quaternion (0, vx, vy, vz) -> unit quaternion (w, x, y, z)."""
    theta = np.linalg.norm(v, axis=-1, keepdims=True)
    w = np.cos(theta)
    sinc = np.where(theta > 1e-8, np.sin(theta) / np.where(theta > 1e-8, theta, 1.0), 1.0 - theta ** 2 / 6.0)
    xyz = v * sinc
    return np.concatenate([w, xyz], axis=-1)


def quat_mul(q1, q2):
    """Hamilton product of unit quaternions (..., 4) in (w, x, y, z) convention."""
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], axis=-1)


def quat_conj(q):
    out = q.copy()
    out[..., 1:] = -out[..., 1:]
    return out


def quat_log_rel(q_ref, q_other):
    """Geodesic rotation vector delta_theta (N, 3) such that q_other = q_ref * exp(delta_theta/2)."""
    dq = quat_mul(quat_conj(q_ref), q_other)
    # Fix sign continuity (q and -q represent same SO(3) rotation)
    sgn = np.where(dq[..., 0:1] < 0.0, -1.0, 1.0)
    dq = dq * sgn
    v = dq[..., 1:]
    vnorm = np.linalg.norm(v, axis=-1, keepdims=True)
    w = np.clip(dq[..., 0:1], -1.0, 1.0)
    ang = 2.0 * np.arctan2(vnorm, w)
    scale = np.where(vnorm > 1e-12, ang / np.where(vnorm > 1e-12, vnorm, 1.0), 2.0)
    return v * scale


def wigner_D_l(q, ell):
    """Exact Wigner D^{(ell)}_{m', m}(q) matrix (N, 2*ell+1, 2*ell+1) for m', m in [-ell..+ell]."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    a = w + 1j * z
    b = y + 1j * x
    ac = np.conj(a)
    bc = np.conj(b)
    n_m = 2 * ell + 1
    ms = list(range(-ell, ell + 1))
    fact = [1.0]
    for k in range(1, 2 * ell + 1):
        fact.append(fact[-1] * k)
    N = len(w)
    D = np.zeros((N, n_m, n_m), dtype=np.complex128)
    for im, m in enumerate(ms):
        for imp, mp in enumerate(ms):
            pref = np.sqrt(fact[ell + mp] * fact[ell - mp] * fact[ell + m] * fact[ell - m])
            val = np.zeros(N, dtype=np.complex128)
            k_min = max(0, m - mp)
            k_max = min(ell - mp, ell + m)
            for k in range(k_min, k_max + 1):
                denom = fact[ell - mp - k] * fact[ell + m - k] * fact[k] * fact[k + mp - m]
                sign = -1.0 if (k % 2 == 1) else 1.0
                val += (sign / denom) * (a ** (ell + m - k)) * (ac ** (ell - mp - k)) * (b ** (k + mp - m)) * (bc ** k)
            D[:, imp, im] = pref * val
    return D


def wigner_D_l2(q):
    return wigner_D_l(q, 2)


def load_sxs_rpdmb(h5_path, ell_keep=(2, 3, 4), to_inertial_l2=True):
    """Decode an SXS v3.0.0 RPDMB .h5 file cleanly in pure NumPy."""
    import h5py
    with h5py.File(h5_path, "r") as f:
        n_times = int(f.attrs["n_times"])
        ell_min = int(f.attrs["ell_min"])
        ell_max = int(f.attrs["ell_max"])
        shuffle_widths = tuple(int(x) for x in f.attrs["shuffle_widths"])
        raw = bz2.decompress(bytes(f["data"][()]))

    n_modes = ell_max * (ell_max + 2) - ell_min ** 2 + 1
    i1 = n_times * 8
    i2 = i1 + n_times * 16 * n_modes
    t_u = unshuffle_u64(np.frombuffer(raw[:i1], dtype=np.uint64), shuffle_widths)
    d_u = unshuffle_u64(np.frombuffer(raw[i1:i2], dtype=np.uint64), shuffle_widths)
    lf_u = unshuffle_u64(np.frombuffer(raw[i2:], dtype=np.uint64), shuffle_widths)

    # Reverse XOR on t
    t_u = np.bitwise_xor.accumulate(t_u)
    t = t_u.view(np.float64).copy()

    # Reverse diff on complex modes: a_out[i] = a_out[i-1] - a_in[i] = 2*a_in[0] - cumsum(a_in)
    d_c = d_u.reshape((-1, n_times)).T.copy().view(np.complex128)
    data = 2.0 * d_c[0:1, :] - np.cumsum(d_c, axis=0)

    # Reverse diff on log_frame (3 real columns)
    lf_f = lf_u.reshape((-1, n_times)).T.copy().view(np.float64)
    log_frame = 2.0 * lf_f[0:1, :] - np.cumsum(lf_f, axis=0)

    # Convert from conjugate-pair format in place
    def mode_idx(l, m):
        return l * l + l + m - ell_min * ell_min

    inv_s2 = 1.0 / np.sqrt(2.0)
    for l in range(ell_min, ell_max + 1):
        for m in range(1, l + 1):
            ip = mode_idx(l, m)
            im = mode_idx(l, -m)
            mp = data[:, ip].copy()
            mm = data[:, im].copy()
            data[:, ip] = (mp + mm) * inv_s2
            data[:, im] = np.conj(mp - mm) * inv_s2

    q_frame = quat_exp_vec(log_frame)
    modes_corot = {}
    for l in ell_keep:
        if ell_min <= l <= ell_max:
            for m in range(-l, l + 1):
                modes_corot[(l, m)] = data[:, mode_idx(l, m)].copy()

    out = {
        "t": t,
        "log_frame": log_frame,
        "q_frame": q_frame,
        "modes_corot": modes_corot,
    }
    if to_inertial_l2:
        q_inv = quat_conj(q_frame)
        modes_inertial = {}
        for l in ell_keep:
            if (l, l) in modes_corot:
                Dl = wigner_D_l(q_inv, l)
                ms = list(range(-l, l + 1))
                h_cor = np.stack([modes_corot[(l, m)] for m in ms], axis=-1)
                h_in = np.einsum("nij,nj->ni", Dl, h_cor)
                for i, m in enumerate(ms):
                    modes_inertial[(l, m)] = h_in[:, i]
        out["modes_inertial"] = modes_inertial
        out["modes_inertial_l2"] = {m: modes_inertial[(2, m)] for m in (-2, -1, 0, 1, 2) if (2, m) in modes_inertial}
    return out


if __name__ == "__main__":
    import sys, time
    p = sys.argv[1]
    t0 = time.time()
    w = load_sxs_rpdmb(p)
    dt = time.time() - t0
    t = w["t"]
    h22_c = w["modes_corot"][(2, 2)]
    h22_i = w["modes_inertial_l2"][2]
    ipk = int(np.argmax(np.abs(h22_i)))
    print(f"Decoded {p} in {dt*1000:.1f} ms: N={len(t)}, t=[{t[0]:.1f}, {t[-1]:.1f}], t_pk={t[ipk]:.1f}, max|h22_corot|={np.max(np.abs(h22_c)):.4f}, max|h22_inert|={np.max(np.abs(h22_i)):.4f}")
    # Verify frame norm conservation: sum_m |h_corot|^2 == sum_m |h_inert|^2
    n_c = sum(np.abs(w["modes_corot"][(2, m)]) ** 2 for m in (-2, -1, 0, 1, 2))
    n_i = sum(np.abs(w["modes_inertial_l2"][m]) ** 2 for m in (-2, -1, 0, 1, 2))
    print(f"  L2 frame unitarity max rel err: {np.max(np.abs(n_c - n_i) / (n_c + 1e-30)):.3e}")
    # Check inertial phase frequency increases smoothly toward merger
    ph_i = np.unwrap(np.angle(h22_i))
    om_i = np.gradient(ph_i, t)
    print(f"  omega_22(t_pk - 500)={np.interp(t[ipk]-500, t, om_i):.4f}, omega_22(t_pk)={om_i[ipk]:.4f}")
