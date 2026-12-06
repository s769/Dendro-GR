#!/usr/bin/env python3
"""Out-of-sample check of the clock model: fit tau(u) on psi4_22 only, apply the SAME tau to other modes.
usage: analyze_clock_modes.py COARSE FINE [--deg 3] [--u0 60] [--u1 135] [--modes 4,4 3,2]"""
import argparse, re, numpy as np
import analyze_mismatch as am
ap = argparse.ArgumentParser(); ap.add_argument("coarse"); ap.add_argument("fine"); ap.add_argument("--deg", type=int, default=3)
ap.add_argument("--u0", type=float, default=60.0); ap.add_argument("--u1", type=float, default=135.0); ap.add_argument("--dt", type=float, default=0.25)
ap.add_argument("--modes", nargs="+", default=["4,4", "3,2"]); a = ap.parse_args()
def load(run, l, m, ridx=0):
    t, z = [], []
    for line in open(am.R + run + f"/dat/dgr_GW_l{l}_m{m}.dat").read().splitlines()[1:]:
        q = line.split(); mm = re.findall(r"\(([^,]+),([^)]+)\)", line)
        if len(q) < 3 or len(mm) <= ridx: continue
        t.append(float(q[1])); z.append(complex(float(mm[ridx][0]), float(mm[ridx][1])))
    t = np.array(t); z = np.array(z); t, i = np.unique(t, return_index=True); return t - am.RAD[ridx], z[i]
ug = np.arange(a.u0, a.u1, a.dt); s = (ug - a.u0) / (a.u1 - a.u0)
def prep(run, l, m):
    u, z = load(run, l, m); A = np.abs(z); p = np.unwrap(np.angle(z)); return u, A, p, np.gradient(p, u)
def tau_of(p): return a.u0 + p[0] + (a.u1 - a.u0) * sum(p[j] * s ** j for j in range(1, len(p)))
def warp(c, tau):
    u, A, p, w = c; ww = np.interp(tau, u, w); ph = np.concatenate([[0.0], np.cumsum(0.5 * (ww[1:] + ww[:-1]) * a.dt)]); return np.interp(tau, u, A), ph
c22, f22 = prep(a.coarse, 2, 2), prep(a.fine, 2, 2)
Af, pf = np.interp(ug, f22[0], f22[1]), np.interp(ug, f22[0], f22[2])
def resid(p):
    A, ph = warp(c22, tau_of(p)); d = ph - pf; d -= d.mean(); return np.concatenate([d, 0.3 * (np.log(A) - np.log(Af))])
p = np.zeros(a.deg + 1); p[1] = 1.0; r = resid(p); lam = 1e-3
for _ in range(60):
    J = np.empty((len(r), len(p)))
    for j in range(len(p)):
        q = p.copy(); h = 1e-6 * max(1.0, abs(q[j])); q[j] += h; J[:, j] = (resid(q) - r) / h
    g = J.T @ r; H = J.T @ J; ok = False
    for _ in range(12):
        dp = np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-12), -g); rn = resid(p + dp)
        if rn @ rn < r @ r: p, r, lam, ok = p + dp, rn, lam / 3, True; break
        lam *= 4
    if not ok: break
tau = tau_of(p)
print(f"{a.coarse} -> {a.fine}: tau (degree {a.deg}) fitted on psi4_22 only, window u in [{a.u0:.0f},{a.u1:.0f}], r=50, flat PSD, psi4")
for mode in ["2,2"] + a.modes:
    l, m = [int(x) for x in mode.split(",")]
    c, f = prep(a.coarse, l, m), prep(a.fine, l, m)
    zf = np.interp(ug, f[0], f[1]) * np.exp(1j * np.interp(ug, f[0], f[2]))
    z0 = np.interp(ug, c[0], c[1]) * np.exp(1j * np.interp(ug, c[0], c[2]))
    A, ph = warp(c, tau); zm = A * np.exp(1j * ph)
    print(f"  mode ({l},{m}): raw mismatch {1 - am.match(zf, z0, a.dt):.3e} -> with the 22 clock {1 - am.match(zf, zm, a.dt):.3e}   (|psi4| peak ratio to 22: {np.abs(zf).max() / np.abs(np.interp(ug, f22[0], f22[1])).max():.3f})")
