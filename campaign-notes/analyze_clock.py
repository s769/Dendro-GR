#!/usr/bin/env python3
"""Is an under-resolved run 'the right physics on a wrong clock'?   usage: analyze_clock.py COARSE FINE [--ridx 0] [--u0 60] [--u1 135]
Model: the fine run at retarded time u is in the state the coarse run is in at tau(u):  omega_f(u)=omega_c(tau(u)), A_f(u)=A_c(tau(u)),
phi_f(u)=int omega_c(tau(u)) du, tau a polynomial of degree k (k+1 parameters) FITTED TO THE FINE RUN (in-sample: this measures how
low-dimensional the resolution error is, NOT how predictable it is). Metric: psi4_22 mismatch, flat PSD, maximized over time and phase.
"""
import argparse, numpy as np

class _R: pass
def least_squares(f, p0, iters=60):
    """Levenberg-Marquardt with a forward-difference Jacobian (no scipy on this machine)."""
    p = np.array(p0, float); r = f(p); lam = 1e-3
    for _ in range(iters):
        J = np.empty((len(r), len(p)))
        for j in range(len(p)):
            q = p.copy(); h = 1e-6 * max(1.0, abs(q[j])); q[j] += h; J[:, j] = (f(q) - r) / h
        g = J.T @ r; H = J.T @ J
        for _ in range(12):
            dp = np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-12), -g); rn = f(p + dp)
            if rn @ rn < r @ r: p, r, lam = p + dp, rn, lam / 3; break
            lam *= 4
        else: break
    o = _R(); o.x = p; return o
from analyze_mismatch import load_psi4, match

ap = argparse.ArgumentParser(); ap.add_argument("coarse"); ap.add_argument("fine")
ap.add_argument("--ridx", type=int, default=0); ap.add_argument("--u0", type=float, default=60.0); ap.add_argument("--u1", type=float, default=135.0)
ap.add_argument("--dt", type=float, default=0.25); a = ap.parse_args()
uc, zc = load_psi4(a.coarse, a.ridx); uf, zf = load_psi4(a.fine, a.ridx)
ug = np.arange(a.u0, a.u1, a.dt)
def amp_phase(u, z): return np.abs(z), np.unwrap(np.angle(z))
Ac, pc = amp_phase(uc, zc); Af, pf = amp_phase(uf, zf)
wc = np.gradient(pc, uc)
Afg, pfg = np.interp(ug, uf, Af), np.interp(ug, uf, pf)
zfg = Afg * np.exp(1j * pfg)
s = (ug - a.u0) / (a.u1 - a.u0)
def model(p):
    tau = a.u0 + p[0] + (a.u1 - a.u0) * sum(p[j] * s ** j for j in range(1, len(p)))
    w = np.interp(tau, uc, wc); ph = np.concatenate([[0.0], np.cumsum(0.5 * (w[1:] + w[:-1]) * a.dt)])
    return np.interp(tau, uc, Ac), ph, tau
def resid(p):
    A, ph, _ = model(p); d = ph - pfg; d -= d.mean(); return np.concatenate([d, 0.3 * (np.log(A) - np.log(Afg))])
zc0 = np.interp(ug, uc, Ac) * np.exp(1j * np.interp(ug, uc, pc))
print(f"{a.coarse} -> {a.fine}  r idx {a.ridx}  window u in [{a.u0:.0f},{a.u1:.0f}]  psi4_22, flat PSD, in-sample fit")
print(f"  raw coarse (time+phase shift only, i.e. tau=u+c): mismatch {1 - match(zfg, zc0, a.dt):.3e}")
for k in range(1, 6):
    p0 = np.zeros(k + 1); p0[1] = 1.0
    r = least_squares(resid, p0)
    A, ph, tau = model(r.x); d = ph - pfg; d -= d.mean()
    zm = A * np.exp(1j * ph)
    print(f"  tau polynomial degree {k} ({k + 1} parameters): mismatch {1 - match(zfg, zm, a.dt):.3e}   max|dphi| {np.abs(d).max():.3f} rad   max|dlnA| {np.abs(np.log(A / Afg)).max():.3f}   clock rate dtau/du in [{np.gradient(tau, ug).min():.3f},{np.gradient(tau, ug).max():.3f}]")
