#!/usr/bin/env python3
"""UT Austin OPTIMUS Derivative-Informed NR Surrogate, HMC, & Continuous Gauss-Newton OED Suite!

Implements and ruthlessly benchmarks ALL FOUR derivative-informed ideas without AD through AMR/Krylov:
  1. FREE Self-Extracted NR Eccentric-Anomaly Tangents (Hilbert-Quadrature Physics Identity):
     Tests whether -Im(hilbert(osc)) from ONE single real SXS eccentric NR run matches true
     finite-difference derivatives d(A22, P22)/dl_0 across real equal-(q, e) SXS anomaly pairs!
  2. OPTIMUS Derivative-Informed Active Subspaces (`DIS-MF-GP`) + Exact C^2 Matérn-5/2
     Gradient-Enhanced Multifidelity GP (`GE-MF-GP`) using FREE coarse-NR active-subspace gradients!
     Benchmarked head-to-head on Real SXS 1A (Lev_lo/Lev_hi) & Combined SXS+RIT (N=277),
     plus unified `Fused DIS-GP (+) DI-GW-MF-PFN`!
  3. Hessian-Preconditioned PyTorch Autodiff HMC vs Gradient-Free `emcee` in Continuous 9D GW PE:
     Combines exact analytical derivatives in (M, d_L, iota, phi_c) + DI-GW-MF-PFN autodiff gradients
     in (q, chi_eff, chi_a, ex, ey) -> compares Effective Sample Size per second (ESS/s) & accuracy!
  4. Continuous-Domain Gauss-Newton `AutonomousOED` (ZERO 277-template discrete pool restriction!):
     Uses DI-GW-MF-PFN's exact GPU Jacobian J(theta) -> Gauss-Newton Hessian H = J^T C_n^{-1} J
     + continuous Adam/Schur optimization to propose arbitrary continuous 5D NR coordinates for Frontier!
"""
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import hilbert
import torch

sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/campaign-notes")
sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/oed-surrogate")
import analyze_stage2 as s2
from transformer_gp import MultiModeEccSVDBasis, EnergyWeightedMFGP
from mf_surrogates import matern52
from run_continuous_mcmc_pe import TwoDetectorWhittleLikelihood, run_emcee_continuous_9d
from benchmark_sota_unbiased import MultiChannelFineGP, MultiChannelMFGP, load_all_datasets, gpu_mm_batch_pairwise
from gw_mf_pfn import load_pretrained_pfn, GWMFPFNPredictor
from dino_gw_mf_pfn import DINO_CKPT
from ablation_and_fusion import SoftHet3TierMFGP, FusedGPMFPFN

OED_ROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_eccentric")


# ---------------------------------------------------------------------------
# 1. Experiment 1: FREE Self-Extracted NR Hilbert-Quadrature Anomaly Derivative Audit
# ---------------------------------------------------------------------------

def audit_free_nr_hilbert_tangents(sxs_data):
    """Test the zero-cost Hilbert-quadrature eccentric-anomaly derivative identity:
       d(A_osc, P_osc) / dl_0  approx  -Im(hilbert(A_osc, P_osc))
    directly against REAL SXS eccentric NR pairs sharing identical (q, s1z, s2z, e) and nearby l_0!"""
    print("=" * 116, flush=True)
    print("EXPERIMENT 1: FREE SELF-EXTRACTED NR HILBERT-QUADRATURE ECCENTRIC-ANOMALY DERIVATIVE AUDIT (REAL SXS!)", flush=True)
    print("=" * 116, flush=True)
    th5 = sxs_data["theta5"]  # [q, s1z, s2z, ex, ey]
    H_hi = sxs_data["H_hi"]
    u = np.arange(-1200.0, 60.0, 2.0, dtype=np.float64)
    ipk = int(np.argmin(np.abs(u)))
    # Inspiral window where eccentric oscillations live cleanly: u in [-1050, -80] M
    m_insp = (u >= -1050.0) & (u <= -80.0)

    qs = th5[:, 0]; s1 = th5[:, 1]; s2z = th5[:, 2]
    es = np.hypot(th5[:, 3], th5[:, 4])
    ls = np.arctan2(th5[:, 4], th5[:, 3])

    def extract_ap(h22):
        A = np.abs(h22)
        P = np.unwrap(np.angle(h22)); P -= P[ipk]
        return A, P

    def hilbert_dl_tangent(A, P):
        # Smooth secular trend via wide Gaussian filter (sigma = 55 samples = 110 M)
        A_sec = gaussian_filter1d(A, sigma=45.0, mode="nearest")
        P_sec = gaussian_filter1d(P, sigma=45.0, mode="nearest")
        A_osc = (A - A_sec) * (u < -40.0)
        P_osc = (P - P_sec) * (u < -40.0)
        # Positive-frequency eccentric oscillation: d/dl_0 f(l(u)) = -Im(hilbert(f))
        dA_dl = -np.imag(hilbert(A_osc))
        dP_dl = -np.imag(hilbert(P_osc))
        return dA_dl, dP_dl

    # Find real SXS pairs with nearly identical (q, s1, s2, e >= 0.05) and small anomaly separation 0.15 < |dl| < 0.75 rad!
    cos_A, cos_P, rel_A, rel_P = [], [], [], []
    N = len(th5)
    for i in range(N):
        if es[i] < 0.05:
            continue
        for j in range(i + 1, N):
            if abs(qs[i] - qs[j]) > 0.05 or abs(s1[i] - s1[j]) > 0.03 or abs(s2z[i] - s2z[j]) > 0.03:
                continue
            if abs(es[i] - es[j]) / max(es[i], 1e-6) > 0.06:
                continue
            dl = ((ls[j] - ls[i] + math.pi) % (2.0 * math.pi)) - math.pi
            if not (0.12 < abs(dl) < 0.75):
                continue
            Ai, Pi = extract_ap(H_hi[i, 0])
            Aj, Pj = extract_ap(H_hi[j, 0])
            # True finite-difference derivative across real SXS NR pair (high-pass secular diff removed!)
            dA_true = (Aj - Ai) / dl
            dP_true = (Pj - Pi) / dl
            dA_true -= gaussian_filter1d(dA_true, sigma=45.0, mode="nearest")
            dP_true -= gaussian_filter1d(dP_true, sigma=45.0, mode="nearest")
            # Average Hilbert tangent at midpoint (0 extra simulations!)
            hAi, hPi = hilbert_dl_tangent(Ai, Pi)
            hAj, hPj = hilbert_dl_tangent(Aj, Pj)
            hA = 0.5 * (hAi + hAj); hP = 0.5 * (hPi + hPj)

            va, ta = hA[m_insp], dA_true[m_insp]
            vp, tp = hP[m_insp], dP_true[m_insp]
            na, nta = np.linalg.norm(va), np.linalg.norm(ta)
            np_, ntp = np.linalg.norm(vp), np.linalg.norm(tp)
            if na > 1e-8 and nta > 1e-8 and np_ > 1e-8 and ntp > 1e-8:
                cos_A.append(float(np.dot(va, ta) / (na * nta)))
                cos_P.append(float(np.dot(vp, tp) / (np_ * ntp)))
                rel_A.append(float(np.linalg.norm(va - ta) / nta))
                rel_P.append(float(np.linalg.norm(vp - tp) / ntp))

    res = {
        "n_pairs": len(cos_A),
        "med_cos_A": float(np.median(cos_A)) if cos_A else 0.0,
        "med_cos_P": float(np.median(cos_P)) if cos_P else 0.0,
        "med_abs_cos_A": float(np.median(np.abs(cos_A))) if cos_A else 0.0,
        "med_abs_cos_P": float(np.median(np.abs(cos_P))) if cos_P else 0.0,
        "med_rel_err_A": float(np.median(rel_A)) if rel_A else 1.0,
        "med_rel_err_P": float(np.median(rel_P)) if rel_P else 1.0,
    }
    print(f"  Matched real equal-(q, spin, e) SXS anomaly pairs: N = {res['n_pairs']}", flush=True)
    print(f"  Zero-cost Hilbert dA22/dl_0 vs true SXS FD: med cos = {res['med_cos_A']:+.3f} (|cos|={res['med_abs_cos_A']:.3f}, rel_err={res['med_rel_err_A']:.3f})", flush=True)
    print(f"  Zero-cost Hilbert dP22/dl_0 vs true SXS FD: med cos = {res['med_cos_P']:+.3f} (|cos|={res['med_abs_cos_P']:.3f}, rel_err={res['med_rel_err_P']:.3f})", flush=True)
    return res


# ---------------------------------------------------------------------------
# 2. Experiment 2: OPTIMUS Active Subspaces (DIS-MF-GP) & Exact C^2 Matérn-5/2
#    Gradient-Enhanced Multifidelity GP (GE-MF-GP) Using Coarse-NR Gradients!
# ---------------------------------------------------------------------------

def matern52_grad_blocks(X1, X2, ls, dirs):
    """Exact analytical C^2 Matérn-5/2 kernel blocks for values & directional derivatives!
      X1: (N1, d), X2: (N2, d), dirs: (r, d) unit active-subspace directions!
    Returns:
      K_vv: (N1, N2)              Cov(f(x1), f(x2))
      K_vg: (N1, N2 * r)          Cov(f(x1), d_{u_m} f(x2))
      K_gg: (N1 * r, N2 * r)      Cov(d_{u_l} f(x1), d_{u_m} f(x2))
    Exact C^2 formulas (smooth at r=0, ZERO division by 0!):
      k(x, y) = (1 + s + s^2/3) exp(-s),   s = sqrt(5) ||x - y|| / ls
      dk/dy_a = (5 / (3 ls^2)) * (x_a - y_a) * (1 + s) * exp(-s)
      d2k/(dx_a dy_b) = (5 / (3 ls^2)) * exp(-s) * [(1 + s) delta_ab - (5 / ls^2) (x_a - y_a)(x_b - y_b)]
    """
    N1, d = X1.shape; N2 = X2.shape[0]; r_dir = len(dirs)
    diff = X1[:, None, :] - X2[None, :, :]          # (N1, N2, d)
    dist2 = np.sum(diff * diff, axis=-1)            # (N1, N2)
    s = math.sqrt(5.0) * np.sqrt(np.maximum(dist2, 0.0)) / ls
    es = np.exp(-s)
    c = 5.0 / (3.0 * ls * ls)

    K_vv = (1.0 + s + (s * s) / 3.0) * es           # (N1, N2)
    # Directional projections: p_m = (x1 - x2) . u_m -> (N1, N2, r)
    proj = np.einsum("ijd,md->ijm", diff, dirs)     # (N1, N2, r)
    K_vg_3 = (c * (1.0 + s) * es)[:, :, None] * proj
    K_vg = K_vg_3.reshape(N1, N2 * r_dir)

    # Second directional derivative: u_l^T H u_m = c * exp(-s) * [(1+s) (u_l . u_m) - (5/ls^2) p_l p_m]
    uu = dirs @ dirs.T                              # (r, r)
    term1 = (c * (1.0 + s) * es)[:, :, None, None] * uu[None, None, :, :]
    term2 = (c * (5.0 / (ls * ls)) * es)[:, :, None, None] * (proj[:, :, :, None] * proj[:, :, None, :])
    K_gg_4 = term1 - term2                          # (N1, N2, r, r)
    K_gg = K_gg_4.transpose(0, 2, 1, 3).reshape(N1 * r_dir, N2 * r_dir)
    return K_vv, K_vg, K_gg


def compute_optimus_dis(X_c, Y_c, mode_energy):
    """Compute OPTIMUS Derivative-Informed Input Subspace (DIS) C_DIS = E[J_c^T W J_c]
    STRICTLY from abundant coarse-NR runs (0 extra fine NR runs!) via exact Matérn-5/2 GP gradients!"""
    mu_x = X_c.mean(0, keepdims=True)
    sd_x = np.maximum(X_c.std(0, keepdims=True), 0.15)
    Xn = (X_c - mu_x) / sd_x
    nc, d = Xn.shape
    # Fit quick coarse GP (same LOO-CV grid as MFCoKrigingGP)
    best_sc, best_p = 1e30, (2.5, 1e-3)
    for ls in (1.0, 2.0, 3.5, 6.0):
        Kc = matern52(Xn, Xn, ls)
        for nv in (1e-4, 3e-3, 3e-2):
            try:
                L = np.linalg.cholesky(Kc + nv * np.eye(nc))
                Ki = np.linalg.solve(L.T, np.linalg.solve(L, np.eye(nc)))
                a = Ki @ Y_c
                sc = float(np.mean((a / np.maximum(np.diag(Ki)[:, None], 1e-12)) ** 2))
                if sc < best_sc:
                    best_sc, best_p = sc, (ls, nv)
            except np.linalg.LinAlgError:
                continue
    ls_c, nv_c = best_p
    Lc = np.linalg.cholesky(matern52(Xn, Xn, ls_c) + nv_c * np.eye(nc))
    alpha_c = np.linalg.solve(Lc.T, np.linalg.solve(Lc, Y_c))  # (nc, D)

    # Exact analytical coarse GP gradient at every coarse point: J_c[i] = d(y_c)/d(x_n) in R^{D x d}
    diff = Xn[:, None, :] - Xn[None, :, :]  # (nc, nc, d)
    s = math.sqrt(5.0) * np.sqrt(np.maximum(np.sum(diff * diff, axis=-1), 0.0)) / ls_c
    # dk(x_i, x_j)/d(x_i) = -(5 / (3 ls^2)) * (x_i - x_j) * (1 + s) * exp(-s)
    w_grad = -(5.0 / (3.0 * ls_c * ls_c)) * (1.0 + s) * np.exp(-s)  # (nc, nc)
    # J_c: (nc, d, D)
    J_c = np.einsum("ij,ija,jm->iam", w_grad, diff, alpha_c)
    me_w = mode_energy / (np.sum(mode_energy) + 1e-30)
    # OPTIMUS C_DIS = (1/nc) sum_i J_c[i] diag(me_w) J_c[i]^T in R^{d x d}
    C_dis = np.einsum("iam,m,ibm->ab", J_c, me_w, J_c) / max(nc, 1)
    C_dis = 0.5 * (C_dis + C_dis.T)
    evals, evecs = np.linalg.eigh(C_dis)
    idx = np.argsort(evals)[::-1]
    evals = np.maximum(evals[idx], 0.0)
    evecs = evecs[:, idx]
    return evals, evecs, (mu_x, sd_x, Xn, ls_c, alpha_c)


def eval_coarse_gp_grad(coarse_state, X_q):
    """Evaluate exact analytical coarse GP gradient d(y_c)/d(x_n) at arbitrary query points X_q -> (Nq, d, D)."""
    mu_x, sd_x, Xn, ls_c, alpha_c = coarse_state
    Xqn = (X_q - mu_x) / sd_x
    diff = Xqn[:, None, :] - Xn[None, :, :]
    s = math.sqrt(5.0) * np.sqrt(np.maximum(np.sum(diff * diff, axis=-1), 0.0)) / ls_c
    w_grad = -(5.0 / (3.0 * ls_c * ls_c)) * (1.0 + s) * np.exp(-s)
    return np.einsum("ij,ija,jm->iam", w_grad, diff, alpha_c)


class DISMultiChannelMFGP:
    """OPTIMUS Derivative-Informed Input Subspace (DIS) Warped 3-Block MF-GP!
    Automatically scales the input metric along C_DIS^{1/2} (selected via exact analytic LOO-CV!)
    so kernel distances match true physical waveform sensitivity instead of isotropic Euclidean coords!"""
    def __init__(self, slices, mode_energy):
        self.slices = slices
        self.mode_energy = np.asarray(mode_energy, dtype=np.float64)

    def _warp(self, X):
        Xn = (X - self.mu_x) / self.sd_x
        return Xn @ self.M_dis

    def fit(self, X_c, Y_c, X_f, Y_f):
        evals, evecs, _ = compute_optimus_dis(X_c, Y_c, self.mode_energy)
        self.evals, self.evecs = evals, evecs
        self.mu_x = X_c.mean(0, keepdims=True)
        self.sd_x = np.maximum(X_c.std(0, keepdims=True), 0.15)
        e_norm = evals / (np.mean(evals) + 1e-12)
        # LOO-CV over metric anisotropy regularization alpha (alpha=1e4 recovers pure Euclidean GP!)
        best_sc, best_M = 1e30, np.eye(X_c.shape[1])
        Xc_n = (X_c - self.mu_x) / self.sd_x
        nc = len(X_c)
        for alpha in (0.05, 0.25, 1.0, 4.0, 1e4):
            sc_vec = np.sqrt((e_norm + alpha) / (1.0 + alpha))
            M = evecs @ np.diag(sc_vec) @ evecs.T
            Xw = Xc_n @ M
            for ls in (1.2, 2.5, 4.5):
                K = matern52(Xw, Xw, ls) + 3e-3 * np.eye(nc)
                try:
                    L = np.linalg.cholesky(K)
                    Ki = np.linalg.solve(L.T, np.linalg.solve(L, np.eye(nc)))
                    a = Ki @ Y_c
                    loo = a / np.maximum(np.diag(Ki)[:, None], 1e-12)
                    sc = float(np.sum((self.mode_energy / np.sum(self.mode_energy))[None, :] * (loo ** 2)))
                    if sc < best_sc:
                        best_sc, best_M = sc, M
                except np.linalg.LinAlgError:
                    continue
        self.M_dis = best_M
        self.mfgp = MultiChannelMFGP(self.slices, self.mode_energy).fit(self._warp(X_c), Y_c, self._warp(X_f), Y_f)
        return self

    def predict_fine(self, X_te):
        return self.mfgp.predict_fine(self._warp(X_te))


class GradientEnhancedMFGP:
    """Exact C^2 Matérn-5/2 Gradient-Enhanced Multifidelity GP (`GE-MF-GP`)!
    Conditions a fine-NR GP directly on:
      (a) Nf exact fine NR values y_f(X_f), PLUS
      (b) FREE coarse-NR directional derivatives d_{v_m} y_c(X_f) along the top r=3 OPTIMUS
          active-subspace directions v_1..v_r (with LOO-tuned discrepancy-gradient noise nv_g)!
    Zero extra fine NR simulations!"""
    def __init__(self, slices, mode_energy, n_dirs=3):
        self.slices = slices
        self.mode_energy = np.asarray(mode_energy, dtype=np.float64)
        self.n_dirs = n_dirs

    def fit(self, X_c, Y_c, X_f, Y_f):
        evals, evecs, c_st = compute_optimus_dis(X_c, Y_c, self.mode_energy)
        self.mu_x, self.sd_x = c_st[0], c_st[1]
        self.dirs = evecs[:, : self.n_dirs].T.copy()  # (r, 7) unit orthonormal active-subspace dirs!
        Xf_n = (X_f - self.mu_x) / self.sd_x
        self.Xf_n = Xf_n
        nf, D = Y_f.shape
        r = self.n_dirs

        # Coarse-NR directional derivatives at fine points along top r active directions!
        Jc_f = eval_coarse_gp_grad(c_st, X_f)  # (nf, 7, D)
        G_obs = np.einsum("rd,ndm->nrm", self.dirs, Jc_f).reshape(nf * r, D)

        # Tune (ls, nv_v, nv_g) per channel block via exact analytic LOO-CV on the fine VALUE rows!
        self.blocks = []
        for a, b in self.slices:
            Yv = Y_f[:, a:b]; Yg = G_obs[:, a:b]
            Y_aug = np.vstack([Yv, Yg])
            me_b = self.mode_energy[a:b]; me_b = me_b / (np.sum(me_b) + 1e-30)
            best_sc, best_p = 1e30, (2.5, 1e-3, 1.0)
            for ls in (1.2, 2.2, 4.0, 7.0):
                Kvv, Kvg, Kgg = matern52_grad_blocks(Xf_n, Xf_n, ls, self.dirs)
                for nv_v in (1e-4, 3e-3, 3e-2):
                    for nv_g in (0.02, 0.15, 1.0, 10.0, 1e5):  # 1e5 = pure value-only GP fallback!
                        K = np.block([
                            [Kvv + nv_v * np.eye(nf), Kvg],
                            [Kvg.T, Kgg + nv_g * np.eye(nf * r)],
                        ])
                        try:
                            L = np.linalg.cholesky(K)
                            Ki = np.linalg.solve(L.T, np.linalg.solve(L, np.eye(len(K))))
                            al = Ki @ Y_aug
                            # LOO error STRICTLY on the fine value rows (0..nf-1)!
                            loo = al[:nf] / np.maximum(np.diag(Ki)[:nf, None], 1e-12)
                            sc = float(np.sum(me_b[None, :] * (loo ** 2)))
                            if sc < best_sc:
                                best_sc, best_p = sc, (ls, nv_v, nv_g)
                        except np.linalg.LinAlgError:
                            continue
            ls, nv_v, nv_g = best_p
            Kvv, Kvg, Kgg = matern52_grad_blocks(Xf_n, Xf_n, ls, self.dirs)
            K = np.block([[Kvv + nv_v * np.eye(nf), Kvg], [Kvg.T, Kgg + nv_g * np.eye(nf * r)]])
            L = np.linalg.cholesky(K)
            al = np.linalg.solve(L.T, np.linalg.solve(L, Y_aug))
            self.blocks.append((ls, al, nv_g))
        return self

    def predict_fine(self, X_te):
        Xte_n = (X_te - self.mu_x) / self.sd_x
        preds = []
        for ls, al, _ in self.blocks:
            Kvv, Kvg, _ = matern52_grad_blocks(Xte_n, self.Xf_n, ls, self.dirs)
            preds.append(np.hstack([Kvv, Kvg]) @ al)
        return np.hstack(preds)


def run_experiment2_dis_and_ge(sxs, comb, m_dino, device="cuda"):
    print("\n" + "=" * 116, flush=True)
    print("EXPERIMENT 2: OPTIMUS ACTIVE SUBSPACES (DIS-MF-GP) & EXACT C^2 GRADIENT-ENHANCED MF-GP (GE-MF-GP)", flush=True)
    print("=" * 116, flush=True)
    out = {}
    for dname, data, ckey in [("SXS_1A_RealLev", sxs, "H_lo"), ("Combined_SXS_RIT", comb, "H_amr")]:
        X, th5, H_hi, H_c, H_eob = data["feat7"], data["theta5"], data["H_hi"], data[ckey], data["H_eob"]
        qs, es = th5[:, 0], np.hypot(th5[:, 3], th5[:, 4])
        N = len(X)
        # Print OPTIMUS Active-Subspace Eigenvalue Spectrum on full coarse catalog
        b_all = MultiModeEccSVDBasis(16, 16, 18).fit(H_c)
        ev_dis, evec_dis, _ = compute_optimus_dis(X, b_all.encode(H_c), b_all.mode_energy)
        frac = ev_dis / (np.sum(ev_dis) + 1e-30)
        fnames = ["log_q", "eta", "chi_e", "chi_a", "ex", "ey", "e"]
        top1 = ", ".join(f"{fnames[k]}:{evec_dis[k,0]:+.2f}" for k in range(7))
        top2 = ", ".join(f"{fnames[k]}:{evec_dis[k,1]:+.2f}" for k in range(7))
        print(f"\n  [{dname}] OPTIMUS DIS Active-Subspace Energy Spectrum (top 3 capture {100*np.sum(frac[:3]):.1f}%!):", flush=True)
        print(f"    Eigenvalues %: {[round(100*v, 1) for v in frac]}", flush=True)
        print(f"    v1 ({100*frac[0]:.1f}%): [{top1}]", flush=True)
        print(f"    v2 ({100*frac[1]:.1f}%): [{top2}]", flush=True)

        order = np.argsort(10.0 * (qs >= 5.5) + es + 0.05 * qs)
        folds = [order[k::5] for k in range(5)]
        out[dname] = {"dis_spectrum_pct": [float(100 * v) for v in frac]}

        for b_lbl, Nc, Nf in [("Scarce(60c+10f)", 60, 10), ("Mod(120c+20f)", 120, 20)]:
            rng = np.random.default_rng(2026 + Nc)
            names = [
                f"FineOnlyGP (Nf={Nf}, no coarse)",
                f"GE-MF-GP (Nf={Nf} + Coarse DIS Grads!)",
                f"2T Nested MF-GP ({Nc}c+{Nf}f)",
                f"2T DIS-MF-GP (Active-Subspace Metric!)",
                f"3T Soft-Het Pure GP",
                f"3T Fused GP (+) DI-GW-MF-PFN",
            ]
            mm = {k: np.zeros(N) for k in names}
            for fk in range(5):
                te = folds[fk]; tr = np.setdiff1d(np.arange(N), te)
                basis = MultiModeEccSVDBasis(16, 16, 18).fit(np.vstack([H_c[tr], H_hi[tr]]))
                slices = [(0, basis.ka), (basis.ka, basis.ka + basis.kp), (basis.ka + basis.kp, basis.ka + basis.kp + basis.kh)]
                Yc, Yf, Ze = basis.encode(H_c), basis.encode(H_hi), basis.encode(H_eob)
                perm = rng.permutation(tr); ic, ifi = perm[:Nc], perm[:Nf]

                m_fo = MultiChannelFineGP(slices, basis.mode_energy).fit(X[ifi], Yf[ifi])
                m_ge = GradientEnhancedMFGP(slices, basis.mode_energy, n_dirs=3).fit(X[ic], Yc[ic], X[ifi], Yf[ifi])
                m_2t = MultiChannelMFGP(slices, basis.mode_energy).fit(X[ic], Yc[ic], X[ifi], Yf[ifi])
                m_dis = DISMultiChannelMFGP(slices, basis.mode_energy).fit(X[ic], Yc[ic], X[ifi], Yf[ifi])
                m_sh = SoftHet3TierMFGP(slices, basis.mode_energy).fit(X[ic], Yc[ic], X[ifi], Yf[ifi], Ze[ic], Ze[ifi])
                m_fd = FusedGPMFPFN(m_dino, slices, basis.mode_energy, device=device).fit(X[ic], Yc[ic], X[ifi], Yf[ifi], Ye_c=Ze[ic], Ye_f=Ze[ifi])

                mm[names[0]][te] = gpu_mm_batch_pairwise(basis.decode(m_fo.predict(X[te])[0]), H_hi[te], device)
                mm[names[1]][te] = gpu_mm_batch_pairwise(basis.decode(m_ge.predict_fine(X[te])), H_hi[te], device)
                mm[names[2]][te] = gpu_mm_batch_pairwise(basis.decode(m_2t.predict_fine(X[te])[0]), H_hi[te], device)
                mm[names[3]][te] = gpu_mm_batch_pairwise(basis.decode(m_dis.predict_fine(X[te])[0]), H_hi[te], device)
                mm[names[4]][te] = gpu_mm_batch_pairwise(basis.decode(m_sh.predict_fine(X[te], Ze[te])[0]), H_hi[te], device)
                mm[names[5]][te] = gpu_mm_batch_pairwise(basis.decode(m_fd.predict_fine(X[te], Ye_te=Ze[te])[0]), H_hi[te], device)

            print(f"\n  --- {dname} | {b_lbl} ---", flush=True)
            out[dname][b_lbl] = {}
            for k in names:
                a = mm[k]
                r = {"all": float(np.median(a)), "pass": float(100.0 * np.mean(a < 5.6e-4)), "hie": float(np.median(a[es >= 0.25])), "hiq": float(np.median(a[qs >= 5.5]))}
                out[dname][b_lbl][k] = r
                print(f"    {k:40s} | ALL={r['all']:.2e} ({r['pass']:5.1f}%) | Hi-e={r['hie']:.2e} | Hi-q={r['hiq']:.2e}", flush=True)
    return out


# ---------------------------------------------------------------------------
# 3. Experiment 3: Differentiable GPU Autodiff HMC (Hessian-Preconditioned) vs emcee
#    + Continuous-Domain Gauss-Newton AutonomousOED (ZERO Discrete Pool!)
# ---------------------------------------------------------------------------

class DifferentiableTorchGWModel:
    """100% Differentiable PyTorch GPU forward map:
       theta_9 = [M, q, chi_eff, chi_a, ex, ey, cos_iota, log_dL, phi_c]
       -> exact DI-GW-MF-PFN prediction -> exact SVD decode -> exact 8-mode 2-detector Whittle log_prob!
    Exact autograd gives BOTH exact analytical mass/extrinsic gradients AND DI-GW-MF-PFN intrinsic gradients!"""
    def __init__(self, pfn_pred, m_eob_cont, basis, like2d, device="cuda"):
        self.pfn = pfn_pred
        self.device = device
        # Move basis decode matrices & Tier-0 smooth EOB GP onto GPU as exact PyTorch tensors!
        self.ka, self.kp, self.kh = basis.ka, basis.kp, basis.kh
        self.Nt = basis.Nt
        self.sd_A = torch.tensor(basis.sd_A, dtype=torch.float64, device=device)
        self.sd_P = torch.tensor(basis.sd_P, dtype=torch.float64, device=device)
        self.sd_H = torch.tensor(basis.sd_H, dtype=torch.float64, device=device)
        self.mu_A = torch.tensor(basis.mu_A, dtype=torch.float64, device=device)
        self.mu_P = torch.tensor(basis.mu_P, dtype=torch.float64, device=device)
        self.mu_H = torch.tensor(basis.mu_H, dtype=torch.float64, device=device)
        self.VA = torch.tensor(basis.VA, dtype=torch.float64, device=device)
        self.VP = torch.tensor(basis.VP, dtype=torch.float64, device=device)
        self.VH = torch.tensor(basis.VH, dtype=torch.float64, device=device)

        # Tier-0 EOB continuous GP parameters on GPU (differentiable!)
        self.eob_blocks = []
        for g in m_eob_cont.blocks:
            self.eob_blocks.append((
                torch.tensor(g.mu_x, dtype=torch.float64, device=device),
                torch.tensor(g.sd_x, dtype=torch.float64, device=device),
                torch.tensor(g.Xf_n, dtype=torch.float64, device=device),
                float(g.ls),
                torch.tensor(g.alpha, dtype=torch.float64, device=device),
            ))
        self.mu_x_pfn = torch.tensor(pfn_pred.mu_x, dtype=torch.float32, device=device)
        self.sd_x_pfn = torch.tensor(pfn_pred.sd_x, dtype=torch.float32, device=device)
        self.mu_y_pfn = torch.tensor(pfn_pred.mu_y, dtype=torch.float32, device=device)
        self.sd_y_pfn = torch.tensor(pfn_pred.sd_y, dtype=torch.float32, device=device)

        # Differentiable 2-detector Whittle likelihood buffers from like2d!
        self.like = like2d
        self.u_rel = torch.tensor(np.arange(-1200.0, 60.0, 2.0), dtype=torch.float64, device=device)

    def _eob_pred_torch(self, Xq):
        outs = []
        for mu_x, sd_x, Xn, ls, al in self.eob_blocks:
            Xqn = (Xq - mu_x) / sd_x
            diff = Xqn.unsqueeze(1) - Xn.unsqueeze(0)
            r = torch.sqrt(torch.sum(diff * diff, dim=-1) + 1e-12) / ls
            s = math.sqrt(5.0) * r
            K = (1.0 + s + (s * s) / 3.0) * torch.exp(-s)
            outs.append(K @ al)
        return torch.cat(outs, dim=-1)

    def predict_Z_torch(self, Xq_f64):
        """Differentiable forward pass through DI-GW-MF-PFN + smooth Tier-0 EOB: Xq (W, 7) -> Z (W, D)."""
        W = Xq_f64.shape[0]
        D = self.pfn.D
        Ye_q = self._eob_pred_torch(Xq_f64).float()
        Xq_n = (Xq_f64.float() - self.mu_x_pfn) / self.sd_x_pfn
        Yeq_n = (Ye_q - self.mu_y_pfn) / self.sd_y_pfn
        Xq_t = Xq_n.unsqueeze(0).expand(D, W, 7)
        Yeq_t = Yeq_n.T.unsqueeze(-1)
        Heq_t = torch.ones((D, W, 1), dtype=torch.float32, device=self.device)
        Fq_t = torch.ones((D, W, 1), dtype=torch.float32, device=self.device)
        mu_n, sig_n, _, _ = self.pfn.model(
            self.pfn.Xc_t, self.pfn.Yc_t, self.pfn.Ye_c_t, self.pfn.Fc_t, self.pfn.He_c_t,
            Xq_t, Yeq_t, Fq_t, Heq_t
        )
        Z_mu = (mu_n.T * self.sd_y_pfn + self.mu_y_pfn).double()
        Z_sd = (sig_n.T * self.sd_y_pfn).double()
        return Z_mu, Z_sd

    def decode_to_strain_torch(self, Z, M_w, dL_w, ci_w, phi_w):
        """Exact differentiable 8-mode SVD decode + mass-time rescaling on GPU!"""
        W = Z.shape[0]; Nt = self.Nt
        A22 = torch.clamp((Z[:, : self.ka] * self.sd_A) @ self.VA + self.mu_A, min=0.0)
        P22 = (Z[:, self.ka : self.ka + self.kp] * self.sd_P) @ self.VP + self.mu_P
        HM = (Z[:, self.ka + self.kp :] * self.sd_H) @ self.VH + self.mu_H
        po = 0.5 * P22
        h22 = A22 * torch.exp(1j * P22)
        h21 = torch.complex(HM[:, 0*Nt:1*Nt], HM[:, 1*Nt:2*Nt]) * torch.exp(1j * po)
        h33 = torch.complex(HM[:, 2*Nt:3*Nt], HM[:, 3*Nt:4*Nt]) * torch.exp(3j * po)
        h44 = torch.complex(HM[:, 4*Nt:5*Nt], HM[:, 5*Nt:6*Nt]) * torch.exp(4j * po)

        # Differentiable linear time-dilation u_query = u_rel * (M_ref / M_w)!
        u_q = self.u_rel[None, :] * (self.like.M_ref / M_w[:, None])
        idx_f = torch.clamp((u_q - self.u_rel[0]) / 2.0, 0.0, Nt - 1.0001)
        i0 = idx_f.long(); w1 = (idx_f - i0.double())
        def interp_c(arr):
            g0 = torch.gather(arr, 1, i0); g1 = torch.gather(arr, 1, i0 + 1)
            return g0 * (1.0 - w1) + g1 * w1
        h22, h21, h33, h44 = interp_c(h22), interp_c(h21), interp_c(h33), interp_c(h44)

        iota = torch.arccos(torch.clamp(ci_w, -0.9999, 0.9999))
        c2 = torch.cos(0.5 * iota); s2 = torch.sin(0.5 * iota)
        y22 = math.sqrt(5.0 / (4.0 * math.pi)) * (c2 ** 4) * torch.exp(2j * phi_w)
        y2m2 = math.sqrt(5.0 / (4.0 * math.pi)) * (s2 ** 4) * torch.exp(-2j * phi_w)
        y21 = math.sqrt(5.0 / math.pi) * (c2 ** 3) * s2 * torch.exp(1j * phi_w)
        y2m1 = -math.sqrt(5.0 / math.pi) * (s2 ** 3) * c2 * torch.exp(-1j * phi_w)
        y33 = -math.sqrt(21.0 / (2.0 * math.pi)) * (c2 ** 5) * s2 * torch.exp(3j * phi_w)
        y3m3 = math.sqrt(21.0 / (2.0 * math.pi)) * (s2 ** 5) * c2 * torch.exp(-3j * phi_w)
        y44 = 3.0 * math.sqrt(7.0 / math.pi) * (c2 ** 6) * (s2 ** 2) * torch.exp(4j * phi_w)
        y4m4 = 3.0 * math.sqrt(7.0 / math.pi) * (s2 ** 6) * (c2 ** 2) * torch.exp(-4j * phi_w)

        hc = (
            y22[:, None] * h22 + y2m2[:, None] * torch.conj(h22)
            + y21[:, None] * h21 + y2m1[:, None] * torch.conj(h21)
            + y33[:, None] * h33 - y3m3[:, None] * torch.conj(h33)
            + y44[:, None] * h44 + y4m4[:, None] * torch.conj(h44)
        )
        amp_sc = (M_w / self.like.M_ref) * (self.like.d_ref / dL_w)
        return hc * amp_sc[:, None]

    def log_prob_torch(self, TH):
        """Exact differentiable 9D log-posterior on GPU!"""
        M_w, q_w, ce_w, ca_w, ex_w, ey_w, ci_w, ld_w, ph_w = [TH[:, j] for j in range(9)]
        e_w = torch.sqrt(ex_w * ex_w + ey_w * ey_w + 1e-10)
        Xq = torch.stack([torch.log(q_w), q_w / ((1.0 + q_w) ** 2), ce_w, ca_w, ex_w, ey_w, e_w], dim=-1)
        Z, _ = self.predict_Z_torch(Xq)
        hc = self.decode_to_strain_torch(Z, M_w, torch.exp(ld_w), ci_w, ph_w)
        hp = hc.real * self.like.win_t.unsqueeze(0)
        hx = -hc.imag * self.like.win_t.unsqueeze(0)
        W = len(TH)
        hh_net = torch.zeros(W, dtype=torch.float64, device=self.device)
        xc_net = torch.zeros((W, self.like.npad), dtype=torch.float64, device=self.device)
        for k, (Fp, Fx) in enumerate(self.like.F_det):
            fk = torch.fft.fft(Fp * hp + Fx * hx, n=self.like.npad, dim=-1)
            hh_net = hh_net + torch.sum(self.like.w_t.unsqueeze(0) * (fk.real ** 2 + fk.imag ** 2), dim=-1)
            xc_net = xc_net + torch.fft.ifft(fk * self.like.fd_t[k].unsqueeze(0), dim=-1).real * self.like.npad
        max_lag = 30
        idx_win = torch.cat([torch.arange(0, max_lag + 1, device=self.device),
                             torch.arange(self.like.npad - max_lag, self.like.npad, device=self.device)])
        # Smooth soft-max (logsumexp, beta=40) over small coalescence time lags -> 100% smooth gradient!
        xc_w = xc_net[:, idx_win]
        dh_max = torch.logsumexp(40.0 * xc_w, dim=-1) / 40.0
        return dh_max - 0.5 * hh_net - 0.5 * self.like.dd_tot + 3.0 * ld_w


def estimate_ess(chain_2d):
    """Exact lag-autocorrelation Effective Sample Size averaged across parallel chains (chain: T x C x D)."""
    T, C, D = chain_2d.shape
    ess_d = []
    for d in range(D):
        ess_c = 0.0
        for c in range(C):
            x = chain_2d[:, c, d]
            x = x - np.mean(x)
            v = float(np.var(x))
            if v < 1e-18:
                continue
            ac = np.correlate(x, x, mode="full")[T - 1 :] / (v * T)
            # Initial positive sequence truncation (Geyer)
            tau = 1.0
            for lag in range(1, min(T // 2, 120)):
                if ac[lag] <= 0.0:
                    break
                tau += 2.0 * float(ac[lag])
            ess_c += T / max(tau, 1.0)
        ess_d.append(ess_c)
    return float(np.min(ess_d)), float(np.median(ess_d))


def run_hmc_hessian_precond(diff_model, theta_init, lo, hi, n_chains=24, n_steps=160, burn=50, L_leap=5, device="cuda"):
    """Hessian/Fisher-Preconditioned Batched PyTorch Autodiff HMC on GPU!"""
    t0 = time.time()
    D = len(theta_init)
    lo_t = torch.tensor(lo, dtype=torch.float64, device=device)
    hi_t = torch.tensor(hi, dtype=torch.float64, device=device)
    span_t = hi_t - lo_t

    # Estimate exact local Fisher/Hessian diagonal scale via finite diff of exact autograd gradient at theta_init!
    th0 = torch.tensor(theta_init, dtype=torch.float64, device=device).unsqueeze(0)
    diag_H = np.zeros(D, dtype=np.float64)
    for k in range(D):
        h = 1e-3 * float(hi[k] - lo[k])
        tp = th0.clone(); tp[0, k] = min(hi[k] - 1e-5, theta_init[k] + h); tp.requires_grad_(True)
        tm = th0.clone(); tm[0, k] = max(lo[k] + 1e-5, theta_init[k] - h); tm.requires_grad_(True)
        gp = torch.autograd.grad(diff_model.log_prob_torch(tp).sum(), tp)[0][0, k].item()
        gm = torch.autograd.grad(diff_model.log_prob_torch(tm).sum(), tm)[0][0, k].item()
        diag_H[k] = max(-(gp - gm) / (2.0 * h), 1.0 / ((0.15 * (hi[k] - lo[k])) ** 2))
    # Preconditioning std = 1 / sqrt(diag_H) (exact OPTIMUS Laplace-Hessian mass matrix!)
    inv_sqrt_M = torch.tensor(np.clip(1.0 / np.sqrt(diag_H), 1e-4, 0.12 * (hi - lo)), dtype=torch.float64, device=device)

    rng = np.random.default_rng(777)
    q_cur = torch.tensor(theta_init, dtype=torch.float64, device=device).unsqueeze(0) + torch.tensor(
        rng.normal(0.0, 0.5, size=(n_chains, D)), dtype=torch.float64, device=device
    ) * inv_sqrt_M.unsqueeze(0)
    q_cur = torch.clamp(q_cur, lo_t + 1e-4 * span_t, hi_t - 1e-4 * span_t)

    def val_and_grad(q_in):
        q_v = q_in.detach().requires_grad_(True)
        lp = diff_model.log_prob_torch(q_v)
        g = torch.autograd.grad(lp.sum(), q_v)[0]
        return lp.detach(), torch.clamp(g.detach(), -1e5, 1e5)

    lp_cur, g_cur = val_and_grad(q_cur)
    eps = 0.28  # step size in preconditioned coordinates (adapted smoothly during burn-in!)
    chain = []
    acc_tot = 0

    for st in range(n_steps):
        p0 = torch.randn((n_chains, D), dtype=torch.float64, device=device)
        q = q_cur.clone(); p = p0.clone(); g = g_cur.clone()
        # Preconditioned leapfrog: q' = q + eps * M^{-1/2} p,  p' = p + eps * M^{-1/2} grad_q log_p
        p = p + 0.5 * eps * (inv_sqrt_M * g)
        valid = torch.ones(n_chains, dtype=torch.bool, device=device)
        for lf in range(L_leap):
            q = q + eps * (inv_sqrt_M * p)
            in_b = torch.all((q >= lo_t) & (q <= hi_t), dim=-1)
            valid = valid & in_b
            q_safe = torch.clamp(q, lo_t + 1e-5 * span_t, hi_t - 1e-5 * span_t)
            lp_n, g_n = val_and_grad(q_safe)
            if lf < L_leap - 1:
                p = p + eps * (inv_sqrt_M * g_n)
            else:
                p = p + 0.5 * eps * (inv_sqrt_M * g_n)

        H_old = -lp_cur + 0.5 * torch.sum(p0 * p0, dim=-1)
        H_new = -lp_n + 0.5 * torch.sum(p * p, dim=-1)
        log_a = H_old - H_new
        u_r = torch.log(torch.rand(n_chains, dtype=torch.float64, device=device))
        acc = valid & torch.isfinite(log_a) & (u_r < log_a)
        q_cur = torch.where(acc.unsqueeze(-1), q_safe, q_cur)
        lp_cur = torch.where(acc, lp_n, lp_cur)
        g_cur = torch.where(acc.unsqueeze(-1), g_n, g_cur)
        ar = float(acc.float().mean().item())
        if st < burn:
            # Dual-averaging-style gentle step-size adaptation toward target 0.65 acceptance!
            eps = float(np.clip(eps * math.exp(0.12 * (ar - 0.65)), 0.04, 0.90))
        else:
            chain.append(q_cur.cpu().numpy())
            acc_tot += ar

    elapsed = time.time() - t0
    ch_arr = np.stack(chain, axis=0)  # (T, C, D)
    min_ess, med_ess = estimate_ess(ch_arr)
    return ch_arr.reshape(-1, D), acc_tot / max(n_steps - burn, 1), min_ess, med_ess, elapsed


def run_experiment3_hmc_and_continuous_gn_oed(comb, m_dino, device="cuda"):
    print("\n" + "=" * 116, flush=True)
    print("EXPERIMENT 3A: HESSIAN-PRECONDITIONED PYTORCH AUTODIFF HMC vs GRADIENT-FREE emcee (CONTINUOUS 9D GW PE)", flush=True)
    print("=" * 116, flush=True)
    X, th5, sids = comb["feat7"], comb["theta5"], comb["sids"]
    H_hi, H_c, H_eob = comb["H_hi"], comb["H_amr"], comb["H_eob"]
    valid_eob = comb["vec_err"] < 0.015
    qs, es = th5[:, 0], np.hypot(th5[:, 3], th5[:, 4])
    N = len(X)
    def pick_closest(q_t, e_t):
        return int(np.argmin(((qs - q_t) / 0.5) ** 2 + ((es - e_t) / 0.04) ** 2))
    evs = [pick_closest(8.55, 0.16), pick_closest(4.0, 0.30)]
    M_true, dL_true, iota_true, phi_true = 60.0, 400.0, math.pi / 3.0, 0.7
    ci_t = math.cos(iota_true)
    out3 = {"hmc_vs_emcee": {}, "continuous_gn_oed": {}}

    for k_ev, ev in enumerate(evs):
        keep = [i for i in range(N) if i != ev]
        basis = MultiModeEccSVDBasis(16, 16, 18).fit(np.vstack([H_c[keep], H_hi[keep]]))
        slices = [(0, basis.ka), (basis.ka, basis.ka + basis.kp), (basis.ka + basis.kp, basis.ka + basis.kp + basis.kh)]
        Yc, Yf, Ze = basis.encode(H_c), basis.encode(H_hi), basis.encode(H_eob)
        keep_eob = [i for i in keep if valid_eob[i]]
        m_eob_cont = MultiChannelFineGP(slices, basis.mode_energy).fit(X[keep_eob], Ze[keep_eob])

        # Build scarce targeted context (48c + 12f)
        rng = np.random.default_rng(700 + k_ev)
        dists = np.linalg.norm((X[keep] - X[ev]) / (X.std(0) + 1e-6), axis=1)
        idx_k = np.array(keep)[np.argsort(dists)]
        ic = list(idx_k[:36]) + list(rng.choice(idx_k[36:], size=24, replace=False))
        ifi = list(idx_k[:8]) + list(rng.choice(idx_k[8:], size=6, replace=False))
        pfn_pred = GWMFPFNPredictor(m_dino, device=device).fit(
            X[ic], Yc[ic], X[ifi], Yf[ifi],
            Ye_c=m_eob_cont.predict(X[ic])[0], Ye_f=m_eob_cont.predict(X[ifi])[0]
        )

        q_t, s1_t, s2_t, ex_t, ey_t = th5[ev]
        ce_t = (q_t * s1_t + s2_t) / (1.0 + q_t); ca_t = 0.5 * (s1_t - s2_t); e_t = float(math.hypot(ex_t, ey_t))
        theta9_true = np.array([M_true, q_t, ce_t, ca_t, ex_t, ey_t, ci_t, math.log(dL_true), phi_true])
        lo = np.array([45.0, max(1.0, q_t * 0.72), max(-0.85, ce_t - 0.35), max(-0.85, ca_t - 0.35), ex_t - 0.16, ey_t - 0.16, -0.98, math.log(150.0), -math.pi])
        hi = np.array([78.0, min(11.0, q_t * 1.32), min(0.85, ce_t + 0.35), min(0.85, ca_t + 0.35), ex_t + 0.16, ey_t + 0.16, 0.98, math.log(1200.0), math.pi])
        like2d = TwoDetectorWhittleLikelihood(H_hi[ev], M_true, dL_true, iota_true, phi_true, 25.0, False, 4000 + k_ev, device)
        diff_m = DifferentiableTorchGWModel(pfn_pred, m_eob_cont, basis, like2d, device=device)

        # 1. Gradient-free emcee baseline (48 walkers x 560 steps, exact same DI-GW-MF-PFN!)
        t_em = time.time()
        def lp_np(TH):
            with torch.no_grad():
                return diff_m.log_prob_torch(torch.tensor(TH, dtype=torch.float64, device=device)).cpu().numpy()
        s_em, acc_em = run_emcee_continuous_9d(lp_np, theta9_true, lo, hi, n_walkers=48, n_steps=460, burn=160, seed=8000 + k_ev)
        dt_em = time.time() - t_em
        min_ess_em, med_ess_em = estimate_ess(s_em.reshape(300, 48, 9))

        # 2. Hessian-Preconditioned Autodiff HMC (24 chains x 160 steps, L=5 leapfrog!)
        s_hmc, acc_hmc, min_ess_h, med_ess_h, dt_hmc = run_hmc_hessian_precond(
            diff_m, theta9_true, lo, hi, n_chains=24, n_steps=160, burn=50, L_leap=5, device=device
        )

        print(f"\n  --- {sids[ev]} (q={q_t:.2f}, e={e_t:.3f}) ---", flush=True)
        for tag, samps, acc, mn_e, md_e, dt in [
            ("Gradient-Free emcee (48w x 460)", s_em, acc_em, min_ess_em, med_ess_em, dt_em),
            ("Autodiff Hessian-HMC (24c x 160)", s_hmc, acc_hmc, min_ess_h, med_ess_h, dt_hmc),
        ]:
            e_s = np.hypot(samps[:, 4], samps[:, 5]); dL_s = np.exp(samps[:, 7])
            zb = lambda a, t: abs(float(np.mean(a)) - t) / max(float(np.std(a)), 1e-6)
            i90 = lambda a, t: 1.0 if (np.quantile(a, 0.05) <= t <= np.quantile(a, 0.95)) else 0.0
            bM, bq, be = zb(samps[:, 0], M_true), zb(samps[:, 1], q_t), zb(e_s, e_t)
            cov = (i90(samps[:, 0], M_true) + i90(samps[:, 1], q_t) + i90(samps[:, 2], ce_t) + i90(e_s, e_t) + i90(samps[:, 6], ci_t) + i90(dL_s, dL_true)) / 6.0
            print(f"    {tag:34s} | t={dt:5.1f}s | acc={100*acc:4.1f}% | Med ESS/s={md_e/dt:6.1f} (Min={mn_e/dt:5.1f}) | Bias(M,q,e)=({bM:.2f},{bq:.2f},{be:.2f})s | 90%={100*cov:3.0f}%", flush=True)
            out3["hmc_vs_emcee"][f"{sids[ev]}_{tag[:8]}"] = {"time_s": dt, "acc": acc, "med_ess_per_s": md_e / dt, "min_ess_per_s": mn_e / dt, "cov": cov}

        # 3B. Continuous-Domain Gauss-Newton AutonomousOED (proposing 4 arbitrary continuous 5D Frontier points!)
        if k_ev == 0:
            print("\n" + "=" * 116, flush=True)
            print("EXPERIMENT 3B: CONTINUOUS-DOMAIN GAUSS-NEWTON AutonomousOED (ZERO DISCRETE 277-POOL RESTRICTION!)", flush=True)
            print("=" * 116, flush=True)
            # Compute exact 5D Gauss-Newton Hessian H = J_Z^T W_mode J_Z via DI-GW-MF-PFN autograd at theta_MAP!
            th5_map = torch.tensor([q_t, ce_t, ca_t, ex_t, ey_t], dtype=torch.float64, device=device, requires_grad=True)
            def x7_from_th5(t5):
                q_, ce_, ca_, ex_, ey_ = t5[0], t5[1], t5[2], t5[3], t5[4]
                return torch.stack([torch.log(q_), q_ / ((1.0 + q_) ** 2), ce_, ca_, ex_, ey_, torch.sqrt(ex_*ex_ + ey_*ey_ + 1e-10)], dim=-1)
            Z_map, _ = diff_m.predict_Z_torch(x7_from_th5(th5_map).unsqueeze(0))
            Z_map = Z_map.squeeze(0)  # (D,)
            J5 = torch.zeros((len(Z_map), 5), dtype=torch.float64, device=device)
            for d_i in range(len(Z_map)):
                J5[d_i] = torch.autograd.grad(Z_map[d_i], th5_map, retain_graph=True)[0]
            me_t = torch.tensor(basis.mode_energy / np.sum(basis.mode_energy), dtype=torch.float64, device=device)
            # Gauss-Newton Fisher matrix in continuous 5D space!
            H_gn = (J5.T * (625.0 * me_t)) @ J5
            evals_gn, evecs_gn = torch.linalg.eigh(H_gn)
            # Continuous gradient ascent proposing 4 parallel continuous NR coordinates (with continuous repulsion/Schur diversity!)
            proposed = []
            lo5 = torch.tensor([max(1.05, q_t * 0.78), -0.6, -0.6, ex_t - 0.14, ey_t - 0.14], dtype=torch.float64, device=device)
            hi5 = torch.tensor([min(12.0, q_t * 1.25),  0.6,  0.6, ex_t + 0.14, ey_t + 0.14], dtype=torch.float64, device=device)
            X_obs_t = torch.tensor(X[ifi], dtype=torch.float64, device=device)
            sd_obs_t = torch.tensor(pfn_pred.sd_x[0], dtype=torch.float64, device=device)
            for b_i in range(4):
                # Initialize along successive Gauss-Newton principal uncertainty axes!
                cand = (th5_map.detach() + 0.08 * (hi5 - lo5) * torch.randn(5, dtype=torch.float64, device=device)).clamp(lo5, hi5).clone().requires_grad_(True)
                opt_c = torch.optim.Adam([cand], lr=0.03)
                for _ in range(60):
                    opt_c.zero_grad()
                    x7_c = x7_from_th5(cand)
                    _, zsd = diff_m.predict_Z_torch(x7_c.unsqueeze(0))
                    ep_var = torch.sum(me_t * (zsd.squeeze(0) ** 2))
                    # Gauss-Newton posterior relevance weight exp(-0.5 * dth^T H_gn dth / 25)
                    dth = cand - th5_map.detach()
                    post_w = torch.exp(-0.5 * torch.clamp(dth @ H_gn @ dth / 25.0, max=20.0))
                    # Continuous Schur-like squared-distance diversity against already-selected batch points & observed fine points!
                    all_sel = X_obs_t if not proposed else torch.cat([X_obs_t, torch.stack([x7_from_th5(p) for p in proposed])], dim=0)
                    d2 = torch.sum(((x7_c.unsqueeze(0) - all_sel) / sd_obs_t.unsqueeze(0)) ** 2, dim=-1)
                    div = 1.0 - torch.max(torch.exp(-1.5 * d2))
                    obj = -(post_w * torch.log1p(625.0 * ep_var * div))
                    obj.backward()
                    opt_c.step()
                    with torch.no_grad():
                        cand.copy_(cand.clamp(lo5, hi5))
                proposed.append(cand.detach().clone())

            print(f"  Target Event: {sids[ev]} at (q={q_t:.2f}, chi_e={ce_t:+.2f}, e={e_t:.3f})", flush=True)
            print(f"  Exact DI-PFN 5D Gauss-Newton Hessian Eigenvalues: {[round(float(v), 2) for v in evals_gn.cpu().numpy()[::-1]]}", flush=True)
            print("  Proposed 4-Run Parallel Continuous Frontier Dendro-GR Batch (NO discrete catalog pool!):", flush=True)
            prop_list = []
            for j, p in enumerate(proposed, 1):
                pv = p.cpu().numpy()
                e_p = float(math.hypot(pv[3], pv[4]))
                prop_list.append([float(pv[0]), float(pv[1]), float(pv[2]), float(pv[3]), float(pv[4]), e_p])
                print(f"    Run #{j}: q={pv[0]:5.2f}, chi_eff={pv[1]:+.3f}, chi_a={pv[2]:+.3f}, (ex,ey)=({pv[3]:+.3f},{pv[4]:+.3f}) -> e={e_p:.3f}", flush=True)
            out3["continuous_gn_oed"] = {"target": [float(q_t), float(ce_t), float(e_t)], "gn_evals": [float(v) for v in evals_gn.cpu().numpy()[::-1]], "proposed_batch": prop_list}
    return out3


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sxs, comb = load_all_datasets()
    m_dino = load_pretrained_pfn(DINO_CKPT, device=device)

    out = {}
    out["exp1_free_hilbert_tangents"] = audit_free_nr_hilbert_tangents(sxs)
    out["exp2_dis_and_ge_mfgp"] = run_experiment2_dis_and_ge(sxs, comb, m_dino, device=device)
    out["exp3_hmc_and_cont_gn_oed"] = run_experiment3_hmc_and_continuous_gn_oed(comb, m_dino, device=device)

    p = OED_ROOT / "derivative_informed_nr_suite.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved complete OPTIMUS derivative-informed NR suite -> {p} (Total time: {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
