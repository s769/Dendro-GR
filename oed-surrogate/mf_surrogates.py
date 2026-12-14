#!/usr/bin/env python3
"""Multifidelity Eccentric GW Waveform Surrogates with Calibrated Joint Epistemic Uncertainty:
  1. FineOnlyGP:       Single-fidelity Reduced-Order SVD + Matérn-5/2 GP (standard NRSur/Doctor baseline)
  2. MFCoKrigingGP:    Exact Block-Matrix Kennedy & O'Hagan (2000) Auto-Regressive Multi-Fidelity GP
  3. MFWaveFormer:     Resolution-Conditioned Multifidelity Transformer Deep Ensemble (PyTorch ROCm)

Every surrogate predicts full peak-aligned (2,2) waveforms (A(u), P(u)) in milliseconds AND produces
joint posterior draws (y_coarse^{(s)}, y_fine^{(s)}) for exact Goal-Oriented Bayesian OED (EIG)!
"""
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Reduced-Order SVD Basis (exact lossless compression of eccentric A(u), P(u))
# ---------------------------------------------------------------------------

class WaveformSVDBasis:
    """Compact SVD reduced-order basis for peak-aligned (A(u), P(u)) eccentric waveforms."""
    def __init__(self, k_amp=20, k_ph=20):
        self.k_amp = k_amp
        self.k_ph = k_ph

    def fit(self, A, P):
        self.mu_A = A.mean(axis=0, keepdims=True)
        self.mu_P = P.mean(axis=0, keepdims=True)
        _, _, VtA = np.linalg.svd(A - self.mu_A, full_matrices=False)
        _, _, VtP = np.linalg.svd(P - self.mu_P, full_matrices=False)
        self.ka = min(self.k_amp, VtA.shape[0])
        self.kp = min(self.k_ph, VtP.shape[0])
        self.VA = VtA[: self.ka]  # (ka, Nt)
        self.VP = VtP[: self.kp]  # (kp, Nt)
        # Scale factors for uniform O(1) ML targets
        cA = (A - self.mu_A) @ self.VA.T
        cP = (P - self.mu_P) @ self.VP.T
        self.sd_A = np.maximum(cA.std(axis=0, keepdims=True), 1e-4)
        self.sd_P = np.maximum(cP.std(axis=0, keepdims=True), 1e-4)
        return self

    def encode(self, A, P):
        cA = ((A - self.mu_A) @ self.VA.T) / self.sd_A
        cP = ((P - self.mu_P) @ self.VP.T) / self.sd_P
        return np.concatenate([cA, cP], axis=-1)

    def decode(self, Z):
        # Z: (..., ka + kp)
        cA = Z[..., : self.ka] * self.sd_A
        cP = Z[..., self.ka :] * self.sd_P
        A = np.maximum(cA @ self.VA + self.mu_A, 0.0)
        P = cP @ self.VP + self.mu_P
        return A, P


def matern52(X1, X2, ls):
    """Matérn-5/2 kernel supporting BOTH scalar isotropic `ls` and per-dimension anisotropic ARD vector `ls`."""
    ls_arr = np.asarray(ls, dtype=np.float64)
    if ls_arr.ndim == 0:
        d2 = np.sum((X1[:, None, :] - X2[None, :, :]) ** 2, axis=-1)
        r = np.sqrt(np.maximum(d2, 0.0)) / max(float(ls_arr), 1e-6)
    else:
        inv_l = 1.0 / np.maximum(ls_arr.reshape(1, -1), 1e-6)
        A = X1 * inv_l
        B = X2 * inv_l
        d2 = np.sum((A[:, None, :] - B[None, :, :]) ** 2, axis=-1)
        r = np.sqrt(np.maximum(d2, 0.0))
    s5 = math.sqrt(5.0) * r
    return (1.0 + s5 + (5.0 / 3.0) * r * r) * np.exp(-s5)


def _tune_matern52_loo_ard(Xn, Y, w_m, ls_grid, nv_grid, enable_ard=True, reg_l2=0.15):
    """Unified, strictly fair LOO-CV hyperparameter tuner (used identically by Track A & Track B!):
      1. Exact energy-weighted analytic LOO-CV grid search over isotropic (ls, nv).
      2. If enable_ard and n >= max(10, da + 4) (strict degrees-of-freedom guardrail so small-N
         sets never overfit da+1 ARD parameters!): warm-starts hierarchical-shrinkage regularized
         Anisotropic ARD optimization from the isotropic optimum, and accepts ARD ONLY when its
         raw LOO-CV MSE strictly beats isotropic by >= 10% (zero small-N regression!).
    Returns: (ls_best [float or (D,) ndarray], nv_best [float]).
    """
    n, d = Xn.shape
    best_iso = 1e30
    best_p = (2.5, 1e-3)
    for ls in ls_grid:
        K = matern52(Xn, Xn, ls)
        for nv in nv_grid:
            try:
                L = np.linalg.cholesky(K + nv * np.eye(n))
                Kinv = np.linalg.solve(L.T, np.linalg.solve(L, np.eye(n)))
                alpha = Kinv @ Y
                loo = alpha / np.maximum(np.diag(Kinv)[:, None], 1e-12)
                sc = float(np.mean(np.sum((loo ** 2) * w_m[None, :], axis=1))) if w_m is not None else float(np.mean(loo ** 2))
                if sc < best_iso:
                    best_iso = sc
                    best_p = (ls, nv)
            except np.linalg.LinAlgError:
                continue

    ls_iso, nv_iso = best_p
    active = np.std(Xn, axis=0) > 1e-6
    da = int(np.sum(active))
    if (not enable_ard) or n < max(10, da + 4) or da < 2:
        return ls_iso, nv_iso

    from scipy.optimize import minimize
    Xa = Xn[:, active]
    nv_lo, nv_hi = math.log(min(nv_grid)), math.log(max(nv_grid))

    def eval_raw_mse(inv_ls_a, nv_v):
        K = matern52(Xa, Xa, 1.0 / np.maximum(inv_ls_a, 1e-4)) + nv_v * np.eye(n)
        L = np.linalg.cholesky(K)
        Ki = np.linalg.solve(L.T, np.linalg.solve(L, np.eye(n)))
        loo = (Ki @ Y) / np.maximum(np.diag(Ki)[:, None], 1e-12)
        return float(np.mean(np.sum((loo ** 2) * w_m[None, :], axis=1))) if w_m is not None else float(np.mean(loo ** 2))

    def obj(p):
        lil = np.clip(p[:da], -5.0, 2.2)
        lnv = float(np.clip(p[da], nv_lo, nv_hi))
        try:
            mse = eval_raw_mse(np.exp(lil), math.exp(lnv))
            # Hierarchical L2 shrinkage toward isotropic prevents small-N ARD overfitting!
            pen = reg_l2 * float(np.mean((lil - np.mean(lil)) ** 2))
            return math.log(mse + 1e-12) + pen
        except np.linalg.LinAlgError:
            return 1e6

    p0 = np.concatenate([np.full(da, -math.log(max(ls_iso, 1e-3))), [math.log(max(nv_iso, 1e-7))]])
    r = minimize(obj, p0, method="Powell", options={"maxiter": 260, "ftol": 1e-4})
    lil_opt = np.clip(r.x[:da], -5.0, 2.2)
    nv_opt = math.exp(float(np.clip(r.x[da], nv_lo, nv_hi)))
    try:
        ard_mse = eval_raw_mse(np.exp(lil_opt), nv_opt)
    except np.linalg.LinAlgError:
        return ls_iso, nv_iso

    # Strict guardrail: adopt ARD only when raw LOO-CV improves >= 10% over isotropic!
    if ard_mse < 0.90 * best_iso:
        ls_vec = np.full(d, 1e4, dtype=np.float64)  # inactive constant dims get infinite lengthscale
        ls_vec[active] = np.exp(-lil_opt)
        return ls_vec, nv_opt
    return ls_iso, nv_iso


# ---------------------------------------------------------------------------
# 1. Single-Fidelity Fine-Only GP Surrogate (Standard NRSur / Doctor Baseline)
# ---------------------------------------------------------------------------

class FineOnlyGP:
    """Single-fidelity Matérn-5/2 GP in SVD basis with analytic LOO-CV tuning & exact posterior draws."""
    def __init__(self):
        self.ls = 2.0
        self.noise = 1e-3

    def fit(self, X_f, Y_f, mode_energy=None):
        self.mu_x = X_f.mean(0, keepdims=True)
        self.sd_x = np.maximum(X_f.std(0, keepdims=True), 0.15)
        self.Xf_n = (X_f - self.mu_x) / self.sd_x
        self.Yf = Y_f.copy()
        n = len(X_f)
        if mode_energy is not None and len(mode_energy) == Y_f.shape[1]:
            w_m = np.asarray(mode_energy, dtype=np.float64)
            w_m = w_m / (np.sum(w_m) + 1e-30)
        else:
            w_m = None
        self.ls, self.noise = _tune_matern52_loo_ard(
            self.Xf_n, self.Yf, w_m,
            ls_grid=(0.7, 1.4, 2.5, 4.5, 8.0, 14.0, 24.0),
            nv_grid=(1e-5, 3e-4, 3e-3, 3e-2, 1.5e-1),
            enable_ard=True, reg_l2=0.15,
        )
        K = matern52(self.Xf_n, self.Xf_n, self.ls) + self.noise * np.eye(n)
        self.L = np.linalg.cholesky(K)
        self.alpha = np.linalg.solve(self.L.T, np.linalg.solve(self.L, self.Yf))
        # Estimate per-output marginal scale s2_d via exact GP MLE: (1/n) y^T K^{-1} y
        self.s2_d = np.maximum(np.sum(self.Yf * self.alpha, axis=0) / max(n, 1), 1e-6)
        return self

    def predict(self, X_te, return_cov=False):
        Xte_n = (X_te - self.mu_x) / self.sd_x
        Ks = matern52(Xte_n, self.Xf_n, self.ls)
        mean = Ks @ self.alpha
        v = np.linalg.solve(self.L, Ks.T)
        if not return_cov:
            var_k = np.maximum(1.0 + self.noise - np.sum(v ** 2, axis=0), 1e-7)
            std = np.sqrt(var_k[:, None] * self.s2_d[None, :])
            return mean, std
        Kss = matern52(Xte_n, Xte_n, self.ls) + 1e-6 * np.eye(len(X_te))
        cov_k = Kss - v.T @ v
        cov_k = 0.5 * (cov_k + cov_k.T)
        return mean, cov_k, self.s2_d

    def sample_joint(self, X_te, n_samples=32, rng=None):
        """Draw S correlated posterior trajectories (returns fine samples; coarse=fine for 1-fidelity)."""
        if rng is None:
            rng = np.random.default_rng(0)
        mean, cov_k, s2_d = self.predict(X_te, return_cov=True)
        # Eigen-decompose spatial covariance cov_k once (shared across D modes!)
        evals, evecs = np.linalg.eigh(cov_k)
        L_sp = evecs * np.sqrt(np.maximum(evals, 0.0))[None, :]  # (M, M)
        M, D = mean.shape
        eps = rng.standard_normal((n_samples, M, D))
        # samp[s] = mean + L_sp @ eps[s] * sqrt(s2_d)
        samps = mean[None, :, :] + np.einsum("ij,sjd->sid", L_sp, eps) * np.sqrt(s2_d)[None, None, :]
        return samps, samps

    def joint_cov(self, X_te):
        """Return exact (2M, 2M) spatial covariance & noise (nv_c, nv_f) for analytical Schur OED."""
        _, cov_k, _ = self.predict(X_te, return_cov=True)
        cov_both = np.block([[cov_k, cov_k], [cov_k, cov_k]])
        nv = float(self.noise + 1e-6)
        return cov_both, nv, nv


# ---------------------------------------------------------------------------
# 2. Exact Block-Matrix Kennedy & O'Hagan (2000) Multi-Fidelity Co-Kriging GP
# ---------------------------------------------------------------------------

class MFCoKrigingGP:
    """Auto-regressive Multi-Fidelity Co-Kriging GP:
      y_c(x) ~ GP(0, k_c)
      y_f(x) = rho * y_c(x) + delta(x),  delta(x) ~ GP(0, k_d)
    Handles arbitrary (nested OR non-nested) coarse & fine sets and gives exact joint (y_c, y_f) draws!
    """
    def __init__(self, rho=1.0):
        self.rho = float(rho)

    def fit(self, X_c, Y_c, X_f, Y_f):
        X_all = np.vstack([X_c, X_f]) if len(X_f) else X_c
        self.mu_x = X_all.mean(0, keepdims=True)
        self.sd_x = np.maximum(X_all.std(0, keepdims=True), 0.15)
        self.Xc_n = (X_c - self.mu_x) / self.sd_x
        self.Xf_n = (X_f - self.mu_x) / self.sd_x
        self.Yc = Y_c.copy()
        self.Yf = Y_f.copy()

        # Step 1: Tune coarse kernel k_c on (X_c, Y_c) via exact energy-weighted analytic LOO-CV
        nc = len(X_c)
        me_attr = getattr(self, "mode_energy", None)
        if me_attr is not None and len(me_attr) == Y_c.shape[1]:
            w_m = np.asarray(me_attr, dtype=np.float64)
            w_m = w_m / (np.sum(w_m) + 1e-30)
        else:
            w_m = None
        self.ls_c, self.nv_c = _tune_matern52_loo_ard(
            self.Xc_n, self.Yc, w_m,
            ls_grid=(0.8, 1.5, 2.5, 4.5, 8.0, 14.0, 24.0),
            nv_grid=(1e-5, 3e-4, 3e-3, 3e-2),
            enable_ard=True, reg_l2=0.15,
        )
        Kc_mat = matern52(self.Xc_n, self.Xc_n, self.ls_c) + self.nv_c * np.eye(nc)
        Lc = np.linalg.cholesky(Kc_mat)
        alpha_c = np.linalg.solve(Lc.T, np.linalg.solve(Lc, self.Yc))
        self.s2_c = np.maximum(np.sum(self.Yc * alpha_c, axis=0) / max(nc, 1), 1e-6)

        # Step 2: Estimate discrepancy delta = Y_f - rho * y_c_hat(X_f) and tune k_d on fine runs!
        nf = len(X_f)
        if nf == 0:
            self.ls_d, self.nv_d, self.gamma_d = 4.0, 1e-2, 0.05
            self.s2_d = 0.05 * self.s2_c
            self._build_joint_factor()
            return self

        Kfc = matern52(self.Xf_n, self.Xc_n, self.ls_c)
        Yc_at_f = Kfc @ alpha_c
        Delta = self.Yf - self.rho * Yc_at_f
        # Relative variance ratio gamma_d = Var(delta) / Var(y_c)
        self.s2_d_raw = np.maximum(np.mean(Delta ** 2, axis=0), 1e-6)
        self.gamma_d = float(np.clip(np.median(self.s2_d_raw / self.s2_c), 1e-4, 0.5))

        # Candidate discrepancy lengthscales: both isotropic AND scaled coarse ARD directions (no extra fine-set overfitting!)
        ls_d_cands = [1.0, 2.0, 4.0, 8.0, 16.0, 24.0]
        if np.asarray(self.ls_c).ndim > 0:
            ls_d_cands += [self.ls_c * m for m in (0.25, 0.5, 1.0, 2.0, 4.0)]
        best_sd = 1e30
        best_pd = (3.5, 1e-2)
        for ls in ls_d_cands:
            Kd = matern52(self.Xf_n, self.Xf_n, ls)
            for nv in (1e-4, 3e-3, 3e-2, 1.5e-1, 0.5):
                try:
                    L = np.linalg.cholesky(Kd + nv * np.eye(nf))
                    Kinv = np.linalg.solve(L.T, np.linalg.solve(L, np.eye(nf)))
                    a = Kinv @ Delta
                    loo = a / np.maximum(np.diag(Kinv)[:, None], 1e-12)
                    sc = float(np.mean(np.sum((loo ** 2) * w_m[None, :], axis=1))) if w_m is not None else float(np.mean(loo ** 2))
                    if sc < best_sd:
                        best_sd = sc
                        best_pd = (ls, nv)
                except np.linalg.LinAlgError:
                    continue
        self.ls_d, self.nv_d = best_pd
        # Refine exact MLE scale of delta kernel
        Kd_mat = matern52(self.Xf_n, self.Xf_n, self.ls_d) + self.nv_d * np.eye(nf)
        Ld = np.linalg.cholesky(Kd_mat)
        ad = np.linalg.solve(Ld.T, np.linalg.solve(Ld, Delta))
        self.s2_d = np.maximum(np.sum(Delta * ad, axis=0) / max(nf, 1), 1e-6)
        self.gamma_d = float(np.clip(np.median(self.s2_d / self.s2_c), 1e-4, 0.5))
        self._build_joint_factor()
        return self

    def _build_joint_factor(self):
        nc, nf = len(self.Xc_n), len(self.Xf_n)
        K_cc = matern52(self.Xc_n, self.Xc_n, self.ls_c) + self.nv_c * np.eye(nc)
        if nf == 0:
            self.K_joint = K_cc
            self.Y_joint = self.Yc
        else:
            K_cf = self.rho * matern52(self.Xc_n, self.Xf_n, self.ls_c)
            K_ff = (
                (self.rho ** 2) * matern52(self.Xf_n, self.Xf_n, self.ls_c)
                + self.gamma_d * (matern52(self.Xf_n, self.Xf_n, self.ls_d) + self.nv_d * np.eye(nf))
                + 1e-5 * np.eye(nf)
            )
            self.K_joint = np.block([[K_cc, K_cf], [K_cf.T, K_ff]])
            self.Y_joint = np.vstack([self.Yc, self.Yf])
        self.L_joint = np.linalg.cholesky(self.K_joint + 1e-7 * np.eye(len(self.K_joint)))
        self.alpha_joint = np.linalg.solve(self.L_joint.T, np.linalg.solve(self.L_joint, self.Y_joint))

    def predict_fine(self, X_te):
        Xte_n = (X_te - self.mu_x) / self.sd_x
        Kc_tc = self.rho * matern52(Xte_n, self.Xc_n, self.ls_c)
        if len(self.Xf_n) > 0:
            Kf_tf = (self.rho ** 2) * matern52(Xte_n, self.Xf_n, self.ls_c) + self.gamma_d * matern52(Xte_n, self.Xf_n, self.ls_d)
            Ks = np.hstack([Kc_tc, Kf_tf])
        else:
            Ks = Kc_tc
        mean = Ks @ self.alpha_joint
        v = np.linalg.solve(self.L_joint, Ks.T)
        var_k = np.maximum((self.rho ** 2) + self.gamma_d * (1.0 + self.nv_d) - np.sum(v ** 2, axis=0), 1e-7)
        std = np.sqrt(var_k[:, None] * self.s2_c[None, :])
        return mean, std

    def sample_joint(self, X_te, n_samples=32, rng=None):
        """Draw S EXACTLY JOINTLY-CORRELATED posterior pairs (Y_coarse^{(s)}, Y_fine^{(s)}) on X_te!
        This makes Goal-Oriented Multifidelity EIG mathematically exact (captures exact correlation
        between observing coarse NR at x_i and reducing fine NR posterior uncertainty at x_j!)."""
        if rng is None:
            rng = np.random.default_rng(0)
        Xte_n = (X_te - self.mu_x) / self.sd_x
        M = len(X_te)
        # Cross-covariance from [X_te(coarse); X_te(fine)] to [X_c; X_f]
        K_tc_c = matern52(Xte_n, self.Xc_n, self.ls_c)
        K_tf_c = self.rho * K_tc_c
        if len(self.Xf_n) > 0:
            K_tc_f = self.rho * matern52(Xte_n, self.Xf_n, self.ls_c)
            K_tf_f = (self.rho ** 2) * matern52(Xte_n, self.Xf_n, self.ls_c) + self.gamma_d * matern52(Xte_n, self.Xf_n, self.ls_d)
            Ks = np.block([[K_tc_c, K_tc_f], [K_tf_c, K_tf_f]])
        else:
            Ks = np.vstack([K_tc_c, K_tf_c])

        # Prior block covariance of [X_te(coarse); X_te(fine)]
        K_c_tt = matern52(Xte_n, Xte_n, self.ls_c)
        K_d_tt = matern52(Xte_n, Xte_n, self.ls_d)
        K_ss = np.block([
            [K_c_tt + 1e-6 * np.eye(M), self.rho * K_c_tt],
            [self.rho * K_c_tt, (self.rho ** 2) * K_c_tt + self.gamma_d * K_d_tt + 1e-6 * np.eye(M)],
        ])
        mean_both = Ks @ self.alpha_joint  # (2M, D)
        v = np.linalg.solve(self.L_joint, Ks.T)
        cov_both = K_ss - v.T @ v
        cov_both = 0.5 * (cov_both + cov_both.T)

        evals, evecs = np.linalg.eigh(cov_both)
        L_sp = evecs * np.sqrt(np.maximum(evals, 0.0))[None, :]
        D = mean_both.shape[1]
        eps = rng.standard_normal((n_samples, 2 * M, D))
        samps = mean_both[None, :, :] + np.einsum("ij,sjd->sid", L_sp, eps) * np.sqrt(self.s2_c)[None, None, :]
        return samps[:, :M, :], samps[:, M:, :]

    def joint_cov(self, X_te):
        """Return exact (2M, 2M) block-GP joint spatial covariance & (nv_c, nv_f) for Schur-complement EIG."""
        Xte_n = (X_te - self.mu_x) / self.sd_x
        M = len(X_te)
        K_tc_c = matern52(Xte_n, self.Xc_n, self.ls_c)
        K_tf_c = self.rho * K_tc_c
        if len(self.Xf_n) > 0:
            K_tc_f = self.rho * matern52(Xte_n, self.Xf_n, self.ls_c)
            K_tf_f = (self.rho ** 2) * matern52(Xte_n, self.Xf_n, self.ls_c) + self.gamma_d * matern52(Xte_n, self.Xf_n, self.ls_d)
            Ks = np.block([[K_tc_c, K_tc_f], [K_tf_c, K_tf_f]])
        else:
            Ks = np.vstack([K_tc_c, K_tf_c])
        K_c_tt = matern52(Xte_n, Xte_n, self.ls_c)
        K_d_tt = matern52(Xte_n, Xte_n, self.ls_d)
        K_ss = np.block([
            [K_c_tt + 1e-6 * np.eye(M), self.rho * K_c_tt],
            [self.rho * K_c_tt, (self.rho ** 2) * K_c_tt + self.gamma_d * K_d_tt + 1e-6 * np.eye(M)],
        ])
        v = np.linalg.solve(self.L_joint, Ks.T)
        cov_both = K_ss - v.T @ v
        cov_both = 0.5 * (cov_both + cov_both.T)
        nv_c = float(self.nv_c + 1e-6)
        nv_f = float(self.gamma_d * self.nv_d + 1e-5)
        return cov_both, nv_c, nv_f


# ---------------------------------------------------------------------------
# 3. Resolution-Conditioned Multifidelity Transformer Ensemble (MF-WaveFormer)
# ---------------------------------------------------------------------------

class _MFWaveFormerNet(nn.Module):
    """Parameter-to-Basis Cross-Attention Transformer with Continuous Resolution Conditioning f in [0, 1].
    Architecture:
      - Tokenizes each physical parameter into a d_model token + 1 continuous resolution token f.
      - K learnable waveform-basis query tokens cross-attend over parameter tokens and self-attend
        across modes (coupling amplitude & phase dynamics globally).
      - Base head predicts shared physics y_base(theta); fidelity residual head predicts f * delta(theta, f).
    """
    def __init__(self, in_dim, out_dim, d_model=64, n_heads=4, n_layers=2):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.n_q = 8  # 8 coupled latent mode tokens decoded -> out_dim basis coeffs

        # Per-feature scalar tokenizer + learnable feature identity embedding
        self.feat_w = nn.Parameter(torch.randn(in_dim, d_model) * 0.1)
        self.feat_b = nn.Parameter(torch.zeros(in_dim, d_model))
        self.param_mlp = nn.Sequential(nn.Linear(in_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model))

        # Learnable basis query tokens
        self.basis_q = nn.Parameter(torch.randn(1, self.n_q, d_model) * 0.05)

        # Cross-attention from basis queries to parameter tokens + self-attention across basis tokens
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=0.05, activation="gelu", batch_first=True, norm_first=True
        )
        self.base_dec = nn.TransformerDecoder(dec_layer, num_layers=n_layers)

        self.base_head = nn.Sequential(
            nn.LayerNorm(self.n_q * d_model),
            nn.Linear(self.n_q * d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, out_dim),
        )
        # Compact fidelity residual head (zero-initialized so scarce fine runs never blow up!)
        self.fid_head = nn.Sequential(
            nn.LayerNorm(d_model + in_dim + 1),
            nn.Linear(d_model + in_dim + 1, d_model),
            nn.GELU(),
            nn.Linear(d_model, out_dim),
        )
        nn.init.zeros_(self.fid_head[-1].weight)
        nn.init.zeros_(self.fid_head[-1].bias)

    def forward(self, x, f):
        # x: (B, in_dim), f: (B, 1) in [0, 1]
        B = x.shape[0]
        # Parameter memory tokens: (B, in_dim + 1, d_model)
        p_toks = x.unsqueeze(-1) * self.feat_w.unsqueeze(0) + self.feat_b.unsqueeze(0)
        g_tok = self.param_mlp(x).unsqueeze(1)
        mem = torch.cat([g_tok, p_toks], dim=1)
        q = self.basis_q.expand(B, -1, -1)
        h = self.base_dec(q, mem)  # (B, n_q, d_model)
        y_base = self.base_head(h.reshape(B, -1))
        # Fidelity residual conditioned on global parameter embedding + raw x + resolution f
        h_pool = h.mean(dim=1)
        delta = self.fid_head(torch.cat([h_pool, x, f], dim=-1))
        return y_base + f * delta


class MFWaveFormerEnsemble:
    """Deep Ensemble of S Resolution-Conditioned Multifidelity Transformers on PyTorch ROCm."""
    def __init__(self, n_ens=8, d_model=64, n_heads=4, n_layers=2, epochs=450, device="cuda"):
        self.n_ens = n_ens
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.epochs = epochs
        self.device = device
        self.models = []

    def fit(self, X_c, Y_c, X_f, Y_f, fine_weight=3.0, warm_start=False, warm_epochs=60):
        X_all = np.vstack([X_c, X_f]) if (len(X_c) and len(X_f)) else (X_f if len(X_f) else X_c)
        if not (warm_start and len(self.models) == self.n_ens):
            self.mu_x = X_all.mean(0, keepdims=True)
            self.sd_x = np.maximum(X_all.std(0, keepdims=True), 0.15)

        Xc_n = (X_c - self.mu_x) / self.sd_x if len(X_c) else np.zeros((0, X_all.shape[1]))
        Xf_n = (X_f - self.mu_x) / self.sd_x if len(X_f) else np.zeros((0, X_all.shape[1]))
        X_tr = np.vstack([Xc_n, Xf_n]).astype(np.float32)
        Y_tr = np.vstack([Y_c, Y_f]).astype(np.float32) if (len(X_c) and len(X_f)) else (Y_f if len(X_f) else Y_c).astype(np.float32)
        f_tr = np.concatenate([np.zeros(len(X_c)), np.ones(len(X_f))]).astype(np.float32)[:, None]
        w_tr = np.concatenate([np.ones(len(X_c)), np.full(len(X_f), fine_weight)]).astype(np.float32)[:, None]

        xt = torch.tensor(X_tr, device=self.device)
        yt = torch.tensor(Y_tr, device=self.device)
        ft = torch.tensor(f_tr, device=self.device)
        wt = torch.tensor(w_tr, device=self.device)

        in_dim, out_dim = X_tr.shape[1], Y_tr.shape[1]
        do_warm = warm_start and len(self.models) == self.n_ens
        n_ep = warm_epochs if do_warm else self.epochs
        lr_base = 1.2e-3 if do_warm else 3e-3
        lr_fid = 1.0e-3 if do_warm else 2e-3
        if not do_warm:
            self.models = []
        for s in range(self.n_ens):
            if do_warm:
                net = self.models[s]
            else:
                torch.manual_seed(7000 + s * 97)
                net = _MFWaveFormerNet(in_dim, out_dim, self.d_model, self.n_heads, self.n_layers).to(self.device)
            rng = np.random.default_rng(7000 + s * 97)
            boot_w = torch.tensor(rng.exponential(1.0, size=(len(X_tr), 1)).astype(np.float32), device=self.device)
            w_eff = wt * (0.35 + 0.65 * boot_w)
            w_eff = w_eff / (w_eff.mean() + 1e-6)

            opt = torch.optim.AdamW([
                {"params": [p for n, p in net.named_parameters() if "fid_head" not in n], "lr": lr_base, "weight_decay": 1e-3},
                {"params": [p for n, p in net.named_parameters() if "fid_head" in n], "lr": lr_fid, "weight_decay": 5e-2},
            ])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep, eta_min=1e-4)
            net.train()
            for _ in range(n_ep):
                pred = net(xt, ft)
                loss = torch.mean(w_eff * F.smooth_l1_loss(pred, yt, reduction="none", beta=0.25))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                sched.step()
            net.eval()
            if not do_warm:
                self.models.append(net)
        return self

    def sample_joint(self, X_te, n_samples=None, rng=None):
        """Return ensemble predictions (S, M, D) at f=0 (coarse) and f=1 (fine) in milliseconds on GPU."""
        Xte_n = ((X_te - self.mu_x) / self.sd_x).astype(np.float32)
        xt = torch.tensor(Xte_n, device=self.device)
        f0 = torch.zeros((len(X_te), 1), dtype=torch.float32, device=self.device)
        f1 = torch.ones((len(X_te), 1), dtype=torch.float32, device=self.device)
        sc, sf = [], []
        with torch.no_grad():
            for net in self.models:
                sc.append(net(xt, f0).cpu().numpy())
                sf.append(net(xt, f1).cpu().numpy())
        return np.stack(sc, axis=0), np.stack(sf, axis=0)

    def predict_fine(self, X_te):
        _, sf = self.sample_joint(X_te)
        return sf.mean(axis=0), sf.std(axis=0) + 1e-5

    def joint_cov(self, X_te, Yc_s=None, Yf_s=None):
        """EnKF-localized empirical (2M, 2M) joint covariance across Transformer ensemble members."""
        if Yc_s is None or Yf_s is None:
            Yc_s, Yf_s = self.sample_joint(X_te)
        S, M, D = Yf_s.shape
        Y_both = np.concatenate([Yc_s, Yf_s], axis=1)  # (S, 2M, D)
        dY = Y_both - Y_both.mean(axis=0, keepdims=True)
        cov_raw = np.einsum("sid,sjd->ij", dY, dY) / max((S - 1) * D, 1)
        # Spatial localization (EnKF Houtekamer-Mitchell taper) prevents spurious long-range rank-S correlations
        Xte_n = (X_te - self.mu_x) / self.sd_x
        loc = matern52(Xte_n, Xte_n, 2.5)
        loc_2 = np.block([[loc, loc], [loc, loc]])
        cov_both = cov_raw * loc_2
        cov_both = 0.5 * (cov_both + cov_both.T)
        diag_med = float(np.median(np.maximum(np.diag(cov_both), 1e-6)))
        nv = max(0.02 * diag_med, 1e-5)
        return cov_both, nv, nv
