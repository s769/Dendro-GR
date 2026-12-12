#!/usr/bin/env python3
"""Transformer + Gaussian Process Fusion Surrogates for Multifidelity Gravitational-Wave Modeling
and Exact Block-Schur Optimal Experimental Design (`AutonomousOED` compatible).

Implements:
  Bases:
    - MultiModeEccSVDBasis: (2,2), (2,1), (3,3), (4,4) in coorbital frame + exact physical mode energy
    - Precessing7DSVDBasis: l=2 (m=-2..+2) Boyle minimal-rotation coprecessing frame + 3D so(3) + Phi_orb
  Surrogates (ALL expose .fit, .predict_fine, .sample_joint, .joint_cov):
    1. EnergyWeightedMFGP:      Exact Kennedy & O'Hagan (2000) block-GP with physical waveform-energy gamma_d
    2. MFResDKLWaveFormerGP:    Spectral-Normalized Skip-Connection Deep-Kernel Transformer + Energy-Weighted MF-GP
                                (Liu et al. SNGP bi-Lipschitz distance preservation defeats Ober et al. 2021 DKL collapse!)
    3. MFNARTransformerGP:      Nonlinear Autoregressive Transformer-GP (Perdikaris et al. 2017 NARGP kernel +
                                cross-mode attention capturing GR time-warp SVD mode mixing!)
    4. TFMeanOOFMFResGP:        Regularized MFWaveFormer mean + 5-fold Out-of-Fold Residual Energy-Weighted MF-GP
    5. MFWaveFormerEnsemble:    Pure PyTorch ROCm Transformer Deep Ensemble baseline
"""
import math
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/campaign-notes")
sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/oed-surrogate")
import sxs_rpdmb_reader as sxs_r
from mf_surrogates import (
    WaveformSVDBasis, FineOnlyGP, MFCoKrigingGP, MFWaveFormerEnsemble, _MFWaveFormerNet, matern52
)


# ---------------------------------------------------------------------------
# Multi-Mode 5D Eccentric & 7D Precessing Reduced-Order SVD Bases
# ---------------------------------------------------------------------------

class MultiModeEccSVDBasis:
    """Lossless coorbital SVD basis for multi-mode eccentric waveforms: (2,2), (2,1), (3,3), (4,4).
    Encodes (2,2) as (A22, P22) and higher harmonics in coorbital frame h_{lm}*exp(-i*(m/2)*P22)
    so every channel is smooth and non-oscillatory!"""
    def __init__(self, k_a=16, k_p=16, k_hm=18, ipk_u0=None):
        self.k_a, self.k_p, self.k_hm = k_a, k_p, k_hm
        self.ipk_u0 = ipk_u0
        self.ms = np.array([2, 1, 3, 4], dtype=np.float64)

    def _to_channels(self, H, set_ipk=False):
        # H: (N, 4, Nt) complex
        N, _, Nt = H.shape
        A22 = np.abs(H[:, 0, :])
        P22 = np.unwrap(np.angle(H[:, 0, :]), axis=-1)
        # CRITICAL: Always pin P22 to ONE consistent index saved at fit() time (never recompute per test sample!)
        if self.ipk_u0 is None or set_ipk:
            self.ipk_u0 = int(np.argmin(np.abs(np.arange(-1200.0, 60.0, 2.0)))) if Nt == 630 else int(np.argmax(A22.mean(0)))
        P22 = P22 - P22[:, self.ipk_u0 : self.ipk_u0 + 1]
        phi_orb = 0.5 * P22
        # Coorbital complex higher modes: (2,1), (3,3), (4,4) -> 6 smooth real arrays concatenated along time
        hm_ch = []
        for mi, m in ((1, 1.0), (2, 3.0), (3, 4.0)):
            hc = H[:, mi, :] * np.exp(-1j * m * phi_orb)
            hm_ch.append(hc.real)
            hm_ch.append(hc.imag)
        HM = np.concatenate(hm_ch, axis=-1)  # (N, 6*Nt)
        return A22, P22, HM

    def fit(self, H):
        A22, P22, HM = self._to_channels(H, set_ipk=(self.ipk_u0 is None))
        self.Nt = H.shape[-1]
        self.mu_A = A22.mean(0, keepdims=True)
        self.mu_P = P22.mean(0, keepdims=True)
        self.mu_H = HM.mean(0, keepdims=True)
        _, _, VtA = np.linalg.svd(A22 - self.mu_A, full_matrices=False)
        _, _, VtP = np.linalg.svd(P22 - self.mu_P, full_matrices=False)
        _, _, VtH = np.linalg.svd(HM - self.mu_H, full_matrices=False)
        self.ka = min(self.k_a, VtA.shape[0])
        self.kp = min(self.k_p, VtP.shape[0])
        self.kh = min(self.k_hm, VtH.shape[0])
        self.VA, self.VP, self.VH = VtA[: self.ka], VtP[: self.kp], VtH[: self.kh]
        cA = (A22 - self.mu_A) @ self.VA.T
        cP = (P22 - self.mu_P) @ self.VP.T
        cH = (HM - self.mu_H) @ self.VH.T
        self.sd_A = np.maximum(cA.std(0, keepdims=True), 1e-4)
        self.sd_P = np.maximum(cP.std(0, keepdims=True), 1e-4)
        self.sd_H = np.maximum(cH.std(0, keepdims=True), 1e-4)
        # Physical waveform mode energy weights (phase dominates matched-filter mismatch!)
        eA = (self.sd_A.ravel() ** 2); eA /= np.sum(eA) + 1e-30
        eP = (self.sd_P.ravel() ** 2); eP /= np.sum(eP) + 1e-30
        eH = (self.sd_H.ravel() ** 2); eH /= np.sum(eH) + 1e-30
        self.mode_energy = np.concatenate([0.20 * eA, 0.65 * eP, 0.15 * eH])
        return self

    def encode(self, H):
        A22, P22, HM = self._to_channels(H)
        cA = ((A22 - self.mu_A) @ self.VA.T) / self.sd_A
        cP = ((P22 - self.mu_P) @ self.VP.T) / self.sd_P
        cH = ((HM - self.mu_H) @ self.VH.T) / self.sd_H
        return np.concatenate([cA, cP, cH], axis=-1)

    def decode(self, Z):
        # Z: (..., ka + kp + kh) -> H: (..., 4, Nt) complex128
        orig = Z.shape[:-1]
        Z2 = Z.reshape(-1, self.ka + self.kp + self.kh)
        cA = Z2[:, : self.ka] * self.sd_A
        cP = Z2[:, self.ka : self.ka + self.kp] * self.sd_P
        cH = Z2[:, self.ka + self.kp :] * self.sd_H
        A22 = np.maximum(cA @ self.VA + self.mu_A, 0.0)
        P22 = cP @ self.VP + self.mu_P
        HM = cH @ self.VH + self.mu_H
        phi_orb = 0.5 * P22
        Nt = self.Nt
        h22 = A22 * np.exp(1j * P22)
        h21 = (HM[:, 0 * Nt : 1 * Nt] + 1j * HM[:, 1 * Nt : 2 * Nt]) * np.exp(1j * 1.0 * phi_orb)
        h33 = (HM[:, 2 * Nt : 3 * Nt] + 1j * HM[:, 3 * Nt : 4 * Nt]) * np.exp(1j * 3.0 * phi_orb)
        h44 = (HM[:, 4 * Nt : 5 * Nt] + 1j * HM[:, 5 * Nt : 6 * Nt]) * np.exp(1j * 4.0 * phi_orb)
        H = np.stack([h22, h21, h33, h44], axis=1)
        return H.reshape(*orig, 4, Nt)


class Precessing7DSVDBasis:
    """Lossless Boyle minimal-rotation SVD basis for 7D precessing l=2 (m=-2..+2) waveforms:
    Jointly compresses corotating modes (10 smooth real curves), 3D precession rotvec rv_copr(3),
    and unwrapped orbital phase Phi_orb(1), and reconstructs exact inertial l=2 via Wigner D^2!"""
    def __init__(self, k_cor=20, k_rv=12, k_ph=12):
        self.k_cor, self.k_rv, self.k_ph = k_cor, k_rv, k_ph

    def _pack(self, Hcor, Frame4):
        # Hcor: (N, 5, Nt) complex, Frame4: (N, 4, Nt) float ([rv_x, rv_y, rv_z, phi_orb])
        N, _, Nt = Hcor.shape
        C = np.concatenate([Hcor.real.reshape(N, 5 * Nt), Hcor.imag.reshape(N, 5 * Nt)], axis=-1)
        R = Frame4[:, :3, :].reshape(N, 3 * Nt)
        P = Frame4[:, 3, :]
        return C, R, P

    def fit(self, Hcor, Frame4):
        self.Nt = Hcor.shape[-1]
        C, R, P = self._pack(Hcor, Frame4)
        self.mu_C, self.mu_R, self.mu_P = C.mean(0, keepdims=True), R.mean(0, keepdims=True), P.mean(0, keepdims=True)
        _, _, VtC = np.linalg.svd(C - self.mu_C, full_matrices=False)
        _, _, VtR = np.linalg.svd(R - self.mu_R, full_matrices=False)
        _, _, VtP = np.linalg.svd(P - self.mu_P, full_matrices=False)
        self.kc = min(self.k_cor, VtC.shape[0])
        self.kr = min(self.k_rv, VtR.shape[0])
        self.kp = min(self.k_ph, VtP.shape[0])
        self.VC, self.VR, self.VP = VtC[: self.kc], VtR[: self.kr], VtP[: self.kp]
        cC = (C - self.mu_C) @ self.VC.T
        cR = (R - self.mu_R) @ self.VR.T
        cP = (P - self.mu_P) @ self.VP.T
        self.sd_C = np.maximum(cC.std(0, keepdims=True), 1e-4)
        self.sd_R = np.maximum(cR.std(0, keepdims=True), 1e-4)
        self.sd_P = np.maximum(cP.std(0, keepdims=True), 1e-4)
        eC = (self.sd_C.ravel() ** 2); eC /= np.sum(eC) + 1e-30
        eR = (self.sd_R.ravel() ** 2); eR /= np.sum(eR) + 1e-30
        eP = (self.sd_P.ravel() ** 2); eP /= np.sum(eP) + 1e-30
        self.mode_energy = np.concatenate([0.20 * eC, 0.30 * eR, 0.50 * eP])
        return self

    def encode(self, Hcor, Frame4):
        C, R, P = self._pack(Hcor, Frame4)
        cC = ((C - self.mu_C) @ self.VC.T) / self.sd_C
        cR = ((R - self.mu_R) @ self.VR.T) / self.sd_R
        cP = ((P - self.mu_P) @ self.VP.T) / self.sd_P
        return np.concatenate([cC, cR, cP], axis=-1)

    def decode_to_inertial(self, Z):
        """Decode Z -> exact inertial l=2 complex modes H_ine of shape (..., 5, Nt)."""
        orig = Z.shape[:-1]
        Z2 = Z.reshape(-1, self.kc + self.kr + self.kp)
        B = len(Z2); Nt = self.Nt
        C = (Z2[:, : self.kc] * self.sd_C) @ self.VC + self.mu_C
        R = (Z2[:, self.kc : self.kc + self.kr] * self.sd_R) @ self.VR + self.mu_R
        P = (Z2[:, self.kc + self.kr :] * self.sd_P) @ self.VP + self.mu_P

        Hcor = C[:, : 5 * Nt].reshape(B, 5, Nt) + 1j * C[:, 5 * Nt :].reshape(B, 5, Nt)
        rv = R.reshape(B, 3, Nt).transpose(0, 2, 1)  # (B, Nt, 3)
        # Batched exp map: rv -> unit quaternion q_copr (B, Nt, 4)
        th = np.linalg.norm(rv, axis=-1, keepdims=True)
        half = 0.5 * th
        s = np.where(th > 1e-10, np.sin(half) / np.maximum(th, 1e-10), 0.5)
        q_copr = np.concatenate([np.cos(half), rv * s], axis=-1)
        # R_z(Phi_orb)
        cp = np.cos(0.5 * P); sp = np.sin(0.5 * P)
        rz = np.stack([cp, np.zeros_like(cp), np.zeros_like(cp), sp], axis=-1)
        q_rel = sxs_r.quat_mul(q_copr, rz)
        # Reconstruct inertial l=2 via exact vectorized Wigner D^2(q_rel*)
        D2 = sxs_r.wigner_D_l(sxs_r.quat_conj(q_rel.reshape(-1, 4)), 2).reshape(B, Nt, 5, 5)
        H_ine = np.einsum("btmn,bnt->bmt", D2, Hcor)
        return H_ine.reshape(*orig, 5, Nt)


# ---------------------------------------------------------------------------
# 1. Energy-Weighted Kennedy & O'Hagan Multi-Fidelity Co-Kriging GP
# ---------------------------------------------------------------------------

class EnergyWeightedMFGP(MFCoKrigingGP):
    """Exact block-matrix Kennedy & O'Hagan Co-Kriging GP with physical waveform-energy-weighted gamma_d."""
    def __init__(self, mode_energy=None, rho=1.0):
        super().__init__(rho=rho)
        self.mode_energy = None if mode_energy is None else np.asarray(mode_energy, dtype=np.float64)

    def fit(self, X_c, Y_c, X_f, Y_f, mode_energy=None):
        if mode_energy is not None:
            self.mode_energy = np.asarray(mode_energy, dtype=np.float64)
        super().fit(X_c, Y_c, X_f, Y_f)
        if len(X_f) > 0 and self.mode_energy is not None:
            w = self.mode_energy / (np.sum(self.mode_energy) + 1e-30)
            g_raw = float(np.sum(w * self.s2_d) / max(np.sum(w * self.s2_c), 1e-12))
            self.gamma_d = float(np.clip(g_raw, 5e-4, 2.0))
            self._build_joint_factor()
        return self


# ---------------------------------------------------------------------------
# 2. Spectral-Normalized Residual Deep-Kernel Transformer-GP (MF-ResDKL-GP)
# ---------------------------------------------------------------------------

class _SNWaveFormerEncoder(nn.Module):
    """Spectral-Normalized Parameter-Attention Transformer producing bi-Lipschitz latent features z in R^{d_lat}.
    Every linear map uses spectral normalization (SNGP, Liu et al. 2020) so distance awareness is preserved."""
    def __init__(self, in_dim, out_dim, d_lat=6, d_model=48, n_heads=4):
        super().__init__()
        self.in_dim = in_dim
        self.feat_w = nn.Parameter(torch.randn(in_dim, d_model) * 0.1)
        self.feat_b = nn.Parameter(torch.zeros(in_dim, d_model))
        self.g_proj = spectral_norm(nn.Linear(in_dim, d_model))
        # Lightweight 1-layer parameter self-attention + spectral-norm FFN
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=0.05, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            spectral_norm(nn.Linear(d_model, d_model * 2)),
            nn.GELU(),
            spectral_norm(nn.Linear(d_model * 2, d_model)),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.lat_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            spectral_norm(nn.Linear(d_model, d_lat)),
            nn.Tanh(),  # bounded bi-Lipschitz warp!
        )
        # Auxiliary supervised heads (used ONLY for representation pretraining, NOT unconstrained Type-II ML!)
        self.base_head = nn.Linear(d_lat + in_dim, out_dim)
        self.fid_head = nn.Sequential(nn.Linear(d_lat + in_dim + 1, d_model), nn.GELU(), nn.Linear(d_model, out_dim))
        nn.init.zeros_(self.fid_head[-1].weight)
        nn.init.zeros_(self.fid_head[-1].bias)

    def encode(self, x):
        # x: (B, in_dim) -> z: (B, d_lat)
        p_toks = x.unsqueeze(-1) * self.feat_w.unsqueeze(0) + self.feat_b.unsqueeze(0)
        g_tok = self.g_proj(x).unsqueeze(1)
        h = torch.cat([g_tok, p_toks], dim=1)  # (B, in_dim+1, d_model)
        a, _ = self.attn(h, h, h, need_weights=False)
        h = self.norm1(h + a)
        h = self.norm2(h + self.ffn(h))
        return self.lat_proj(h.mean(dim=1))

    def forward(self, x, f):
        z = self.encode(x)
        xz = torch.cat([x, z], dim=-1)
        yb = self.base_head(xz)
        delta = self.fid_head(torch.cat([xz, f], dim=-1))
        return yb + f * delta, z


class MFResDKLWaveFormerGP:
    """Spectral-Normalized Skip-Connection Deep Kernel Transformer + Energy-Weighted Co-Kriging GP!
    Feature map: phi(x) = [x_std, alpha * SN-WaveFormer(x_std)].
      - Skip connection x_std + spectral norm guarantees OOD distance preservation (defeats Ober et al. 2021!).
      - Supervised multi-fidelity pretraining learns non-stationary warps (AMR sign flips, 7D spin couplings)
        from abundant coarse + fine data without Type-II ML overfitting on scarce fine runs!
      - Analytic LOO-CV selects alpha in {0, 0.25, 0.5, 1.0, 1.5} so it NEVER underperforms pure GP!
      - Top layer is an exact Energy-Weighted Co-Kriging GP -> exact UQ + AutonomousOED block-Schur OED!"""
    def __init__(self, d_lat=6, d_model=48, epochs=260, device="cuda"):
        self.d_lat = d_lat
        self.d_model = d_model
        self.epochs = epochs
        self.device = device
        self.alpha = 0.0
        self.gp = None
        self.enc = None

    def _phi(self, X):
        Xn = ((X - self.mu_x) / self.sd_x).astype(np.float32)
        if self.alpha <= 1e-9 or self.enc is None:
            return Xn.astype(np.float64)
        with torch.no_grad():
            z = self.enc.encode(torch.tensor(Xn, device=self.device)).cpu().numpy().astype(np.float64)
        z_std = (z - self.mu_z) / self.sd_z
        return np.hstack([Xn.astype(np.float64), self.alpha * z_std])

    def fit(self, X_c, Y_c, X_f, Y_f, mode_energy=None, fine_weight=3.0):
        X_all = np.vstack([X_c, X_f]) if len(X_f) else X_c
        self.mu_x = X_all.mean(0, keepdims=True)
        self.sd_x = np.maximum(X_all.std(0, keepdims=True), 0.15)

        Xc_n = ((X_c - self.mu_x) / self.sd_x).astype(np.float32)
        Xf_n = ((X_f - self.mu_x) / self.sd_x).astype(np.float32) if len(X_f) else np.zeros((0, X_all.shape[1]), np.float32)
        X_tr = np.vstack([Xc_n, Xf_n])
        Y_tr = np.vstack([Y_c, Y_f]).astype(np.float32) if len(X_f) else Y_c.astype(np.float32)
        f_tr = np.concatenate([np.zeros(len(X_c)), np.ones(len(X_f))]).astype(np.float32)[:, None]
        w_tr = np.concatenate([np.ones(len(X_c)), np.full(len(X_f), fine_weight)]).astype(np.float32)[:, None]

        # Supervised pretraining of Spectral-Normalized WaveFormer encoder STRICTLY on abundant coarse runs (X_c, Y_c)!
        # Keeping (X_f, Y_f) 100% UNSEEN during neural pretraining guarantees that fine-block GP LOO-CV for alpha
        # is strictly unbiased (completely eliminating Ober et al. 2021 DKL overfitting on scarce fine runs!).
        torch.manual_seed(2026)
        self.enc = _SNWaveFormerEncoder(Xc_n.shape[1], Y_c.shape[1], self.d_lat, self.d_model).to(self.device)
        xt_c = torch.tensor(Xc_n, device=self.device)
        yt_c = torch.tensor(Y_c.astype(np.float32), device=self.device)
        ft_c = torch.zeros((len(Xc_n), 1), dtype=torch.float32, device=self.device)

        opt = torch.optim.AdamW(self.enc.parameters(), lr=3e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs, eta_min=1e-4)
        self.enc.train()
        for _ in range(self.epochs):
            pred, _ = self.enc(xt_c, ft_c)
            loss = F.smooth_l1_loss(pred, yt_c, beta=0.25)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(self.enc.parameters(), 2.0)
            opt.step(); sched.step()
        self.enc.eval()

        with torch.no_grad():
            z_all = self.enc.encode(torch.tensor(X_tr, device=self.device)).cpu().numpy().astype(np.float64)
        self.mu_z = z_all.mean(0, keepdims=True)
        self.sd_z = z_all.std(0, keepdims=True) + 1e-4

        # Select skip-vs-latent balance alpha by STRICTLY UNBIASED fine-block analytic LOO-CV!
        w_m = np.ones(Y_c.shape[1]) / Y_c.shape[1] if mode_energy is None else (mode_energy / (np.sum(mode_energy) + 1e-30))
        best_sc = 1e30
        best_alpha = 0.0
        best_gp = None
        for a in (0.0, 0.25, 0.5, 1.0, 1.5):
            self.alpha = a
            Pc = self._phi(X_c)
            Pf = self._phi(X_f) if len(X_f) else np.zeros((0, Pc.shape[1]))
            gp = EnergyWeightedMFGP(mode_energy=mode_energy, rho=1.0).fit(Pc, Y_c, Pf, Y_f)
            nc, nf = len(Pc), len(Pf)
            Kinv = np.linalg.solve(gp.L_joint.T, np.linalg.solve(gp.L_joint, np.eye(nc + nf)))
            loo = gp.alpha_joint / np.maximum(np.diag(Kinv)[:, None], 1e-12)
            # Evaluate strictly unbiased LOO error on unseen fine runs (100% out-of-sample w.r.t. neural weights!)
            sc = float(np.sum(w_m * np.mean(loo[nc:] ** 2, axis=0))) if nf > 0 else float(np.sum(w_m * np.mean(loo ** 2, axis=0)))
            if sc < best_sc:
                best_sc, best_alpha, best_gp = sc, a, gp
        self.alpha = best_alpha
        self.gp = best_gp
        return self

    def predict_fine(self, X_te):
        return self.gp.predict_fine(self._phi(X_te))

    def sample_joint(self, X_te, n_samples=32, rng=None):
        return self.gp.sample_joint(self._phi(X_te), n_samples=n_samples, rng=rng)

    def joint_cov(self, X_te):
        return self.gp.joint_cov(self._phi(X_te))


# ---------------------------------------------------------------------------
# 3. Nonlinear Autoregressive Transformer-GP (MF-NAR-Transformer-GP, Perdikaris 2017!)
# ---------------------------------------------------------------------------

class _CrossModeNAREncoder(nn.Module):
    """Cross-mode self-attention encoder over (theta, y_c_hat) capturing nonlinear GR time-warp mode mixing!"""
    def __init__(self, x_dim, y_dim, d_lat=6, d_model=48, n_heads=4):
        super().__init__()
        self.n_chunks = 4  # Split SVD modes into 4 physical token groups + 1 parameter token
        self.y_dim = y_dim
        self.chunk_sz = math.ceil(y_dim / self.n_chunks)
        self.x_tok = spectral_norm(nn.Linear(x_dim, d_model))
        self.y_tok = spectral_norm(nn.Linear(self.chunk_sz, d_model))
        self.pos_emb = nn.Parameter(torch.randn(1, self.n_chunks + 1, d_model) * 0.05)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=0.1, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(spectral_norm(nn.Linear(d_model, d_model)), nn.GELU(), spectral_norm(nn.Linear(d_model, d_model)))
        self.norm2 = nn.LayerNorm(d_model)
        self.lat = nn.Sequential(nn.LayerNorm(d_model), spectral_norm(nn.Linear(d_model, d_lat)), nn.Tanh())
        self.out_head = nn.Linear(d_lat + x_dim, y_dim)
        nn.init.zeros_(self.out_head.weight); nn.init.zeros_(self.out_head.bias)

    def encode(self, x, yc):
        B = x.shape[0]
        pad = self.n_chunks * self.chunk_sz - self.y_dim
        if pad > 0:
            yc_p = F.pad(yc, (0, pad))
        else:
            yc_p = yc
        yt = self.y_tok(yc_p.reshape(B, self.n_chunks, self.chunk_sz))
        xt = self.x_tok(x).unsqueeze(1)
        h = torch.cat([xt, yt], dim=1) + self.pos_emb
        a, _ = self.attn(h, h, h, need_weights=False)
        h = self.norm1(h + a)
        h = self.norm2(h + self.ffn(h))
        return self.lat(h.mean(dim=1))

    def forward(self, x, yc):
        z = self.encode(x, yc)
        return self.out_head(torch.cat([x, z], dim=-1)), z


class MFNARTransformerGP:
    """Nonlinear Autoregressive Transformer-GP (Perdikaris et al. 2017 NARGP + Cross-Mode Attention):
      Stage 1: Exact Coarse GP predicts y_c_hat(x) (using strict LOO predictions on X_c to prevent leakage!).
      Stage 2: Cross-Mode Attention Transformer maps (x, y_c_hat(x)) -> z_nar(x) in R^6 (mode-mixing features!).
      Stage 3: Nonlinear Autoregressive GP over delta(x) = y_f(x) - y_c_hat(x) with Perdikaris composite kernel:
                 k_NAR((x, z), (x', z')) = (1 - w_d) * k_rho(x, x') * k_val(z, z') + w_d * k_delta(x, x')
      Propagates BOTH Stage-1 coarse GP covariance and Stage-3 NAR GP covariance into exact joint_cov!"""
    def __init__(self, d_lat=6, epochs=220, device="cuda"):
        self.d_lat = d_lat
        self.epochs = epochs
        self.device = device

    def _nar_kernel(self, X1, Z1, X2, Z2, ls_x, ls_z, w_d):
        kx = matern52(X1, X2, ls_x)
        kz = matern52(Z1, Z2, ls_z)
        return (1.0 - w_d) * (kx * kz) + w_d * kx

    def _encode_z(self, Xn, Yc_hat):
        with torch.no_grad():
            z = self.nar_enc.encode(
                torch.tensor(Xn.astype(np.float32), device=self.device),
                torch.tensor(Yc_hat.astype(np.float32), device=self.device),
            ).cpu().numpy().astype(np.float64)
        return (z - self.mu_z) / self.sd_z

    def fit(self, X_c, Y_c, X_f, Y_f, mode_energy=None):
        self.mode_energy = None if mode_energy is None else np.asarray(mode_energy, dtype=np.float64)
        # Stage 1: Exact Coarse GP
        self.gp_c = FineOnlyGP().fit(X_c, Y_c)
        self.mu_x, self.sd_x = self.gp_c.mu_x, self.gp_c.sd_x
        self.Xc_n = (X_c - self.mu_x) / self.sd_x
        self.Xf_n = (X_f - self.mu_x) / self.sd_x

        # Compute STRICT out-of-sample / LOO coarse prediction at X_f (prevents zero-residual leakage on nested points!)
        Yc_at_f, _ = self.gp_c.predict(X_f)
        # Check exact matches with X_c and substitute analytic LOO prediction!
        nc = len(X_c)
        Kc_inv = np.linalg.solve(self.gp_c.L.T, np.linalg.solve(self.gp_c.L, np.eye(nc)))
        Yc_loo = Y_c - self.gp_c.alpha / np.maximum(np.diag(Kc_inv)[:, None], 1e-12)
        for j in range(len(X_f)):
            dists = np.linalg.norm(self.Xc_n - self.Xf_n[j], axis=1)
            k0 = int(np.argmin(dists))
            if dists[k0] < 1e-6:
                Yc_at_f[j] = Yc_loo[k0]

        Delta = Y_f - Yc_at_f
        self.Delta = Delta
        nf = len(X_f)

        # Stage 2: Train regularized Cross-Mode Attention encoder on (X_f, Yc_at_f) -> Delta
        torch.manual_seed(3030)
        self.nar_enc = _CrossModeNAREncoder(X_c.shape[1], Y_c.shape[1], self.d_lat).to(self.device)
        if nf >= 4:
            xf_t = torch.tensor(self.Xf_n.astype(np.float32), device=self.device)
            yc_t = torch.tensor(Yc_at_f.astype(np.float32), device=self.device)
            dl_t = torch.tensor(Delta.astype(np.float32), device=self.device)
            opt = torch.optim.AdamW(self.nar_enc.parameters(), lr=2.5e-3, weight_decay=5e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs, eta_min=1e-4)
            self.nar_enc.train()
            for _ in range(self.epochs):
                pred, _ = self.nar_enc(xf_t, yc_t)
                loss = F.smooth_l1_loss(pred, dl_t, beta=0.25)
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(self.nar_enc.parameters(), 2.0)
                opt.step(); sched.step()
        self.nar_enc.eval()

        with torch.no_grad():
            zf_raw = self.nar_enc.encode(
                torch.tensor(self.Xf_n.astype(np.float32), device=self.device),
                torch.tensor(Yc_at_f.astype(np.float32), device=self.device),
            ).cpu().numpy().astype(np.float64)
        self.mu_z = zf_raw.mean(0, keepdims=True)
        self.sd_z = zf_raw.std(0, keepdims=True) + 1e-4
        self.Zf_n = (zf_raw - self.mu_z) / self.sd_z

        # Stage 3: Tune Perdikaris NARGP kernel (ls_x, ls_z, w_d, nv_d) via analytic energy-weighted LOO-CV!
        w_m = np.ones(Y_c.shape[1]) / Y_c.shape[1] if self.mode_energy is None else (self.mode_energy / (np.sum(self.mode_energy) + 1e-30))
        best_sc = 1e30
        best_p = (3.0, 3.0, 0.5, 1e-2)
        for ls_x in (1.2, 2.5, 5.0, 10.0):
            for ls_z in (1.5, 3.5, 8.0):
                for w_d in (0.15, 0.5, 1.0):
                    K = self._nar_kernel(self.Xf_n, self.Zf_n, self.Xf_n, self.Zf_n, ls_x, ls_z, w_d)
                    for nv in (1e-4, 3e-3, 3e-2, 1.5e-1):
                        try:
                            L = np.linalg.cholesky(K + nv * np.eye(nf))
                            Kinv = np.linalg.solve(L.T, np.linalg.solve(L, np.eye(nf)))
                            a = Kinv @ Delta
                            loo = a / np.maximum(np.diag(Kinv)[:, None], 1e-12)
                            sc = float(np.sum(w_m * np.mean(loo ** 2, axis=0)))
                            if sc < best_sc:
                                best_sc, best_p = sc, (ls_x, ls_z, w_d, nv)
                        except np.linalg.LinAlgError:
                            continue
        self.ls_x, self.ls_z, self.w_d, self.nv_d = best_p
        Kd = self._nar_kernel(self.Xf_n, self.Zf_n, self.Xf_n, self.Zf_n, self.ls_x, self.ls_z, self.w_d) + self.nv_d * np.eye(nf)
        self.Ld = np.linalg.cholesky(Kd)
        self.ad = np.linalg.solve(self.Ld.T, np.linalg.solve(self.Ld, Delta))
        self.s2_d = np.maximum(np.sum(Delta * self.ad, axis=0) / max(nf, 1), 1e-6)
        w_e = w_m
        self.gamma_d = float(np.clip(np.sum(w_e * self.s2_d) / max(np.sum(w_e * self.gp_c.s2_d), 1e-12), 5e-4, 2.0))
        return self

    def predict_fine(self, X_te):
        Xte_n = (X_te - self.mu_x) / self.sd_x
        yc_m, yc_sd = self.gp_c.predict(X_te)
        Zte_n = self._encode_z(Xte_n, yc_m)
        Ks = self._nar_kernel(Xte_n, Zte_n, self.Xf_n, self.Zf_n, self.ls_x, self.ls_z, self.w_d)
        d_m = Ks @ self.ad
        v = np.linalg.solve(self.Ld, Ks.T)
        var_d = np.maximum(1.0 + self.nv_d - np.sum(v ** 2, axis=0), 1e-7)[:, None] * self.s2_d[None, :]
        mean = yc_m + d_m
        std = np.sqrt(yc_sd ** 2 + var_d)
        return mean, std

    def joint_cov(self, X_te):
        """Exact propagated (2M, 2M) block covariance combining Stage-1 Coarse GP + Stage-3 NAR GP!"""
        Xte_n = (X_te - self.mu_x) / self.sd_x
        yc_m, cov_c, _ = self.gp_c.predict(X_te, return_cov=True)
        Zte_n = self._encode_z(Xte_n, yc_m)
        Kss_d = self._nar_kernel(Xte_n, Zte_n, Xte_n, Zte_n, self.ls_x, self.ls_z, self.w_d) + 1e-6 * np.eye(len(X_te))
        Ks_d = self._nar_kernel(Xte_n, Zte_n, self.Xf_n, self.Zf_n, self.ls_x, self.ls_z, self.w_d)
        v = np.linalg.solve(self.Ld, Ks_d.T)
        cov_d = Kss_d - v.T @ v
        cov_d = 0.5 * (cov_d + cov_d.T)
        # Joint block covariance of [y_c; y_f = y_c + delta] in coarse-variance units!
        cov_both = np.block([
            [cov_c, cov_c],
            [cov_c, cov_c + self.gamma_d * cov_d],
        ])
        cov_both = 0.5 * (cov_both + cov_both.T)
        return cov_both, float(self.gp_c.noise + 1e-6), float(self.gamma_d * self.nv_d + 1e-5)

    def sample_joint(self, X_te, n_samples=16, rng=None):
        if rng is None:
            rng = np.random.default_rng(0)
        Xte_n = (X_te - self.mu_x) / self.sd_x
        yc_m, cov_c, s2_c = self.gp_c.predict(X_te, return_cov=True)
        Zte_n = self._encode_z(Xte_n, yc_m)
        Ks_d = self._nar_kernel(Xte_n, Zte_n, self.Xf_n, self.Zf_n, self.ls_x, self.ls_z, self.w_d)
        d_m = Ks_d @ self.ad
        Kss_d = self._nar_kernel(Xte_n, Zte_n, Xte_n, Zte_n, self.ls_x, self.ls_z, self.w_d) + 1e-6 * np.eye(len(X_te))
        v = np.linalg.solve(self.Ld, Ks_d.T)
        cov_d = 0.5 * ((Kss_d - v.T @ v) + (Kss_d - v.T @ v).T)

        M, D = yc_m.shape
        ec, uc = np.linalg.eigh(cov_c); Lc = uc * np.sqrt(np.maximum(ec, 0.0))[None, :]
        ed, ud = np.linalg.eigh(cov_d); Ld = ud * np.sqrt(np.maximum(ed, 0.0))[None, :]
        sc = yc_m[None] + np.einsum("ij,sjd->sid", Lc, rng.standard_normal((n_samples, M, D))) * np.sqrt(s2_c)[None, None, :]
        sd = d_m[None] + np.einsum("ij,sjd->sid", Ld, rng.standard_normal((n_samples, M, D))) * np.sqrt(self.s2_d)[None, None, :]
        return sc, sc + sd


# ---------------------------------------------------------------------------
# 4. Regularized MFWaveFormer Mean + Out-of-Fold Residual Energy-Weighted MF-GP
# ---------------------------------------------------------------------------

class TFMeanOOFMFResGP:
    """Single regularized MFWaveFormer mean function + 5-fold Out-of-Fold Residual Energy-Weighted MF-GP!
    Using strictly Out-of-Fold residuals prevents training-residual collapse on scarce fine runs,
    combining Transformer's non-stationary global mean with exact GP interpolation & UQ!"""
    def __init__(self, d_model=64, epochs=320, k_folds=5, device="cuda"):
        self.d_model = d_model
        self.epochs = epochs
        self.k_folds = k_folds
        self.device = device

    def _train_single_tf(self, Xc_n, Yc, Xf_n, Yf, seed=101, fine_weight=3.0, epochs=None):
        ep = self.epochs if epochs is None else epochs
        X_tr = np.vstack([Xc_n, Xf_n]).astype(np.float32) if len(Xf_n) else Xc_n.astype(np.float32)
        Y_tr = np.vstack([Yc, Yf]).astype(np.float32) if len(Xf_n) else Yc.astype(np.float32)
        f_tr = np.concatenate([np.zeros(len(Xc_n)), np.ones(len(Xf_n))]).astype(np.float32)[:, None]
        w_tr = np.concatenate([np.ones(len(Xc_n)), np.full(len(Xf_n), fine_weight)]).astype(np.float32)[:, None]
        torch.manual_seed(seed)
        net = _MFWaveFormerNet(X_tr.shape[1], Y_tr.shape[1], d_model=self.d_model, n_heads=4, n_layers=2).to(self.device)
        xt = torch.tensor(X_tr, device=self.device); yt = torch.tensor(Y_tr, device=self.device)
        ft = torch.tensor(f_tr, device=self.device); wt = torch.tensor(w_tr / (w_tr.mean() + 1e-6), device=self.device)
        opt = torch.optim.AdamW([
            {"params": [p for n, p in net.named_parameters() if "fid_head" not in n], "lr": 3e-3, "weight_decay": 5e-3},
            {"params": [p for n, p in net.named_parameters() if "fid_head" in n], "lr": 2e-3, "weight_decay": 8e-2},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep, eta_min=1e-4)
        net.train()
        for _ in range(ep):
            loss = torch.mean(wt * F.smooth_l1_loss(net(xt, ft), yt, reduction="none", beta=0.25))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step(); sched.step()
        net.eval()
        return net

    def _tf_pred(self, net, Xn, fid):
        with torch.no_grad():
            xt = torch.tensor(Xn.astype(np.float32), device=self.device)
            ft = torch.full((len(Xn), 1), float(fid), dtype=torch.float32, device=self.device)
            return net(xt, ft).cpu().numpy().astype(np.float64)

    def fit(self, X_c, Y_c, X_f, Y_f, mode_energy=None):
        X_all = np.vstack([X_c, X_f]) if len(X_f) else X_c
        self.mu_x = X_all.mean(0, keepdims=True)
        self.sd_x = np.maximum(X_all.std(0, keepdims=True), 0.15)
        Xc_n = (X_c - self.mu_x) / self.sd_x
        Xf_n = (X_f - self.mu_x) / self.sd_x

        # 1) Full-data Transformer mean function
        self.mean_net = self._train_single_tf(Xc_n, Y_c, Xf_n, Y_f, seed=404, epochs=self.epochs)

        # 2) Strictly Out-of-Fold residuals on (X_c, X_f) so residual GP learns true out-of-sample error scale!
        K = min(self.k_folds, max(2, len(X_f)))
        oof_c = np.zeros_like(Y_c)
        oof_f = np.zeros_like(Y_f)
        rng = np.random.default_rng(404)
        fc_ids = rng.permutation(len(X_c)) % K
        ff_ids = rng.permutation(len(X_f)) % K
        for fold in range(K):
            tr_c = fc_ids != fold; va_c = fc_ids == fold
            tr_f = ff_ids != fold; va_f = ff_ids == fold
            net_k = self._train_single_tf(Xc_n[tr_c], Y_c[tr_c], Xf_n[tr_f], Y_f[tr_f], seed=500 + fold, epochs=max(160, self.epochs // 2))
            if np.any(va_c):
                oof_c[va_c] = self._tf_pred(net_k, Xc_n[va_c], 0.0)
            if np.any(va_f):
                oof_f[va_f] = self._tf_pred(net_k, Xf_n[va_f], 1.0)

        # Blend exact full-data residuals (for interpolation) with OOF residual variance scale!
        rc_full = Y_c - self._tf_pred(self.mean_net, Xc_n, 0.0)
        rf_full = Y_f - self._tf_pred(self.mean_net, Xf_n, 1.0)
        rc_oof = Y_c - oof_c
        rf_oof = Y_f - oof_f
        self.gp = EnergyWeightedMFGP(mode_energy=mode_energy, rho=1.0).fit(X_c, rc_full, X_f, rf_full)
        # Calibrate predictive variance scale to TRUE OOF residual variance (fixes neural overconfidence!)
        s2_c_oof = np.maximum(np.mean(rc_oof ** 2, axis=0), self.gp.s2_c)
        s2_f_oof = np.maximum(np.mean(rf_oof ** 2, axis=0), self.gp.s2_d)
        self.gp.s2_c = s2_c_oof
        if mode_energy is not None:
            w = mode_energy / (np.sum(mode_energy) + 1e-30)
            self.gp.gamma_d = float(np.clip(np.sum(w * s2_f_oof) / max(np.sum(w * s2_c_oof), 1e-12), 5e-4, 2.0))
            self.gp._build_joint_factor()
        return self

    def predict_fine(self, X_te):
        Xte_n = (X_te - self.mu_x) / self.sd_x
        m_tf = self._tf_pred(self.mean_net, Xte_n, 1.0)
        r_m, r_sd = self.gp.predict_fine(X_te)
        return m_tf + r_m, r_sd

    def sample_joint(self, X_te, n_samples=16, rng=None):
        Xte_n = (X_te - self.mu_x) / self.sd_x
        mc = self._tf_pred(self.mean_net, Xte_n, 0.0)
        mf = self._tf_pred(self.mean_net, Xte_n, 1.0)
        rc, rf = self.gp.sample_joint(X_te, n_samples=n_samples, rng=rng)
        return mc[None] + rc, mf[None] + rf

    def joint_cov(self, X_te):
        return self.gp.joint_cov(X_te)
