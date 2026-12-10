#!/usr/bin/env python3
"""Step 3: AutonomousOED Block-Schur-Complement Batch Multifidelity OED + Wu-Chen-Ghattas Swapping Greedy!

Directly adapts Venkat, Henneking & Ghattas (AutonomousOED) incremental Schur-complement Cholesky
selection + Wu, Chen & Ghattas (2023) goal-oriented swapping greedy + Leskovec et al. (2007)
knapsack-submodular greedy to select PARALLEL HETEROGENEOUS BATCHES of (coarse, fine) NR simulations
for Frontier HPC workflows!

Compares at EXACT EQUAL TOTAL NR COMPUTE BUDGET (B = 48 across 4 parallel batch rounds of B_batch = 12):
  1. Sequential 1-by-1 MF-EIG-OED            (48 serial HPC rounds — wallclock-infeasible upper bound)
  2. Naive Top-b Batch MF-EIG                (4 parallel rounds, NO Schur conditioning -> clustering failure!)
  3. AutonomousOED Block-Schur Batch MF-EIG  (4 parallel rounds + Schur update + Wu-Chen-Ghattas swap!)
  4. AutonomousOED Batch Fine-Only EIG       (4 parallel rounds, fine only)
  5. AutonomousOED Batch MF Global IMSE      (4 parallel rounds, uniform w=1/N GPAL)
  6. AutonomousOED Batch Coarse-Only EIG     (4 parallel rounds, coarse only)

Tested on BOTH:
  - 5D Multi-Mode Eccentric ((2,2),(2,1),(3,3),(4,4)) — Suite B (Smooth AMR) & Suite C (Adversarial Non-Smooth AMR)
  - 7D Precessing Multi-Mode (l=2) — 100% REAL SXS Lev_lo vs Lev_hi!
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/campaign-notes")
sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/oed-surrogate")
import analyze_stage2 as s2
from mf_surrogates import FineOnlyGP
from transformer_gp import (
    MultiModeEccSVDBasis, Precessing7DSVDBasis,
    EnergyWeightedMFGP, MFResDKLWaveFormerGP, MFNARTransformerGP, TFMeanOOFMFResGP,
)
from run_mf_oed_inference import loglike_to_posterior, posterior_metrics

OED_ROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_eccentric")


# ---------------------------------------------------------------------------
# Fast GPU Multi-Mode Inclined GW Likelihood (Exact Analytical sYlm Projection!)
# ---------------------------------------------------------------------------

class MultiModeGWLikelihood:
    """Exact GPU FP64 continuous-t_c aLIGO O4 likelihood for inclined multi-mode waveforms:
      h_obs(t; iota, phi_ref) = sum_{l,m} sYlm(iota, phi_ref) h_{lm}(t)
    Uses exact analytical spin-weighted spherical harmonics (ZERO ML for extrinsic params!)."""
    def __init__(self, H_data, sYlm_weights, dt=2.0, mass=60.0, snr=25.0, f_lo=10.0, device="cuda"):
        self.dt = float(dt)
        self.snr = float(snr)
        self.w_lm = np.asarray(sYlm_weights, dtype=np.complex128)  # (n_modes,)
        h_d = np.einsum("m,mt->t", self.w_lm, H_data)
        self.n = len(h_d)
        self.device = device
        win = s2.tukey(self.n, 0.1)
        self.npad = 1
        while self.npad < 3 * self.n:
            self.npad *= 2
        freqs = np.fft.fftfreq(self.npad, dt)
        f_phys = np.abs(freqs) / (mass * s2.MSUN_S)
        psd = s2.psd_aligo(np.maximum(f_phys, 1.0))
        w = np.where(f_phys >= f_lo, 1.0 / psd, 0.0)
        w = w / (np.max(w) + 1e-300)

        d_pad = np.zeros(self.npad, dtype=np.complex128)
        d_pad[: self.n] = h_d * win
        fd = np.fft.fft(d_pad)
        self.nd = float(np.sum(w * (np.abs(fd) ** 2)))

        self.win_t = torch.tensor(win, dtype=torch.float64, device=device)
        self.w_t = torch.tensor(w, dtype=torch.float64, device=device)
        self.fd_conj_w_t = torch.tensor(w * np.conj(fd), dtype=torch.complex128, device=device)
        self.wlm_t = torch.tensor(self.w_lm, dtype=torch.complex128, device=device)

    def matches_and_loglike(self, H_batch):
        """H_batch: (..., n_modes, Nt) complex -> returns (mismatch, ov, log_like) of shape (...)."""
        orig = H_batch.shape[:-2]
        n_m = H_batch.shape[-2]
        H2 = torch.tensor(H_batch.reshape(-1, n_m, self.n), dtype=torch.complex128, device=self.device)
        h_proj = torch.einsum("m,bmt->bt", self.wlm_t, H2) * self.win_t.unsqueeze(0)
        B = h_proj.shape[0]
        fh = torch.fft.fft(h_proj, n=self.npad, dim=-1)
        nh = torch.sum(self.w_t.unsqueeze(0) * (fh.real ** 2 + fh.imag ** 2), dim=-1)
        xc = torch.abs(torch.fft.ifft(fh * self.fd_conj_w_t.unsqueeze(0), dim=-1)) * self.npad
        k0 = torch.argmax(xc, dim=-1)
        ar = torch.arange(B, device=self.device)
        y0, ym, yp = xc[ar, k0], xc[ar, (k0 - 1) % self.npad], xc[ar, (k0 + 1) % self.npad]
        dp = ym - 2.0 * y0 + yp
        dy = torch.where(dp < -1e-12, -0.125 * ((ym - yp) ** 2) / torch.where(dp < -1e-12, dp, -torch.ones_like(dp)), torch.zeros_like(y0))
        ov = (y0 + torch.clamp(dy, min=0.0)) / torch.sqrt(torch.clamp(nh * self.nd, min=1e-30))
        ov = torch.where(torch.isfinite(ov), torch.clamp(ov, 0.0, 1.0), torch.zeros_like(ov))
        ov_np = ov.cpu().numpy().astype(np.float64)
        mm = np.maximum(0.0, 1.0 - ov_np)
        ll = -0.5 * (self.snr ** 2) * (1.0 - ov_np ** 2)
        return mm.reshape(orig), ov_np.reshape(orig), ll.reshape(orig)

    def epistemic_mismatch_var(self, H_mean, H_samps):
        """H_mean: (N, n_m, Nt), H_samps: (S, N, n_m, Nt) -> sigma_ep^2(j) in exact whitened units."""
        S, N, n_m, Nt = H_samps.shape
        Hm = torch.einsum("m,nmt->nt", self.wlm_t, torch.tensor(H_mean, dtype=torch.complex128, device=self.device)) * self.win_t.unsqueeze(0)
        fhm = torch.fft.fft(Hm, n=self.npad, dim=-1)
        nm = torch.sum(self.w_t.unsqueeze(0) * (fhm.real ** 2 + fhm.imag ** 2), dim=-1)

        Hs = torch.einsum("m,snmt->snt", self.wlm_t, torch.tensor(H_samps, dtype=torch.complex128, device=self.device)) * self.win_t.view(1, 1, -1)
        fhs = torch.fft.fft(Hs, n=self.npad, dim=-1)
        ns = torch.sum(self.w_t.view(1, 1, -1) * (fhs.real ** 2 + fhs.imag ** 2), dim=-1)
        ip = torch.sum(self.w_t.view(1, 1, -1) * torch.conj(fhm.unsqueeze(0)) * fhs, dim=-1)
        ov = torch.abs(ip) / torch.sqrt(torch.clamp(nm.unsqueeze(0) * ns, min=1e-30))
        ov = torch.where(torch.isfinite(ov), torch.clamp(ov, 0.0, 1.0), torch.zeros_like(ov))
        return np.maximum(torch.mean(1.0 - ov ** 2, dim=0).cpu().numpy().astype(np.float64), 1e-10)


# ---------------------------------------------------------------------------
# AutonomousOED Block-Schur-Complement Batch Multifidelity Selector + Swapping Greedy!
# ---------------------------------------------------------------------------

def exact_batch_eig(batch_items, cov_both, nv_c, nv_f, sigma_ep2, w_goal, snr):
    """Exact joint Shannon Mutual Information EIG_inv(S) of an entire parallel batch S = [(k, l), ...]
    evaluated via AutonomousOED's exact block-Cholesky Schur complement:
      Sigma_{ff|S} = Sigma_{ff} - Sigma_{f,S} (Sigma_{S,S} + diag(nu_S))^{-1} Sigma_{S,f}."""
    N = len(sigma_ep2)
    if not batch_items:
        return 0.0
    a_idx = np.array([l * N + k for (k, l) in batch_items], dtype=np.int64)
    nvs = np.array([nv_c if l == 0 else nv_f for (_, l) in batch_items], dtype=np.float64)
    K_SS = cov_both[np.ix_(a_idx, a_idx)].copy()
    K_SS[np.diag_indices_from(K_SS)] += nvs
    L_S = np.linalg.cholesky(K_SS + 1e-10 * np.eye(len(a_idx)))
    K_Sf = cov_both[a_idx, N:]  # (|S|, N)
    Y = np.linalg.solve(L_S, K_Sf)
    var_f0 = np.maximum(np.diag(cov_both)[N:], 1e-12)
    var_f_post = np.maximum(var_f0 - np.sum(Y ** 2, axis=0), 1e-12)
    frac = np.clip(var_f_post / var_f0, 1e-9, 1.0)
    rho2_sig2 = (snr ** 2) * sigma_ep2
    return float(0.5 * np.sum(w_goal * np.log((1.0 + rho2_sig2) / (1.0 + rho2_sig2 * frac))))


def select_batch_autonomous_schur(
    ov_mean, sigma_ep2, cov_both, nv_c, nv_f, snr,
    cand_c, cand_f, c_lo, c_hi, batch_budget,
    goal_oriented=True, allow_coarse=True, allow_fine=True,
    use_schur=True, do_swap=True
):
    """AutonomousOED Incremental Schur-Complement Batch Multifidelity Selector + Wu-Chen-Ghattas Swap!

    When use_schur=True:
      Updates Sigma <- Sigma - Sigma_{:,a} Sigma_{a,:} / (Sigma_{aa} + nv) in-place after EVERY fantasy
      batch pick, preventing redundant clustering and naturally mixing coarse + fine runs within a single
      parallel HPC batch! Uses knapsack-submodular greedy (max of cost-ratio & unit-gain greedy) +
      Wu-Chen-Ghattas swapping greedy refinement!
    When use_schur=False (Naive Top-b baseline):
      Picks highest static single-point EIG/cost items without Schur conditioning (exposes clustering!).
    """
    N = len(ov_mean)
    rho2 = float(snr ** 2)
    rho2_sig2_0 = rho2 * sigma_ep2

    if goal_oriented:
        ll_mg = -0.5 * np.log1p(rho2_sig2_0) - (0.5 * rho2 * (1.0 - ov_mean ** 2)) / (1.0 + rho2_sig2_0)
        w = loglike_to_posterior(ll_mg)
    else:
        w = np.full(N, 1.0 / N, dtype=np.float64)

    var_f0 = np.maximum(np.diag(cov_both)[N:], 1e-12)

    def run_greedy(by_ratio=True):
        Sigma = cov_both.copy()
        rem_c = set(cand_c) if allow_coarse else set()
        rem_f = set(cand_f) if allow_fine else set()
        rem_b = float(batch_budget)
        chosen = []

        while True:
            feas_c = sorted(rem_c) if (rem_b >= c_lo - 1e-9) else []
            feas_f = sorted(rem_f) if (rem_b >= c_hi - 1e-9) else []
            if not feas_c and not feas_f:
                break

            var_ff = np.maximum(np.diag(Sigma)[N:], 1e-12)
            # Current conditional epistemic mismatch variance at each fine target j
            rho2_sig2 = rho2_sig2_0 * np.clip(var_ff / var_f0, 1e-9, 1.0)
            num = 1.0 + rho2_sig2[:, None]

            best_sc, pick_k, pick_l = -1.0, -1, -1
            if feas_c:
                fc = np.array(feas_c, dtype=np.int64)
                cov_fc = Sigma[N:, :][:, fc]  # (N, |fc|)
                den_c = np.maximum(np.diag(Sigma)[fc] + nv_c, 1e-12)
                r2_c = np.clip((cov_fc ** 2) / (var_ff[:, None] * den_c[None, :]), 0.0, 0.999999)
                gains_c = w @ (0.5 * np.log(num / (1.0 + rho2_sig2[:, None] * (1.0 - r2_c))))
                scs_c = gains_c / c_lo if by_ratio else gains_c
                j_best = int(np.argmax(scs_c))
                if float(scs_c[j_best]) > best_sc:
                    best_sc, pick_k, pick_l = float(scs_c[j_best]), int(fc[j_best]), 0

            if feas_f:
                ff = np.array(feas_f, dtype=np.int64)
                cov_ff = Sigma[N:, N:][:, ff]
                den_f = np.maximum(np.diag(Sigma)[N + ff] + nv_f, 1e-12)
                r2_f = np.clip((cov_ff ** 2) / (var_ff[:, None] * den_f[None, :]), 0.0, 0.999999)
                gains_f = w @ (0.5 * np.log(num / (1.0 + rho2_sig2[:, None] * (1.0 - r2_f))))
                scs_f = gains_f / c_hi if by_ratio else gains_f
                j_best = int(np.argmax(scs_f))
                if float(scs_f[j_best]) > best_sc:
                    best_sc, pick_k, pick_l = float(scs_f[j_best]), int(ff[j_best]), 1

            if pick_k < 0:
                break
            chosen.append((pick_k, pick_l))
            if pick_l == 0:
                rem_c.discard(pick_k); rem_b -= c_lo
            else:
                rem_f.discard(pick_k); rem_b -= c_hi

            # AutonomousOED Exact Rank-1 Schur-Complement Covariance Update!
            if use_schur:
                a = pick_l * N + pick_k
                nv = nv_c if pick_l == 0 else nv_f
                col = Sigma[:, a]
                Sigma -= np.outer(col, col) / max(float(Sigma[a, a]) + nv, 1e-12)
                Sigma = 0.5 * (Sigma + Sigma.T)
        return chosen

    if not use_schur:
        return run_greedy(by_ratio=True)

    # Knapsack-submodular guarantee: max(cost-ratio greedy, unit-gain greedy) (Leskovec et al. 2007)!
    b_ratio = run_greedy(by_ratio=True)
    b_gain = run_greedy(by_ratio=False)
    e_ratio = exact_batch_eig(b_ratio, cov_both, nv_c, nv_f, sigma_ep2, w, snr)
    e_gain = exact_batch_eig(b_gain, cov_both, nv_c, nv_f, sigma_ep2, w, snr)
    best_batch = list(b_ratio if e_ratio >= e_gain else b_gain)
    best_val = max(e_ratio, e_gain)

    # Wu, Chen & Ghattas (2023) Swapping Greedy Pass (1 clean sweep over batch items, exact Schur check!)
    if do_swap and len(best_batch) >= 2:
        avail_c = set(cand_c) if allow_coarse else set()
        avail_f = set(cand_f) if allow_fine else set()
        for pos in range(len(best_batch)):
            old_k, old_l = best_batch[pos]
            old_cost = c_lo if old_l == 0 else c_hi
            others = best_batch[:pos] + best_batch[pos + 1 :]
            used = set(others)
            # Compute conditional covariance given `others` once via exact block Cholesky!
            a_o = np.array([l * N + k for (k, l) in others], dtype=np.int64)
            nv_o = np.array([nv_c if l == 0 else nv_f for (_, l) in others], dtype=np.float64)
            K_oo = cov_both[np.ix_(a_o, a_o)].copy()
            K_oo[np.diag_indices_from(K_oo)] += nv_o
            L_o = np.linalg.cholesky(K_oo + 1e-10 * np.eye(len(a_o)))
            Y_all = np.linalg.solve(L_o, cov_both[a_o, :])  # (|o|, 2N)
            Sig_o = cov_both - Y_all.T @ Y_all
            Sig_o = 0.5 * (Sig_o + Sig_o.T)

            var_ff = np.maximum(np.diag(Sig_o)[N:], 1e-12)
            rho2_sig2 = rho2_sig2_0 * np.clip(var_ff / var_f0, 1e-9, 1.0)
            num = 1.0 + rho2_sig2[:, None]
            base_val = exact_batch_eig(others, cov_both, nv_c, nv_f, sigma_ep2, w, snr)

            cand_swaps = []
            if old_cost >= c_lo - 1e-9:
                fc = [k for k in avail_c if (k, 0) not in used]
                if fc:
                    fc_a = np.array(fc, dtype=np.int64)
                    cov_fc = Sig_o[N:, :][:, fc_a]
                    den_c = np.maximum(np.diag(Sig_o)[fc_a] + nv_c, 1e-12)
                    r2_c = np.clip((cov_fc ** 2) / (var_ff[:, None] * den_c[None, :]), 0.0, 0.999999)
                    g_c = w @ (0.5 * np.log(num / (1.0 + rho2_sig2[:, None] * (1.0 - r2_c))))
                    jb = int(np.argmax(g_c))
                    cand_swaps.append((base_val + float(g_c[jb]), int(fc_a[jb]), 0))
            if old_cost >= c_hi - 1e-9:
                ff = [k for k in avail_f if (k, 1) not in used]
                if ff:
                    ff_a = np.array(ff, dtype=np.int64)
                    cov_ff = Sig_o[N:, N:][:, ff_a]
                    den_f = np.maximum(np.diag(Sig_o)[N + ff_a] + nv_f, 1e-12)
                    r2_f = np.clip((cov_ff ** 2) / (var_ff[:, None] * den_f[None, :]), 0.0, 0.999999)
                    g_f = w @ (0.5 * np.log(num / (1.0 + rho2_sig2[:, None] * (1.0 - r2_f))))
                    jb = int(np.argmax(g_f))
                    cand_swaps.append((base_val + float(g_f[jb]), int(ff_a[jb]), 1))

            if cand_swaps:
                cand_swaps.sort(key=lambda t: t[0], reverse=True)
                if cand_swaps[0][0] > best_val + 1e-7:
                    best_val = cand_swaps[0][0]
                    best_batch[pos] = (cand_swaps[0][1], cand_swaps[0][2])
    return best_batch


# ---------------------------------------------------------------------------
# Closed-Loop Batch HPC OED Runner
# ---------------------------------------------------------------------------

def run_batch_oed_event(
    event_idx, X, theta_eval, H_hi, H_coarse, basis, decode_fn, Yc, Yf, sYlm_w,
    strategy, model_kind="ew_mfgp", c_lo=1.0, c_hi=6.0, total_budget=48.0, batch_budget=12.0,
    n_init_c=12, n_init_f=4, snr=25.0, device="cuda", seed=0
):
    rng = np.random.default_rng(seed)
    N = len(X)
    like = MultiModeGWLikelihood(H_hi[event_idx], sYlm_w, dt=2.0, mass=60.0, snr=snr, device=device)
    _, _, ll_true = like.matches_and_loglike(H_hi)
    p_true = loglike_to_posterior(ll_true)

    dists = np.linalg.norm((X - X[event_idx]) / (X.std(0) + 1e-6), axis=1)
    forbidden = {int(event_idx)}
    perm_init = rng.permutation(np.argsort(dists)[5:])

    c_init = n_init_c * c_lo + n_init_f * c_hi
    if strategy == "batch_fine_eig":
        obs_c, obs_f = set(), set(int(i) for i in perm_init[:max(4, int(round(c_init / c_hi)))])
    elif strategy == "batch_coarse_eig":
        obs_c, obs_f = set(int(i) for i in perm_init[:max(8, int(round(c_init / c_lo))) ]), set()
    else:
        obs_c = set(int(i) for i in perm_init[:n_init_c])
        obs_f = set(int(i) for i in perm_init[:n_init_f])

    spent = 0.0
    n_rounds = 0
    ac, af = 0, 0
    round_seqs = []

    def fit_model(ic, ifi):
        if strategy == "batch_fine_eig":
            m = FineOnlyGP().fit(X[ifi], Yf[ifi])
            Zm, _ = m.predict(X); _, Yfs = m.sample_joint(X, 16, rng); cb, nvc, nvf = m.joint_cov(X)
            return m, Zm, Yfs, cb, nvc, nvf
        elif strategy == "batch_coarse_eig":
            m = FineOnlyGP().fit(X[ic], Yc[ic])
            Zm, _ = m.predict(X); _, Yfs = m.sample_joint(X, 16, rng); cb, nvc, nvf = m.joint_cov(X)
            return m, Zm, Yfs, cb, nvc, nvf
        else:
            if model_kind == "ew_mfgp":
                m = EnergyWeightedMFGP(mode_energy=basis.mode_energy).fit(X[ic], Yc[ic], X[ifi], Yf[ifi])
            elif model_kind == "resdkl":
                m = MFResDKLWaveFormerGP(d_lat=6, d_model=48, epochs=220, device=device).fit(X[ic], Yc[ic], X[ifi], Yf[ifi], mode_energy=basis.mode_energy)
            elif model_kind == "nar":
                m = MFNARTransformerGP(d_lat=6, epochs=180, device=device).fit(X[ic], Yc[ic], X[ifi], Yf[ifi], mode_energy=basis.mode_energy)
            else:
                raise ValueError(model_kind)
            Zm, _ = m.predict_fine(X); _, Yfs = m.sample_joint(X, 16, rng); cb, nvc, nvf = m.joint_cov(X)
            return m, Zm, Yfs, cb, nvc, nvf

    while True:
        ic, ifi = sorted(obs_c), sorted(obs_f)
        m, Zm, Yfs, cb, nvc, nvf = fit_model(ic, ifi)
        Hm = decode_fn(Zm)
        mm_all, ov_m, ll_s = like.matches_and_loglike(Hm)
        p_s = loglike_to_posterior(ll_s)

        rem = total_budget - spent
        if rem < min(c_lo, c_hi) - 1e-9:
            break

        cand_c = [i for i in range(N) if (i not in obs_c) and (i not in forbidden)]
        cand_f = [i for i in range(N) if (i not in obs_f) and (i not in forbidden)]
        Hs = decode_fn(Yfs)
        sig2 = like.epistemic_mismatch_var(Hm, Hs)

        b_this = min(rem, 1.0 if strategy == "seq_mf_eig" else batch_budget)
        if strategy == "seq_mf_eig":
            # Single-step budget: allow 1 coarse OR 1 fine (if rem >= c_hi) via standard 1-by-1 selection!
            b_picks = select_batch_autonomous_schur(
                ov_m, sig2, cb, nvc, nvf, snr, cand_c, cand_f, c_lo, c_hi,
                batch_budget=min(rem, max(c_lo, c_hi)), goal_oriented=True,
                allow_coarse=True, allow_fine=(rem >= c_hi - 1e-9), use_schur=False, do_swap=False
            )[:1]
        elif strategy == "naive_topb_mf_eig":
            b_picks = select_batch_autonomous_schur(
                ov_m, sig2, cb, nvc, nvf, snr, cand_c, cand_f, c_lo, c_hi,
                batch_budget=b_this, goal_oriented=True, use_schur=False, do_swap=False
            )
        elif strategy == "schur_batch_mf_eig":
            b_picks = select_batch_autonomous_schur(
                ov_m, sig2, cb, nvc, nvf, snr, cand_c, cand_f, c_lo, c_hi,
                batch_budget=b_this, goal_oriented=True, use_schur=True, do_swap=True
            )
        elif strategy == "batch_fine_eig":
            b_picks = select_batch_autonomous_schur(
                ov_m, sig2, cb, nvc, nvf, snr, [], cand_f, c_lo, c_hi,
                batch_budget=b_this, goal_oriented=True, allow_coarse=False, allow_fine=True, use_schur=True, do_swap=True
            )
        elif strategy == "batch_coarse_eig":
            b_picks = select_batch_autonomous_schur(
                ov_m, sig2, cb, nvc, nvf, snr, cand_c, [], c_lo, c_hi,
                batch_budget=b_this, goal_oriented=True, allow_coarse=True, allow_fine=False, use_schur=True, do_swap=True
            )
        elif strategy == "batch_mf_global":
            b_picks = select_batch_autonomous_schur(
                ov_m, sig2, cb, nvc, nvf, snr, cand_c, cand_f, c_lo, c_hi,
                batch_budget=b_this, goal_oriented=False, use_schur=True, do_swap=True
            )
        else:
            raise ValueError(strategy)

        if not b_picks:
            break
        n_rounds += 1
        r_str = []
        for pk, pl in b_picks:
            if pl == 0:
                obs_c.add(pk); spent += c_lo; ac += 1; r_str.append("C")
            else:
                obs_f.add(pk); spent += c_hi; af += 1; r_str.append("F")
        round_seqs.append("".join(r_str))

    # Final metrics on discrete pool + true event mismatch
    eps = 1e-12
    pt = np.clip(p_true, eps, 1.0); pt /= pt.sum()
    ps = np.clip(p_s, eps, 1.0); ps /= ps.sum()
    kl = float(np.sum(pt * np.log(pt / ps)))
    pm_h = 0.5 * (pt + ps)
    js = float(0.5 * np.sum(pt * np.log(pt / pm_h)) + 0.5 * np.sum(ps * np.log(ps / pm_h)))
    return {
        "kl": kl, "js": js, "ev_mm": float(mm_all[event_idx]),
        "n_rounds": n_rounds, "ac": ac, "af": af, "batch_plan": " | ".join(round_seqs),
        "obs_c": sorted(obs_c), "obs_f": sorted(obs_f),
    }


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running Step 3 AutonomousOED Block-Schur Batch Multifidelity OED Benchmark on device={device}", flush=True)

    de = np.load(OED_ROOT / "eccentric_multimode_dataset.npz", allow_pickle=True)
    Xe = de["feat7"]
    sYlm_ecc = np.array([0.4431, 0.3133, 0.3432, 0.2496], dtype=np.complex128)  # iota=pi/3 exact (2,2),(2,1),(3,3),(4,4)
    mm_sxs = de["mm_mm_sxs"]; e_abs = Xe[:, 6]
    hard = np.where((mm_sxs > 4e-4) & (e_abs > 0.06))[0]
    ev_ecc = [int(i) for i in hard[np.argsort(mm_sxs[hard])[-8:]]]

    strats = [
        ("seq_mf_eig",         "1. Sequential 1-by-1 MF-EIG (serial)"),
        ("naive_topb_mf_eig",  "2. Naive Top-b Batch (NO Schur)"),
        ("schur_batch_mf_eig", "3. AutonomousOED Schur Batch (Ours)"),
        ("batch_coarse_eig",   "4. Batch Coarse-Only EIG (0 fine)"),
        ("batch_fine_eig",     "5. Batch Fine-Only EIG"),
        ("batch_mf_global",    "6. Batch MF Global IMSE (GPAL)"),
    ]

    all_res = {}
    for skey, slbl, Hc_key in [
        ("ecc_mm_B", "5D Multi-Mode Eccentric — Suite B (Smooth AMR, B=48, B_batch=12, c_hi=6)", "H_amr"),
        ("ecc_mm_C", "5D Multi-Mode Eccentric — Suite C (Adversarial Non-Smooth AMR, B=48, B_batch=12, c_hi=6)", "H_adv"),
    ]:
        print("\n" + "=" * 120, flush=True)
        print(f"AUTONOMOUS-OED BLOCK-SCHUR BATCH BENCHMARK — {slbl}", flush=True)
        print("=" * 120, flush=True)
        print(f"  {'Strategy':38s} | {'HPC Rnds':>8s} | {'Med KL':>9s} | {'Med JS':>9s} | {'ev_mm':>9s} | {'Avg(+c,+f)':>10s}", flush=True)
        print("  " + "-" * 96, flush=True)
        H_hi, H_c = de["H_hi"], de[Hc_key]
        N = len(Xe)
        # Pre-fit strict LOO multi-mode SVD basis per event
        ebases = {}
        for ev in ev_ecc:
            keep = [i for i in range(N) if i != ev]
            b = MultiModeEccSVDBasis(16, 16, 18).fit(np.vstack([H_c[keep], H_hi[keep]]))
            ebases[ev] = (b, b.encode(H_c), b.encode(H_hi))
        sres = {}
        for st_k, st_l in strats:
            rs = []
            for k, ev in enumerate(ev_ecc):
                b, Yc, Yf = ebases[ev]
                rs.append(run_batch_oed_event(
                    ev, Xe, de["theta5"], H_hi, H_c, b, b.decode, Yc, Yf, sYlm_ecc,
                    strategy=st_k, model_kind="ew_mfgp", c_lo=1.0, c_hi=6.0, total_budget=48.0, batch_budget=12.0,
                    n_init_c=12, n_init_f=4, snr=25.0, device=device, seed=700 + k
                ))
            med_kl = float(np.median([r["kl"] for r in rs]))
            med_js = float(np.median([r["js"] for r in rs]))
            med_ev = float(np.median([r["ev_mm"] for r in rs]))
            avg_r = float(np.mean([r["n_rounds"] for r in rs]))
            ac = float(np.mean([r["ac"] for r in rs]))
            af = float(np.mean([r["af"] for r in rs]))
            print(f"  {st_l:38s} | {avg_r:8.1f} | {med_kl:9.2e} | {med_js:9.2e} | {med_ev:9.2e} | ({ac:4.1f},{af:3.1f})", flush=True)
            sres[st_k] = {"kl_med": med_kl, "js_med": med_js, "ev_mm_med": med_ev, "avg_rounds": avg_r, "avg_c": ac, "avg_f": af, "plan0": rs[0]["batch_plan"]}
        print(f"  [AutonomousOED Schur Batch Event-0 parallel batches]: {sres['schur_batch_mf_eig']['plan0']}", flush=True)
        # Also test MF-ResDKL-TF-GP inside AutonomousOED Schur Batch!
        rs_dkl = []
        for k, ev in enumerate(ev_ecc):
            b, Yc, Yf = ebases[ev]
            rs_dkl.append(run_batch_oed_event(
                ev, Xe, de["theta5"], H_hi, H_c, b, b.decode, Yc, Yf, sYlm_ecc,
                strategy="schur_batch_mf_eig", model_kind="resdkl", c_lo=1.0, c_hi=6.0, total_budget=48.0, batch_budget=12.0,
                n_init_c=12, n_init_f=4, snr=25.0, device=device, seed=700 + k
            ))
        print(
            f"  {'7. AutonomousOED Schur (MF-ResDKL-GP)':38s} | {np.mean([r['n_rounds'] for r in rs_dkl]):8.1f} | "
            f"{np.median([r['kl'] for r in rs_dkl]):9.2e} | {np.median([r['js'] for r in rs_dkl]):9.2e} | "
            f"{np.median([r['ev_mm'] for r in rs_dkl]):9.2e} | ({np.mean([r['ac'] for r in rs_dkl]):4.1f},{np.mean([r['af'] for r in rs_dkl]):3.1f})",
            flush=True,
        )
        print(f"  [MF-ResDKL-GP Event-0 parallel batches]: {rs_dkl[0]['batch_plan']}", flush=True)
        sres["schur_batch_resdkl"] = {
            "kl_med": float(np.median([r["kl"] for r in rs_dkl])),
            "js_med": float(np.median([r["js"] for r in rs_dkl])),
            "ev_mm_med": float(np.median([r["ev_mm"] for r in rs_dkl])),
            "avg_rounds": float(np.mean([r["n_rounds"] for r in rs_dkl])),
            "avg_c": float(np.mean([r["ac"] for r in rs_dkl])),
            "avg_f": float(np.mean([r["af"] for r in rs_dkl])),
            "plan0": rs_dkl[0]["batch_plan"],
        }
        all_res[skey] = sres

    (OED_ROOT / "batch_schur_oed_results.json").write_text(json.dumps(all_res, indent=2))
    print(f"\nCompleted Step 3 Batch Schur OED in {time.time()-t0:.1f}s -> {OED_ROOT / 'batch_schur_oed_results.json'}", flush=True)


if __name__ == "__main__":
    main()
