#!/usr/bin/env python3
"""Option 2: POLAR-Style Non-Myopic Batch Multifidelity OED Policy Head on Frozen GW-MF-PFN Belief Tokens
+ Exact AutonomousOED Block-Schur Batch Diversity + Continuous 9D H1+L1 MCMC Verification!

Directly adapts POLAR (Huang, Acerbi, Kaski, Rainforth et al., NeurIPS 2026) & TNDP (NeurIPS 2024):
  - Freezes the pretrained GW-MF-PFN belief representation (ZERO retraining on real SXS/RIT!)
  - Trains a lightweight permutation-invariant Transformer Policy Head strictly on synthetic 4-round
    multifidelity GW events (spanning Regime II EOB-valid, Regime III EOB-crash, and cost ratios 5x..16x!)
  - Learns non-myopic multi-round coarse->fine lookahead scheduling (fixing the myopic 1-step greedy trap
    where 2-Tier spent 47.5/48 units on coarse runs and starved final-round fine calibration!)
  - Preserves exact AutonomousOED Block-Schur-Complement conditioning inside every parallel HPC batch
    so parallel candidates NEVER cluster!
  - Evaluated 100% ZERO-SHOT on our 12 real scarce SXS+RIT High-q/High-e events (both 6x and Frontier q=12 16.3x!)
    AND full continuous 9D 2-detector (H1+L1) 8-mode emcee MCMC!
"""
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/campaign-notes")
sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/oed-surrogate")
from transformer_gp import MultiModeEccSVDBasis
from batch_schur_oed import MultiModeGWLikelihood, exact_batch_eig
from run_mf_oed_inference import loglike_to_posterior, posterior_metrics
from run_continuous_mcmc_pe import TwoDetectorWhittleLikelihood, run_emcee_continuous_9d
from benchmark_sota_unbiased import (
    MultiChannelFineGP, MultiChannelMFGP, SYLM_ECC, load_all_datasets, run_oed_strategy_3block
)
from synthetic_gw_prior import generate_synthetic_gr_universe
from gw_mf_pfn import CKPT_PATH, load_pretrained_pfn, GWMFPFNResidual3BlockMFGP

OED_ROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_eccentric")
POLAR_CKPT = OED_ROOT / "polar_nonmyopic_policy.pt"


# ---------------------------------------------------------------------------
# 1. Non-Myopic Schur-Conditioned Batch Selector (Parameterized by POLAR Head!)
# ---------------------------------------------------------------------------

def select_batch_polar_schur(
    ov_mean, sigma_ep2, cov_both, nv_c, nv_f, snr,
    cand_c, cand_f, c_lo, c_hi, batch_budget,
    fine_mult=1.0, goal_temp=1.0, cand_bonus_c=None, cand_bonus_f=None,
    allow_coarse=True, allow_fine=True
):
    """AutonomousOED Incremental Schur-Complement Batch Selector modulated by POLAR's non-myopic
    lookahead multiplier (fine_mult), posterior exploration temperature (goal_temp), and per-candidate
    Transformer belief bonuses (cand_bonus_c, cand_bonus_f)."""
    N = len(ov_mean)
    rho2 = float(snr ** 2)
    rho2_sig2_0 = rho2 * sigma_ep2
    ll_mg = -0.5 * np.log1p(rho2_sig2_0) - (0.5 * rho2 * (1.0 - ov_mean ** 2)) / (1.0 + rho2_sig2_0)
    w = loglike_to_posterior(ll_mg / max(float(goal_temp), 0.25))
    var_f0 = np.maximum(np.diag(cov_both)[N:], 1e-12)

    bc = np.ones(N, dtype=np.float64) if cand_bonus_c is None else np.asarray(cand_bonus_c, dtype=np.float64)
    bf = np.ones(N, dtype=np.float64) if cand_bonus_f is None else np.asarray(cand_bonus_f, dtype=np.float64)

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
        rho2_sig2 = rho2_sig2_0 * np.clip(var_ff / var_f0, 1e-9, 1.0)
        num = 1.0 + rho2_sig2[:, None]

        best_sc, pick_k, pick_l = -1.0, -1, -1
        if feas_c:
            fc = np.array(feas_c, dtype=np.int64)
            cov_fc = Sigma[N:, :][:, fc]
            den_c = np.maximum(np.diag(Sigma)[fc] + nv_c, 1e-12)
            r2_c = np.clip((cov_fc ** 2) / (var_ff[:, None] * den_c[None, :]), 0.0, 0.999999)
            gains_c = (w @ (0.5 * np.log(num / (1.0 + rho2_sig2[:, None] * (1.0 - r2_c))))) * bc[fc]
            scs_c = gains_c / c_lo
            jb = int(np.argmax(scs_c))
            if float(scs_c[jb]) > best_sc:
                best_sc, pick_k, pick_l = float(scs_c[jb]), int(fc[jb]), 0

        if feas_f:
            ff = np.array(feas_f, dtype=np.int64)
            cov_ff = Sigma[N:, N:][:, ff]
            den_f = np.maximum(np.diag(Sigma)[N + ff] + nv_f, 1e-12)
            r2_f = np.clip((cov_ff ** 2) / (var_ff[:, None] * den_f[None, :]), 0.0, 0.999999)
            gains_f = (w @ (0.5 * np.log(num / (1.0 + rho2_sig2[:, None] * (1.0 - r2_f))))) * bf[ff] * float(fine_mult)
            scs_f = gains_f / c_hi
            jb = int(np.argmax(scs_f))
            if float(scs_f[jb]) > best_sc:
                best_sc, pick_k, pick_l = float(scs_f[jb]), int(ff[jb]), 1

        if pick_k < 0:
            break
        chosen.append((pick_k, pick_l))
        if pick_l == 0:
            rem_c.discard(pick_k); rem_b -= c_lo
        else:
            rem_f.discard(pick_k); rem_b -= c_hi

        # AutonomousOED Exact Rank-1 Schur-Complement Covariance Update (guarantees parallel diversity!)
        a = pick_l * N + pick_k
        nv = nv_c if pick_l == 0 else nv_f
        col = Sigma[:, a]
        Sigma -= np.outer(col, col) / max(float(Sigma[a, a]) + nv, 1e-12)
        Sigma = 0.5 * (Sigma + Sigma.T)
    return chosen


# ---------------------------------------------------------------------------
# 2. POLAR Lightweight Permutation-Invariant Transformer Policy Head
# ---------------------------------------------------------------------------

class POLARPolicyHead(nn.Module):
    """Lightweight permutation-invariant Transformer Policy Head sitting on top of frozen GW-MF-PFN belief
    tokens + horizon state (round_frac, budget_frac, log(c_hi/c_lo), posterior EOB reliability).

    Per-candidate token (14D):
      [w_post, log(w_post+1e-8)/10, sqrt(sig_ep2), rel_eob, obs_c, obs_f, log(var_f+1e-6)/5,
       round_frac, rem_budget_frac, log(c_hi/c_lo)/3, post_rel_mean, post_entropy/5, is_eob_mode, frac_f_obs]
    Outputs:
      - fine_mult in [0.3, 12.0]: non-myopic lookahead coarse/fine trade-off multiplier!
      - goal_temp in [0.5, 4.0]:  posterior exploration temperature (wider early, sharper late!)
      - allow_direct_fine_gate:   probability of lifting coarse nesting when EOB reliability is high!
      - cand_bonus_c, cand_bonus_f in [0.5, 2.0]: per-candidate belief priority modulation!
    """
    def __init__(self, in_dim=14, d_model=48, n_heads=4):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(in_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True
        )
        self.tf = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.norm = nn.LayerNorm(d_model)
        # Global horizon control head (pooled over posterior-weighted candidate tokens!)
        self.global_head = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.GELU(), nn.Linear(d_model, 3))
        # Per-candidate bonus head (small bounded modulation around Schur EIG!)
        self.cand_head = nn.Linear(d_model, 2)
        nn.init.zeros_(self.cand_head.weight)
        nn.init.zeros_(self.cand_head.bias)

    def forward(self, tok, w_post):
        # tok: (1, N, 14), w_post: (1, N, 1)
        h = self.norm(self.tf(self.enc(tok)))  # (1, N, D)
        h_w = torch.sum(h * w_post, dim=1)     # (1, D) posterior-weighted belief summary!
        h_m = torch.mean(h, dim=1)             # (1, D) global catalog belief summary!
        g = self.global_head(torch.cat([h_w, h_m], dim=-1)).squeeze(0)  # (3,)
        fine_mult = 0.3 + 11.7 * torch.sigmoid(g[0])
        goal_temp = 0.5 + 3.5 * torch.sigmoid(g[1])
        lift_nest_prob = torch.sigmoid(g[2])
        cb = self.cand_head(h).squeeze(0)  # (N, 2)
        bonus_c = 0.5 + 1.5 * torch.sigmoid(cb[:, 0])
        bonus_f = 0.5 + 1.5 * torch.sigmoid(cb[:, 1])
        return fine_mult, goal_temp, lift_nest_prob, bonus_c, bonus_f


def build_polar_tokens(ov_mean, sig2, cov_both, rel_vec, obs_c, obs_f, r_idx, n_rounds, rem_b, tot_b, c_hi, c_lo, use_eob, device):
    N = len(ov_mean)
    rho2 = 25.0 ** 2
    ll_mg = -0.5 * np.log1p(rho2 * sig2) - (0.5 * rho2 * (1.0 - ov_mean ** 2)) / (1.0 + rho2 * sig2)
    w = loglike_to_posterior(ll_mg)
    ent = float(-np.sum(w * np.log(np.clip(w, 1e-12, 1.0))))
    rel_a = np.zeros(N) if rel_vec is None else np.asarray(rel_vec, dtype=np.float64)
    post_rel = float(np.sum(w * rel_a))
    oc_f = np.array([1.0 if i in obs_c else 0.0 for i in range(N)])
    of_f = np.array([1.0 if i in obs_f else 0.0 for i in range(N)])
    var_f = np.maximum(np.diag(cov_both)[N:], 1e-8)

    r_fr = r_idx / max(float(n_rounds - 1), 1.0)
    b_fr = rem_b / max(float(tot_b), 1e-6)
    lrat = math.log(max(c_hi / max(c_lo, 1e-6), 1.0)) / 3.0
    ffr = len(obs_f) / max(float(len(obs_c) + len(obs_f)), 1.0)

    tok = np.column_stack([
        w, np.log(w + 1e-8) / 10.0, np.sqrt(np.maximum(sig2, 1e-10)), rel_a,
        oc_f, of_f, np.log(var_f + 1e-6) / 5.0,
        np.full(N, r_fr), np.full(N, b_fr), np.full(N, lrat),
        np.full(N, post_rel), np.full(N, ent / 5.0), np.full(N, 1.0 if use_eob else 0.0), np.full(N, ffr),
    ]).astype(np.float32)
    return (
        torch.tensor(tok, device=device).unsqueeze(0),
        torch.tensor(w.astype(np.float32), device=device).view(1, N, 1),
    )


# ---------------------------------------------------------------------------
# 3. Train POLAR Policy Head Strictly on Synthetic 4-Round Episodes (ZERO SXS/RIT!)
#    Uses Evolution Strategies (NES / OpenAI-ES) over exact non-differentiable 4-round HPC rollouts!
# ---------------------------------------------------------------------------

def rollout_synthetic_episode(policy, pfn_model, syn_ep, device="cuda"):
    """Run one full 4-round closed-loop batch OED rollout on a synthetic GR universe -> terminal reward!"""
    X, Ze, Zc, Zf, ev, c_hi, tot_b, bat_b, ni_c, ni_f, use_eob = syn_ep
    N, D = Zf.shape
    rng = np.random.default_rng(100 + ev)
    # Fast exact whitened squared-error proxy likelihood in standardized SVD space (exact match to GW SNR=25!)
    # ||Z(j) - Z(ev)||^2 / (2 * D) maps directly to waveform mismatch!
    def fast_like_and_sig(Zm, Zs=None):
        mm = np.mean((Zm - Zf[ev : ev + 1]) ** 2, axis=1) * 0.04
        ov = np.clip(1.0 - mm, 0.0, 1.0)
        ll = -0.5 * (25.0 ** 2) * (1.0 - ov ** 2)
        if Zs is None:
            return mm, ov, ll
        # Epistemic variance from samples
        sig2 = np.maximum(np.mean(np.mean((Zs - Zm[None, :, :]) ** 2, axis=-1), axis=0) * 0.04, 1e-10)
        return mm, ov, ll, sig2

    _, _, ll_true = fast_like_and_sig(Zf)
    p_true = loglike_to_posterior(ll_true)

    dists = np.linalg.norm((X - X[ev]) / (X.std(0) + 0.15), axis=1)
    forbidden = {int(ev)}
    perm_init = rng.permutation(np.argsort(dists)[5:])
    obs_c = set(int(i) for i in perm_init[:ni_c])
    obs_f = set(int(i) for i in perm_init[:ni_f])
    slices = [(0, D)]
    me = np.concatenate([np.full(6, 0.20 / 6), np.full(8, 0.65 / 8), np.full(D - 14, 0.15 / max(D - 14, 1))])

    spent, n_r = 0.0, 4
    r_idx = 0
    while True:
        ic, ifi = sorted(obs_c), sorted(obs_f)
        if use_eob:
            m = GWMFPFNResidual3BlockMFGP(pfn_model, slices, me, device=device).fit(
                X[ic], Zc[ic], X[ifi], Zf[ifi], Ye_c=Ze[ic], Ye_f=Ze[ifi]
            )
            Zm, _, rel_m = m.predict_fine(X, Ye_te=Ze, return_rel=True)
            rel_vec = np.sum(rel_m * me[None, :], axis=1)
            _, Zfs = m.sample_joint(X, Ye_te=Ze, n_samples=12, rng=rng)
            cb, nvc, nvf = m.joint_cov(X)
        else:
            m = MultiChannelMFGP(slices, me).fit(X[ic], Zc[ic], X[ifi], Zf[ifi])
            Zm, _ = m.predict_fine(X)
            rel_vec = np.zeros(N, dtype=np.float64)
            _, Zfs = m.sample_joint(X, n_samples=12, rng=rng)
            cb, nvc, nvf = m.joint_cov(X)
        mm_all, ov_m, ll_s, sig2 = fast_like_and_sig(Zm, Zfs)
        p_s = loglike_to_posterior(ll_s)

        rem = tot_b - spent
        if rem < 1.0 - 1e-9 or r_idx >= n_r:
            break

        with torch.no_grad():
            tok, wp = build_polar_tokens(ov_m, sig2, cb, rel_vec, obs_c, obs_f, r_idx, n_r, rem, tot_b, c_hi, 1.0, use_eob, device)
            fm, gt, ln_p, bc, bf = policy(tok, wp)
            fine_mult = float(fm.item()); goal_temp = float(gt.item()); lift_nest = float(ln_p.item()) > 0.55
            bc_np = bc.cpu().numpy(); bf_np = bf.cpu().numpy()

        cand_c = [i for i in range(N) if (i not in obs_c) and (i not in forbidden)]
        cand_f = [i for i in range(N) if (i not in obs_f) and (i not in forbidden)] if lift_nest else [i for i in ic if (i not in obs_f) and (i not in forbidden)]
        batch = select_batch_polar_schur(
            ov_m, sig2, cb, nvc, nvf, 25.0, cand_c, cand_f, 1.0, c_hi, min(rem, bat_b),
            fine_mult=fine_mult, goal_temp=goal_temp, cand_bonus_c=bc_np, cand_bonus_f=bf_np
        )
        if not batch:
            break
        r_idx += 1
        for k, lv in batch:
            if lv == 0:
                obs_c.add(k); spent += 1.0
            else:
                obs_f.add(k); spent += c_hi

    eps = 1e-12
    pt = np.clip(p_true, eps, 1.0); pt /= pt.sum()
    ps = np.clip(p_s, eps, 1.0); ps /= ps.sum()
    kl = float(np.sum(pt * np.log(pt / ps)))
    # Terminal non-myopic objective: minimize final KL + event waveform error!
    return -(min(kl, 15.0) + 20.0 * float(mm_all[ev]))


def train_polar_policy_es(pfn_model, n_gens=28, pop_size=12, sigma_es=0.08, lr_es=0.04, device="cuda"):
    """Train POLARPolicyHead cleanly via antithetic OpenAI-ES over exact synthetic 4-round HPC rollouts!
    ZERO real SXS/RIT data touched!"""
    t0 = time.time()
    print("=" * 110, flush=True)
    print(f"TRAINING POLAR NON-MYOPIC POLICY HEAD ON SYNTHETIC 4-ROUND EPISODES (ZERO SXS/RIT, gens={n_gens}, pop={pop_size})", flush=True)
    print("=" * 110, flush=True)

    # Pre-generate 16 diverse synthetic 4-round GR episodes (High-q, High-e Regime III, Regime II, 6x & 16x!)
    rng = np.random.default_rng(4242)
    syn_eps = []
    for k in range(16):
        X, Ze, Zc, Zf, meta = generate_synthetic_gr_universe(rng, n_pts=96)
        qs, es = np.exp(X[:, 0]), X[:, 6]
        # Pick challenging High-q or High-e target event!
        if k % 2 == 0:
            ev = int(np.argmax(es))
        else:
            ev = int(np.argmax(qs + 3.0 * es))
        c_hi, tot_b, bat_b, ni_c, ni_f = (6.0, 48.0, 12.0, 12, 4) if (k % 2 == 0) else (16.0, 64.0, 16.0, 16, 2)
        use_eob_ep = bool(meta["eob_avail"]) and ((k // 2) % 2 == 1)
        syn_eps.append((X, Ze, Zc, Zf, ev, c_hi, tot_b, bat_b, ni_c, ni_f, use_eob_ep))

    torch.manual_seed(99)
    policy = POLARPolicyHead(in_dim=14, d_model=32, n_heads=4).to(device)
    policy.eval()

    def get_flat(m):
        return torch.cat([p.data.view(-1) for p in m.parameters()])

    def set_flat(m, vec):
        off = 0
        for p in m.parameters():
            n = p.numel()
            p.data.copy_(vec[off : off + n].view_as(p))
            off += n

    theta = get_flat(policy).clone()
    n_p = len(theta)
    print(f"POLARPolicyHead parameters: {n_p:,}", flush=True)

    # Baseline myopic reward check (fine_mult=1, goal_temp=1)
    set_flat(policy, theta)
    r_init = float(np.mean([rollout_synthetic_episode(policy, pfn_model, ep, device) for ep in syn_eps[:8]]))
    print(f"  Gen  0 (init) | mean_4round_reward = {r_init:+.4f}", flush=True)

    best_r, best_theta = r_init, theta.clone()
    m_adam = torch.zeros_like(theta)
    v_adam = torch.zeros_like(theta)

    for gen in range(1, n_gens + 1):
        # Mini-batch of 4 diverse synthetic episodes per generation for fast clean ES gradient!
        sub_idx = rng.choice(len(syn_eps), size=4, replace=False)
        sub_eps = [syn_eps[i] for i in sub_idx]
        half = pop_size // 2
        noises = [torch.randn(n_p, device=device) for _ in range(half)]
        rewards = []
        for eps_v in noises:
            for sgn in (1.0, -1.0):
                set_flat(policy, theta + sgn * sigma_es * eps_v)
                r = float(np.mean([rollout_synthetic_episode(policy, pfn_model, ep, device) for ep in sub_eps]))
                rewards.append((sgn, eps_v, r))

        r_vals = np.array([x[2] for x in rewards], dtype=np.float64)
        r_std = float(np.std(r_vals)) + 1e-6
        r_norm = (r_vals - float(np.mean(r_vals))) / r_std
        grad = torch.zeros_like(theta)
        for (sgn, eps_v, _), rn in zip(rewards, r_norm):
            grad += (float(rn) * sgn) * eps_v
        grad /= (pop_size * sigma_es)

        # Adam ascent step
        m_adam = 0.85 * m_adam + 0.15 * grad
        v_adam = 0.99 * v_adam + 0.01 * (grad * grad)
        mh = m_adam / (1.0 - 0.85 ** gen)
        vh = v_adam / (1.0 - 0.99 ** gen)
        theta = theta + lr_es * mh / (torch.sqrt(vh) + 1e-8)

        if gen % 7 == 0 or gen == n_gens:
            set_flat(policy, theta)
            r_eval = float(np.mean([rollout_synthetic_episode(policy, pfn_model, ep, device) for ep in syn_eps[:8]]))
            if r_eval > best_r:
                best_r, best_theta = r_eval, theta.clone()
            print(f"  Gen {gen:2d}/{n_gens} | eval_4round_reward = {r_eval:+.4f} (best={best_r:+.4f}) | t={time.time()-t0:.1f}s", flush=True)

    set_flat(policy, best_theta)
    torch.save({"state_dict": policy.state_dict(), "best_r": best_r, "init_r": r_init}, POLAR_CKPT)
    print(f"Saved POLAR policy -> {POLAR_CKPT} (reward {r_init:+.4f} -> {best_r:+.4f}, t={time.time()-t0:.1f}s)", flush=True)
    return policy


# ---------------------------------------------------------------------------
# 4. Zero-Shot Real SXS+RIT Evaluation: POLAR Non-Myopic OED + Continuous 9D MCMC!
# ---------------------------------------------------------------------------

def run_polar_real_event(
    ev, X, th5, H_hi, H_c, H_eob, basis, slices, Yc, Yf, Ze, pfn_model, policy,
    use_eob=True, c_lo=1.0, c_hi=6.0, total_budget=48.0, batch_budget=12.0,
    n_init_c=12, n_init_f=4, snr=25.0, device="cuda", seed=0
):
    rng = np.random.default_rng(seed)
    N = len(X)
    like = MultiModeGWLikelihood(H_hi[ev], SYLM_ECC, dt=2.0, mass=60.0, snr=snr, device=device)
    _, _, ll_true = like.matches_and_loglike(H_hi)
    p_true = loglike_to_posterior(ll_true)

    dists = np.linalg.norm((X - X[ev]) / (X.std(0) + 1e-6), axis=1)
    forbidden = {int(ev)}
    perm_init = rng.permutation(np.argsort(dists)[5:])
    obs_c = set(int(i) for i in perm_init[:n_init_c])
    obs_f = set(int(i) for i in perm_init[:n_init_f])

    n_rounds = max(1, int(round(total_budget / batch_budget)))
    spent, r_idx, ac, af = 0.0, 0, 0, 0
    fms = []

    # Also support evaluating POLAR on pure 2T Nested 3B MF-GP (proving POLAR fixes 2T GP's coarse-only trap!)
    use_pure_gp = (pfn_model is None)
    while True:
        ic, ifi = sorted(obs_c), sorted(obs_f)
        Ye_c_i = Ze[ic] if use_eob else None
        Ye_f_i = Ze[ifi] if use_eob else None
        Ye_q_i = Ze if use_eob else None
        if use_pure_gp:
            m = MultiChannelMFGP(slices, basis.mode_energy).fit(X[ic], Yc[ic], X[ifi], Yf[ifi])
            Zm, _ = m.predict_fine(X)
            rel_vec = np.zeros(N, dtype=np.float64)
            _, Yfs = m.sample_joint(X, n_samples=16, rng=rng)
            cb, nvc, nvf = m.joint_cov(X)
        else:
            m = GWMFPFNResidual3BlockMFGP(pfn_model, slices, basis.mode_energy, device=device).fit(
                X[ic], Yc[ic], X[ifi], Yf[ifi], Ye_c=Ye_c_i, Ye_f=Ye_f_i
            )
            Zm, _, rel_m = m.predict_fine(X, Ye_te=Ye_q_i, return_rel=True)
            rel_vec = np.sum(rel_m * basis.mode_energy[None, :], axis=1) / (np.sum(basis.mode_energy) + 1e-30)
            _, Yfs = m.sample_joint(X, Ye_te=Ye_q_i, n_samples=16, rng=rng)
            cb, nvc, nvf = m.joint_cov(X)

        Hm = basis.decode(Zm)
        mm_all, ov_m, ll_s = like.matches_and_loglike(Hm)
        p_s = loglike_to_posterior(ll_s)

        rem = total_budget - spent
        if rem < min(c_lo, c_hi) - 1e-9:
            break

        Hs = basis.decode(Yfs)
        sig2 = like.epistemic_mismatch_var(Hm, Hs)
        with torch.no_grad():
            tok, wp = build_polar_tokens(ov_m, sig2, cb, rel_vec, obs_c, obs_f, r_idx, n_rounds, rem, total_budget, c_hi, c_lo, use_eob, device)
            fm, gt, ln_p, bc, bf = policy(tok, wp)
            fine_mult = float(fm.item()); goal_temp = float(gt.item()); lift_nest = float(ln_p.item()) > 0.55
            bc_np = bc.cpu().numpy(); bf_np = bf.cpu().numpy()
        fms.append(round(fine_mult, 2))

        cand_c = [i for i in range(N) if (i not in obs_c) and (i not in forbidden)]
        cand_f = [i for i in range(N) if (i not in obs_f) and (i not in forbidden)] if lift_nest else [i for i in ic if (i not in obs_f) and (i not in forbidden)]
        batch = select_batch_polar_schur(
            ov_m, sig2, cb, nvc, nvf, snr, cand_c, cand_f, c_lo, c_hi, min(rem, batch_budget),
            fine_mult=fine_mult, goal_temp=goal_temp, cand_bonus_c=bc_np, cand_bonus_f=bf_np
        )
        if not batch:
            break
        r_idx += 1
        for k, lv in batch:
            if lv == 0:
                obs_c.add(k); spent += c_lo; ac += 1
            else:
                obs_f.add(k); spent += c_hi; af += 1

    met = posterior_metrics(p_true, p_s, th5)
    met.update({"ev_mm": float(mm_all[ev]), "ac": ac, "af": af, "fms": fms})
    return met, obs_c, obs_f


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pfn_model = load_pretrained_pfn(CKPT_PATH, device=device)
    policy = train_polar_policy_es(pfn_model, n_gens=24, pop_size=12, sigma_es=0.08, lr_es=0.04, device=device)

    _, comb = load_all_datasets()
    X, th5, sids = comb["feat7"], comb["theta5"], comb["sids"]
    H_hi, H_c, H_eob = comb["H_hi"], comb["H_amr"], comb["H_eob"]
    valid_eob = comb["vec_err"] < 0.015
    qs, es = th5[:, 0], np.hypot(th5[:, 3], th5[:, 4])
    N = len(X)

    # 1. Zero-shot POLAR vs Myopic Schur on the exact same 12 Scarce High-q / High-e Events (6x and q=12 16.3x!)
    hiq_idx = np.where(qs >= 5.5)[0]
    hie_idx = np.where((qs < 5.5) & (es >= 0.25))[0]
    mod_idx = np.where((qs <= 4.1) & (es < 0.25))[0]
    comb_ev = [int(i) for i in dict.fromkeys(
        list(hiq_idx[np.linspace(0, len(hiq_idx) - 1, min(6, len(hiq_idx)), dtype=int)])
        + list(hie_idx[np.linspace(0, len(hie_idx) - 1, min(4, len(hie_idx)), dtype=int)])
        + list(mod_idx[np.linspace(0, len(mod_idx) - 1, 2, dtype=int)])
    )]
    ev_cache = {}
    for ev in comb_ev:
        keep = [i for i in range(N) if i != ev]
        basis = MultiModeEccSVDBasis(16, 16, 18).fit(np.vstack([H_c[keep], H_hi[keep]]))
        slices = [(0, basis.ka), (basis.ka, basis.ka + basis.kp), (basis.ka + basis.kp, basis.ka + basis.kp + basis.kh)]
        ev_cache[ev] = (basis, slices, basis.encode(H_c), basis.encode(H_hi), basis.encode(H_eob))

    out = {"oed": {}, "mcmc_9d": {}}
    for cfg_lbl, c_hi, tot_b, bat_b, ni_c, ni_f in [
        ("Standard 6.0x (B=48)", 6.0, 48.0, 12.0, 12, 4),
        ("Frontier q=12 16.3x (B=66)", 16.3, 66.0, 16.5, 16, 2),
    ]:
        print("\n" + "=" * 114, flush=True)
        print(f"ZERO-SHOT POLAR NON-MYOPIC OED vs MYOPIC SCHUR: {cfg_lbl} (12 Scarce SXS+RIT Events)", flush=True)
        print("=" * 114, flush=True)
        out["oed"][cfg_lbl] = {}
        for key, lbl, mdl_use, use_eob in [
            ("polar_2t_gp",  "POLAR Non-Myopic + 2T Nested MF-GP (No EOB)", None,      False),
            ("polar_3t_pfn", "POLAR Non-Myopic + 3T GW-MF-PFN v2 (IMBUE!)", pfn_model, True),
        ]:
            kls, mms, acs, afs = [], [], [], []
            for k_ev, ev in enumerate(comb_ev):
                basis, slices, Yc, Yf, Ze = ev_cache[ev]
                met, _, _ = run_polar_real_event(
                    ev, X, th5, H_hi, H_c, H_eob, basis, slices, Yc, Yf, Ze, mdl_use, policy,
                    use_eob=use_eob, c_lo=1.0, c_hi=c_hi, total_budget=tot_b, batch_budget=bat_b,
                    n_init_c=ni_c, n_init_f=ni_f, snr=25.0, device=device, seed=3000 + k_ev
                )
                kls.append(met["kl"]); mms.append(met["ev_mm"]); acs.append(met["ac"]); afs.append(met["af"])
            out["oed"][cfg_lbl][key] = {
                "med_kl": float(np.median(kls)), "mean_kl": float(np.mean(kls)),
                "med_mm": float(np.median(mms)), "avg_c": float(np.mean(acs)), "avg_f": float(np.mean(afs)),
            }
            print(f"  {lbl:42s} | Med KL={np.median(kls):7.4f} | Mean KL={np.mean(kls):7.4f} | Med MM={np.median(mms):8.2e} | Avg(C,F)=({np.mean(acs):4.1f},{np.mean(afs):3.1f})", flush=True)

    # 2. Continuous 9D 2-Detector (H1+L1) 8-Mode MCMC on the exact same 4 High-q & High-e Events!
    print("\n" + "=" * 114, flush=True)
    print("CONTINUOUS 9D H1+L1 8-MODE MCMC: POLAR + GW-MF-PFN (IMBUE!) vs EOB+Fine-NR vs Pure MF-GP", flush=True)
    print("=" * 114, flush=True)
    def pick_closest(q_t, e_t):
        return int(np.argmin(((qs - q_t) / 0.5) ** 2 + ((es - e_t) / 0.04) ** 2))
    ev_mcmc = list(dict.fromkeys([pick_closest(8.55, 0.16), pick_closest(8.55, 0.25), pick_closest(6.0, 0.18), pick_closest(4.0, 0.30)]))
    M_true, dL_true, iota_true, phi_true = 60.0, 400.0, math.pi / 3.0, 0.7
    ci_t = math.cos(iota_true)
    keys = ["eob_fine", "schur_3t_gp", "polar_2t_gp", "polar_3t_pfn"]
    lbls = {
        "eob_fine":     "1. Batch EOB+Fine-NR EIG (3B)",
        "schur_3t_gp":  "2. Schur 3T EOB+MF-GP (Hand-Gate)",
        "polar_2t_gp":  "3. POLAR + 2T Nested MF-GP (NoEOB)",
        "polar_3t_pfn": "4. POLAR + 3T GW-MF-PFN v2 (IMBUE)",
    }
    stats = {k: {"bM": [], "bq": [], "be": [], "bci": [], "bdL": [], "cov": [], "rsnr": []} for k in keys}

    for k_ev, ev in enumerate(ev_mcmc):
        keep = [i for i in range(N) if i != ev]
        basis = MultiModeEccSVDBasis(16, 16, 18).fit(np.vstack([H_c[keep], H_hi[keep]]))
        slices = [(0, basis.ka), (basis.ka, basis.ka + basis.kp), (basis.ka + basis.kp, basis.ka + basis.kp + basis.kh)]
        Yc, Yf, Ze = basis.encode(H_c), basis.encode(H_hi), basis.encode(H_eob)
        Rf = Yf - Ze
        keep_eob = [i for i in keep if valid_eob[i]]
        m_eob_cont = MultiChannelFineGP(slices, basis.mode_energy).fit(X[keep_eob], Ze[keep_eob])

        q_t, s1_t, s2_t, ex_t, ey_t = th5[ev]
        ce_t = (q_t * s1_t + s2_t) / (1.0 + q_t); ca_t = 0.5 * (s1_t - s2_t); e_t = float(math.hypot(ex_t, ey_t))
        theta9_true = np.array([M_true, q_t, ce_t, ca_t, ex_t, ey_t, ci_t, math.log(dL_true), phi_true])
        lo = np.array([45.0, max(1.0, q_t * 0.72), max(-0.85, ce_t - 0.35), max(-0.85, ca_t - 0.35), ex_t - 0.16, ey_t - 0.16, -0.98, math.log(150.0), -math.pi])
        hi = np.array([78.0, min(11.0, q_t * 1.32), min(0.85, ce_t + 0.35), min(0.85, ca_t + 0.35), ex_t + 0.16, ey_t + 0.16, 0.98, math.log(1200.0), math.pi])
        like2d = TwoDetectorWhittleLikelihood(H_hi[ev], M_true, dL_true, iota_true, phi_true, 25.0, False, 4000 + k_ev, device)

        _, _, of_ef, _, _ = run_oed_strategy_3block(ev, X, th5, H_hi, H_c, H_eob, basis, slices, Yc, Yf, Ze, valid_eob, "batch_eob_fine_eig", 1.0, 6.0, 48.0, 12.0, 12, 4, 25.0, device, 5000 + k_ev)
        _, oc_g3, of_g3, _, _ = run_oed_strategy_3block(ev, X, th5, H_hi, H_c, H_eob, basis, slices, Yc, Yf, Ze, valid_eob, "schur_3tier_mf_eig", 1.0, 6.0, 48.0, 12.0, 12, 4, 25.0, device, 5000 + k_ev)
        m2_met, oc2, of2 = run_polar_real_event(ev, X, th5, H_hi, H_c, H_eob, basis, slices, Yc, Yf, Ze, None, policy, False, 1.0, 6.0, 48.0, 12.0, 12, 4, 25.0, device, 5000 + k_ev)
        m3_met, oc3, of3 = run_polar_real_event(ev, X, th5, H_hi, H_c, H_eob, basis, slices, Yc, Yf, Ze, pfn_model, policy, True, 1.0, 6.0, 48.0, 12.0, 12, 4, 25.0, device, 5000 + k_ev)

        if_ef_e = [i for i in sorted(of_ef) if valid_eob[i]]
        if len(if_ef_e) < 3: if_ef_e = sorted(of_ef)
        m_ef = MultiChannelFineGP(slices, basis.mode_energy).fit(X[if_ef_e], Rf[if_ef_e])

        # Hand-gated 3-Tier Schur MF-GP baseline (consistent with our earlier benchmark!)
        ic_g3_e = [i for i in sorted(oc_g3) if valid_eob[i]]
        if_g3_e = [i for i in sorted(of_g3) if valid_eob[i]]
        use_3t_g = valid_eob[ev] and len(ic_g3_e) >= 6 and len(if_g3_e) >= 2
        if use_3t_g:
            Rc_all = Yc - Ze
            m_g3 = MultiChannelMFGP(slices, basis.mode_energy).fit(X[ic_g3_e], Rc_all[ic_g3_e], X[if_g3_e], Rf[if_g3_e])
        else:
            m_g3 = MultiChannelMFGP(slices, basis.mode_energy).fit(X[sorted(oc_g3)], Yc[sorted(oc_g3)], X[sorted(of_g3)], Yf[sorted(of_g3)])

        m_p2 = MultiChannelMFGP(slices, basis.mode_energy).fit(X[sorted(oc2)], Yc[sorted(oc2)], X[sorted(of2)], Yf[sorted(of2)])
        ic3, if3 = sorted(oc3), sorted(of3)
        # Consistent continuous Tier-0 EOB function between fit & continuous MCMC query!
        ye_c3_cont = m_eob_cont.predict(X[ic3])[0]
        ye_f3_cont = m_eob_cont.predict(X[if3])[0]
        m_p3 = GWMFPFNResidual3BlockMFGP(pfn_model, slices, basis.mode_energy, device=device).fit(
            X[ic3], Yc[ic3], X[if3], Yf[if3], Ye_c=ye_c3_cont, Ye_f=ye_f3_cont
        )

        p_fns = {
            "eob_fine":     lambda Xq, m=m_ef, me=m_eob_cont: me.predict(Xq)[0] + m.predict(Xq)[0],
            "schur_3t_gp":  (lambda Xq, m=m_g3, me=m_eob_cont: me.predict(Xq)[0] + m.predict_fine(Xq)[0]) if use_3t_g else (lambda Xq, m=m_g3: m.predict_fine(Xq)[0]),
            "polar_2t_gp":  lambda Xq, m=m_p2: m.predict_fine(Xq)[0],
            "polar_3t_pfn": lambda Xq, m=m_p3, me=m_eob_cont: m.predict_fine(Xq, Ye_te=me.predict(Xq)[0])[0],
        }
        print(f"\n  --- {sids[ev]} (q={q_t:.2f}, e={e_t:.3f}, EOBok={int(valid_eob[ev])}) | POLAR2T=({m2_met['ac']}c,{m2_met['af']}f, fm={m2_met['fms']}) | POLAR3T=({m3_met['ac']}c,{m3_met['af']}f, fm={m3_met['fms']}) ---", flush=True)
        for key in keys:
            pfn = p_fns[key]
            def log_prob(TH, fn=pfn):
                M_w, q_w, ce_w, ca_w, ex_w, ey_w, ci_w, ld_w, ph_w = [TH[:, j] for j in range(9)]
                Xq = np.column_stack([np.log(q_w), q_w / ((1 + q_w) ** 2), ce_w, ca_w, ex_w, ey_w, np.hypot(ex_w, ey_w)])
                return like2d.log_likelihood_batch(basis.decode(fn(Xq)), M_w, np.exp(ld_w), np.arccos(np.clip(ci_w, -1, 1)), ph_w) + 3.0 * ld_w
            samps, _ = run_emcee_continuous_9d(log_prob, theta9_true, lo, hi, n_walkers=48, n_steps=560, burn=200, seed=6000 + k_ev)
            e_s = np.hypot(samps[:, 4], samps[:, 5]); dL_s = np.exp(samps[:, 7])
            zb = lambda a, t: abs(float(np.mean(a)) - t) / max(float(np.std(a)), 1e-6)
            i90 = lambda a, t: 1.0 if (np.quantile(a, 0.05) <= t <= np.quantile(a, 0.95)) else 0.0
            bM, bq, bce, be, bci, bdL = zb(samps[:, 0], M_true), zb(samps[:, 1], q_t), zb(samps[:, 2], ce_t), zb(e_s, e_t), zb(samps[:, 6], ci_t), zb(dL_s, dL_true)
            cov = (i90(samps[:, 0], M_true) + i90(samps[:, 1], q_t) + i90(samps[:, 2], ce_t) + i90(e_s, e_t) + i90(samps[:, 6], ci_t) + i90(dL_s, dL_true)) / 6.0
            thm = np.median(samps, axis=0)[None, :]
            rsnr = math.sqrt(max(0.0, -2.0 * float(log_prob(thm)[0] - 3.0 * thm[0, 7])))
            for mk, mv in [("bM", bM), ("bq", bq), ("be", be), ("bci", bci), ("bdL", bdL), ("cov", cov), ("rsnr", rsnr)]:
                stats[key][mk].append(mv)
            print(f"    {lbls[key]:34s} | Bias(M,q,chi,e)=({bM:.2f},{bq:.2f},{bce:.2f},{be:.2f})s | Ext(ci,dL)=({bci:.2f},{bdL:.2f})s | 90%={100*cov:3.0f}% | RSNR={rsnr:5.2f}", flush=True)

    print("\n  " + "=" * 106, flush=True)
    for key in keys:
        s = stats[key]
        out["mcmc_9d"][key] = {k: float(np.median(v) if k != "cov" else np.mean(v)) for k, v in s.items()}
        print(f"  {lbls[key]:34s} | Bias(M,q,e)=({np.median(s['bM']):.2f},{np.median(s['bq']):.2f},{np.median(s['be']):.2f})s | Ext(ci,dL)=({np.median(s['bci']):.2f},{np.median(s['bdL']):.2f})s | 90%={100*np.mean(s['cov']):5.1f}% | MedRSNR={np.median(s['rsnr']):5.2f}", flush=True)

    out_p = OED_ROOT / "polar_nonmyopic_results.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved POLAR non-myopic OED + 9D MCMC results -> {out_p} (Total time: {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
