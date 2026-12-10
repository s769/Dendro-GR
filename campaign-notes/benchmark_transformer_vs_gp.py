#!/usr/bin/env python3
"""Rigorous Apples-to-Apples Benchmark:
Diagnostic-Conditioned In-Context Clock Transformer (IC-ClockFormer, PyTorch ROCm)
vs Raw Coarse, Fine-only Peak-Aligned GP (NRSur-style), Naive Richardson,
Param-only Clock-GP, and Diagnostic-Augmented Clock-GP (Diag-GP)

Evaluated with EXACT gravitational-wave waveform mismatches (flat & aLIGO O4 M=100 M_sun;
full l=2 m=-2..+2 sky-averaged mismatch for 3D precessing!) under strict 5-fold stratified
cross-validation across all 120 3-Lev SXS v3.0.0 BBH simulations (30 nonspinning, 30 aligned,
30 eccentric, 30 precessing 3D).

Runs BOTH real-world direct-NR multifidelity regimes:
  Regime I  (Single Coarse):       Lev_0 -> Lev_2 (no Lev_1 run)
  Regime II (Coarse-Ladder Diag):  Lev_0 + Lev_1 -> Lev_2 (no Lev_2 run at query time!)
Plus Hybrid Direct-NR Active-Fallback UQ evaluation (10% and 20% fine-NR fallback budget).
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
import analyze_stage2 as s2
import sxs_rpdmb_reader as rpdmb
import audit_sxs_clocks as asc
from build_ml_dataset import canonicalize_corot, interp_q

AUDIT_ROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/sxs_audit")
DATA_DIR = AUDIT_ROOT / "dataset"
CAT_NAMES = ["nonspinning", "aligned", "eccentric", "precessing"]


# ---------------------------------------------------------------------------
# 1. Exact Real-Waveform Evaluation Harness (Zero Proxy Leakage!)
# ---------------------------------------------------------------------------

def enforce_monotone_tau(tg, dtau_shape, dt_pk_src, t_lo_min, t_lo_max, min_slope=0.15):
    """Apply predicted clock shape (pinned to 0 at peak) safely with strict monotonicity."""
    # Ensure shape is centered at peak so constant offset stays near dt_pk_src
    tau_raw = tg + dt_pk_src + dtau_shape
    dtau_du = np.gradient(tau_raw, tg)
    if np.min(dtau_du) < min_slope:
        # Smooth monotone projection anchored at merger peak (around 95% of window)
        ipk = int(0.95 * len(tg))
        slopes = np.maximum(dtau_du, min_slope)
        dt = float(tg[1] - tg[0])
        tau_mon = np.empty_like(tau_raw)
        tau_mon[ipk] = tau_raw[ipk]
        for i in range(ipk + 1, len(tg)):
            tau_mon[i] = tau_mon[i - 1] + 0.5 * (slopes[i - 1] + slopes[i]) * dt
        for i in range(ipk - 1, -1, -1):
            tau_mon[i] = tau_mon[i + 1] - 0.5 * (slopes[i + 1] + slopes[i]) * dt
        tau_raw = tau_mon
    return np.clip(tau_raw, t_lo_min, t_lo_max)


def continuous_tc_mismatch(ha, hb, dt, mass=None, f_lo=10.0):
    """Exact continuous-t_c, continuous-phi_c GW mismatch (eliminates dt=0.5M FFT quantization!)."""
    n = len(ha)
    win = s2.tukey(n, 0.1)
    freqs = np.fft.fftfreq(n, dt)
    af = np.abs(freqs)
    if mass is None:
        w = np.where(af > 0.0, 1.0, 0.0)
    else:
        f_phys = af / (mass * s2.MSUN_S)
        psd = s2.psd_aligo(np.maximum(f_phys, 1.0))
        w = np.where(f_phys >= f_lo, 1.0 / psd, 0.0)
    fa = np.fft.fft(ha * win)
    fb = np.fft.fft(hb * win)
    na = float(np.sum(w * (np.abs(fa) ** 2)))
    nb = float(np.sum(w * (np.abs(fb) ** 2)))
    denom = np.sqrt(max(na * nb, 1e-300))
    cross = w * fa * np.conj(fb)
    xc = np.abs(np.fft.ifft(cross) * n)
    k0 = int(np.argmax(xc))
    best_t = (k0 if k0 <= n // 2 else k0 - n) * dt
    two_pi_f = 2.0 * np.pi * freqs
    for span in (dt, 0.15 * dt, 0.02 * dt):
        ts_try = np.linspace(best_t - span, best_t + span, 17)
        vals = np.abs(np.sum(cross[None, :] * np.exp(1j * ts_try[:, None] * two_pi_f[None, :]), axis=1))
        best_t = float(ts_try[int(np.argmax(vals))])
    ov = float(np.abs(np.sum(cross * np.exp(1j * best_t * two_pi_f)))) / denom
    return float(max(0.0, 1.0 - min(ov, 1.0)))


def continuous_tc_multimode_l2_mismatch(modes_a, modes_b, dt, mass=None, f_lo=10.0):
    """Exact continuous-t_c sky-averaged l=2 (m=-2..+2) mismatch."""
    n = len(modes_a[2])
    win = s2.tukey(n, 0.1)
    freqs = np.fft.fftfreq(n, dt)
    af = np.abs(freqs)
    if mass is None:
        w = np.where(af > 0.0, 1.0, 0.0)
    else:
        f_phys = af / (mass * s2.MSUN_S)
        psd = s2.psd_aligo(np.maximum(f_phys, 1.0))
        w = np.where(f_phys >= f_lo, 1.0 / psd, 0.0)
    na, nb = 0.0, 0.0
    cross = np.zeros(n, dtype=np.complex128)
    for m in (-2, -1, 0, 1, 2):
        fa = np.fft.fft(modes_a[m] * win)
        fb = np.fft.fft(modes_b[m] * win)
        na += float(np.sum(w * (np.abs(fa) ** 2)))
        nb += float(np.sum(w * (np.abs(fb) ** 2)))
        cross += w * fa * np.conj(fb)
    denom = np.sqrt(max(na * nb, 1e-300))
    xc = np.abs(np.fft.ifft(cross) * n)
    k0 = int(np.argmax(xc))
    best_t = (k0 if k0 <= n // 2 else k0 - n) * dt
    two_pi_f = 2.0 * np.pi * freqs
    for span in (dt, 0.15 * dt, 0.02 * dt):
        ts_try = np.linspace(best_t - span, best_t + span, 17)
        vals = np.abs(np.sum(cross[None, :] * np.exp(1j * ts_try[:, None] * two_pi_f[None, :]), axis=1))
        best_t = float(ts_try[int(np.argmax(vals))])
    ov = float(np.abs(np.sum(cross * np.exp(1j * best_t * two_pi_f)))) / denom
    return float(max(0.0, 1.0 - min(ov, 1.0)))


def eval_waveform_mismatch(sid, cat_id, src_lv_idx, dtau_shape_tok, dth_tok, win_bound, dt=0.5):
    """Evaluate exact continuous-t_c GW mismatch against unseen Lev_2 (flat and aLIGO M=100)."""
    d = np.load(DATA_DIR / f"{sid.replace(':', '_')}.npz")
    ts = d["t"]
    levs = [int(x) for x in d["levs"]]
    lv_src = levs[src_lv_idx]
    lv_hi = levs[-1]
    t0, t1, t_pk_hi = float(win_bound[0]), float(win_bound[1]), float(win_bound[2])
    tg = np.arange(t0, t1, dt)
    t_tok = np.linspace(t0, t1, len(dtau_shape_tok))

    n2_src = np.sqrt(sum(np.abs(d[f"cor_L{lv_src}_l2_m{m}"]) ** 2 for m in (-2, -1, 0, 1, 2)))
    t_pk_src = float(ts[int(np.argmax(n2_src))])
    dt_pk_src = t_pk_src - t_pk_hi

    dtau_g = np.interp(tg, t_tok, dtau_shape_tok.astype(np.float64))
    ipk_g = int(np.argmin(np.abs(tg - t_pk_hi)))
    dtau_g = dtau_g - dtau_g[ipk_g]
    tau = enforce_monotone_tau(tg, dtau_g, dt_pk_src, float(ts[0]), float(ts[-1]))

    if cat_id != 3:
        h_src = d[f"ine_L{lv_src}_l2_m2"].astype(np.complex128)
        h_hi = d[f"ine_L{lv_hi}_l2_m2"].astype(np.complex128)
        h_hi_g = np.interp(tg, ts, h_hi.real) + 1j * np.interp(tg, ts, h_hi.imag)
        hm = s2.apply_clock(ts, h_src, tg, tau)
        mm_flat = continuous_tc_mismatch(hm, h_hi_g, dt)
        mm_m100 = continuous_tc_mismatch(hm, h_hi_g, dt, mass=100.0)
        return mm_flat, mm_m100
    else:
        q_sc, cor_sc = canonicalize_corot(ts, d[f"q_L{lv_src}"], {m: d[f"cor_L{lv_src}_l2_m{m}"] for m in (-2, -1, 0, 1, 2)})
        q_w = interp_q(ts, q_sc, tau)
        cor_w = np.column_stack([
            np.interp(tau, ts, cor_sc[:, i].real) + 1j * np.interp(tau, ts, cor_sc[:, i].imag)
            for i in range(5)
        ])
        dth_g = np.column_stack([np.interp(tg, t_tok, dth_tok[:, k].astype(np.float64)) for k in range(3)])
        q_corr = rpdmb.quat_mul(q_w, rpdmb.quat_exp_vec(0.5 * dth_g))
        h_in = np.einsum("nij,nj->ni", rpdmb.wigner_D_l(rpdmb.quat_conj(q_corr), 2), cor_w)
        ine_m = {m: h_in[:, i] for i, m in enumerate((-2, -1, 0, 1, 2))}
        ine_hi = {m: np.interp(tg, ts, d[f"ine_L{lv_hi}_l2_m{m}"].real) + 1j * np.interp(tg, ts, d[f"ine_L{lv_hi}_l2_m{m}"].imag) for m in (-2, -1, 0, 1, 2)}
        mm_flat = continuous_tc_multimode_l2_mismatch(ine_m, ine_hi, dt)
        mm_m100 = continuous_tc_multimode_l2_mismatch(ine_m, ine_hi, dt, mass=100.0)
        return mm_flat, mm_m100


def eval_fine_only_gp_baseline(sids, cats, thetas, win_bounds, tr_idx, te_idx, dt=0.5):
    """Strict NRSur-style Peak-Aligned Fine-Only GP baseline (zero coarse query at test time!).
    Interpolates fine Lev_2 (log|h_22|, unwrapped phi_22) directly from physical theta."""
    # Pre-extract fine (2,2) amplitude & unwrapped phase on common relative grid tau_rel in [-1200, +60]
    u_rel = np.arange(-1200.0, 60.0, 2.0)  # 630 pts
    amp_all = np.zeros((len(sids), len(u_rel)))
    ph_all = np.zeros((len(sids), len(u_rel)))
    for i, sid in enumerate(sids):
        d = np.load(DATA_DIR / f"{sid.replace(':', '_')}.npz")
        ts = d["t"]
        lv_hi = int(d["levs"][-1])
        t_pk = float(win_bounds[i, 2])
        h = d[f"ine_L{lv_hi}_l2_m2"].astype(np.complex128)
        hg = np.interp(np.clip(t_pk + u_rel, ts[0], ts[-1]), ts, h.real) + 1j * np.interp(np.clip(t_pk + u_rel, ts[0], ts[-1]), ts, h.imag)
        amp_all[i] = np.abs(hg)
        ph = np.unwrap(np.angle(hg))
        # Pin phase at merger peak u_rel = 0
        ipk = int(np.argmin(np.abs(u_rel)))
        ph_all[i] = ph - ph[ipk]

    mm_flat = np.full(len(te_idx), np.nan)
    mm_m100 = np.full(len(te_idx), np.nan)
    # Fit per-category multi-output GP on physical parameters theta[:11]
    for c_id in (0, 1, 2):  # non-precessing (2,2) modes
        tr_c = [i for i in tr_idx if cats[i] == c_id]
        te_c = [k for k, i in enumerate(te_idx) if cats[i] == c_id]
        if len(tr_c) < 3 or not te_c:
            continue
        Xtr = thetas[tr_c, :11]
        Xte = thetas[[te_idx[k] for k in te_c], :11]
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        Xtr_n, Xte_n = (Xtr - mu) / sd, (Xte - mu) / sd
        # Predict amplitude & phase curves via LOO-tuned RBF GP
        A_pred = multi_gp_predict(Xtr_n, amp_all[tr_c], Xte_n)
        P_pred = multi_gp_predict(Xtr_n, ph_all[tr_c], Xte_n)
        for j, k in enumerate(te_c):
            idx = te_idx[k]
            d = np.load(DATA_DIR / f"{sids[idx].replace(':', '_')}.npz")
            ts = d["t"]
            lv_hi = int(d["levs"][-1])
            t0, t1, t_pk = float(win_bounds[idx, 0]), float(win_bounds[idx, 1]), float(win_bounds[idx, 2])
            tg = np.arange(max(t0, t_pk - 1200.0), min(t1, t_pk + 58.0), dt)
            h_hi = d[f"ine_L{lv_hi}_l2_m2"].astype(np.complex128)
            h_hi_g = np.interp(tg, ts, h_hi.real) + 1j * np.interp(tg, ts, h_hi.imag)
            h_pr = np.maximum(np.interp(tg - t_pk, u_rel, A_pred[j]), 0.0) * np.exp(1j * np.interp(tg - t_pk, u_rel, P_pred[j]))
            mm_flat[k] = asc.strain_mismatch(h_pr, h_hi_g, dt)
            mm_m100[k] = asc.strain_mismatch(h_pr, h_hi_g, dt, mass=100.0)
    return mm_flat, mm_m100


# ---------------------------------------------------------------------------
# 2. Strong Classical Baselines: LOO-CV Tuned Matérn-5/2 GP & Richardson
# ---------------------------------------------------------------------------

def matern52_kernel(X1, X2, ls):
    d2 = np.sum((X1[:, None, :] - X2[None, :, :]) ** 2, axis=-1)
    r = np.sqrt(np.maximum(d2, 0.0)) / max(ls, 1e-6)
    s5 = math.sqrt(5.0) * r
    return (1.0 + s5 + (5.0 / 3.0) * r * r) * np.exp(-s5)


def multi_gp_predict(X_tr, Y_tr, X_te, return_std=False):
    """Multi-output Matérn-5/2 GP with exact analytic LOO-CV hyperparameter selection (ls, noise)."""
    n = len(X_tr)
    y_mean = Y_tr.mean(axis=0, keepdims=True)
    y_std = Y_tr.std(axis=0, keepdims=True) + 1e-6
    Yn = (Y_tr - y_mean) / y_std

    best_score = 1e30
    best_params = (2.0, 1e-2)
    for ls in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
        K = matern52_kernel(X_tr, X_tr, ls)
        for noise in (1e-4, 3e-3, 3e-2, 1e-1, 3e-1, 1.0):
            Kn = K + noise * np.eye(n)
            try:
                L = np.linalg.cholesky(Kn)
                Kinv = np.linalg.solve(L.T, np.linalg.solve(L, np.eye(n)))
                alpha = Kinv @ Yn
                # Exact analytic LOO residual: r_loo = alpha / diag(Kinv)
                loo_err = alpha / np.maximum(np.diag(Kinv)[:, None], 1e-12)
                score = float(np.mean(loo_err ** 2))
                if score < best_score:
                    best_score = score
                    best_params = (ls, noise)
            except np.linalg.LinAlgError:
                continue

    ls, noise = best_params
    K = matern52_kernel(X_tr, X_tr, ls) + noise * np.eye(n)
    Ks = matern52_kernel(X_te, X_tr, ls)
    L = np.linalg.cholesky(K)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, Yn))
    pred_n = Ks @ alpha
    pred = pred_n * y_std + y_mean
    if not return_std:
        return pred
    v = np.linalg.solve(L, Ks.T)
    var_n = np.maximum(1.0 + noise - np.sum(v ** 2, axis=0), 1e-6)
    std = np.sqrt(var_n)[:, None] * y_std
    return pred, std


def fit_eval_richardson(dtau_01, dth_01, dtau_12, dth_12, cats, tr_idx, te_idx):
    """Cross-validated per-category linear Richardson extrapolation: Y_12 = alpha_cat * Y_01."""
    pred_dtau = np.zeros((len(te_idx), dtau_12.shape[1]), dtype=np.float32)
    pred_dth = np.zeros((len(te_idx), dth_12.shape[1], 3), dtype=np.float32)
    for c_id in range(4):
        tr_c = [i for i in tr_idx if cats[i] == c_id]
        te_c = [k for k, i in enumerate(te_idx) if cats[i] == c_id]
        if not te_c:
            continue
        x = dtau_01[tr_c].ravel()
        y = dtau_12[tr_c].ravel()
        # Robust Huber-like clipped least squares ratio
        denom = float(np.dot(x, x)) + 1e-8
        alpha = float(np.clip(np.dot(x, y) / denom, -0.5, 1.5))
        for k in te_c:
            pred_dtau[k] = alpha * dtau_01[te_idx[k]]
        if c_id == 3:
            xs = dth_01[tr_c].ravel()
            ys = dth_12[tr_c].ravel()
            a_s = float(np.clip(np.dot(xs, ys) / (float(np.dot(xs, xs)) + 1e-8), -0.5, 1.5))
            for k in te_c:
                pred_dth[k] = a_s * dth_01[te_idx[k]]
    return pred_dtau, pred_dth


# ---------------------------------------------------------------------------
# 3. Diagnostic-Conditioned In-Context Clock Transformer (IC-ClockFormer)
# ---------------------------------------------------------------------------

class ICClockFormer(nn.Module):
    """Physics-Informed Diagnostic-Conditioned In-Context Clock Transformer.

    Architecture:
      1. Temporal Self-Attention Encoder (2 TransformerEncoder layers, 4 heads):
         Reads each binary's N_T=64 waveform + (optional) coarse-ladder diagnostic sequence
         to detect periastron burst cadence, chirp acceleration, and precession nutation.
      2. In-Context Cross-Attention Retrieval over K fine training anchors:
         Query attends to K context simulations (key = encoded coarse/diag summary + theta,
         value = context target time-series curves + encoded context features), combining:
           - Non-parametric in-context attention prior over anchor clock/SO(3) curves,
           - Learned per-timestep diagnostic gate (physics-informed Richardson skip when diag present),
           - Temporal Transformer residual refinement,
           - Calibrated heteroscedastic uncertainty log_var(s) for Hybrid Direct-NR Active Fallback!
    """
    def __init__(self, seq_in_dim, meta_dim, n_t=64, out_dim=4, d_model=64, n_heads=4, n_layers=2, use_diag_skip=True):
        super().__init__()
        self.n_t = n_t
        self.out_dim = out_dim
        self.d_model = d_model
        self.use_diag_skip = use_diag_skip

        self.seq_proj = nn.Linear(seq_in_dim, d_model)
        self.meta_proj = nn.Sequential(
            nn.Linear(meta_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, n_t, d_model) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=0.12, activation="gelu", batch_first=True, norm_first=True
        )
        self.temporal_enc = nn.TransformerEncoder(enc_layer, num_layers=n_layers)

        # Attention pooling from (B, T, d) -> (B, d)
        self.pool_q = nn.Linear(d_model, 1)

        # In-Context Cross-Attention (query global+meta vs K context anchors)
        self.ctx_key = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.LayerNorm(d_model))
        self.q_key = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.LayerNorm(d_model))
        self.ctx_val_emb = nn.Sequential(nn.Linear(d_model + n_t * out_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.ctx_attn_scale = 1.0 / math.sqrt(d_model)

        # Per-timestep decoder combining temporal tokens + in-context summary -> (mean_resid, gate, prior_w, log_var)
        self.dec_norm = nn.LayerNorm(d_model * 2)
        self.dec_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model, out_dim * 4),  # [residual, diag_gate, prior_gate, log_var]
        )
        # Safe conservative init: zero residual, small learned gates so easy cases are never degraded!
        nn.init.zeros_(self.dec_head[-1].weight)
        nn.init.zeros_(self.dec_head[-1].bias)
        with torch.no_grad():
            self.dec_head[-1].bias[out_dim : 2 * out_dim] = 0.15   # diag_gate (linear)
            self.dec_head[-1].bias[2 * out_dim : 3 * out_dim] = -1.5  # sigmoid(-1.5) ~ 0.18 prior_gate
            self.dec_head[-1].bias[3 * out_dim :] = -1.5           # log_var

    def encode_runs(self, seq, meta):
        # seq: (N, T, seq_in_dim), meta: (N, meta_dim)
        m_emb = self.meta_proj(meta)  # (N, d)
        h = self.seq_proj(seq) + m_emb.unsqueeze(1) + self.pos_emb
        h = self.temporal_enc(h)  # (N, T, d)
        w = torch.softmax(self.pool_q(h), dim=1)  # (N, T, 1)
        g = torch.sum(w * h, dim=1)  # (N, d)
        key_feat = torch.cat([g, m_emb], dim=-1)  # (N, 2d)
        return h, g, key_feat

    def forward(self, q_seq, q_meta, q_diag_skip, ctx_seq, ctx_meta, ctx_y):
        """
        q_seq:       (B, T, seq_in_dim)
        q_meta:      (B, meta_dim)
        q_diag_skip: (B, T, out_dim)  -- coarse diagnostic curve (zeros if single-coarse regime)
        ctx_seq:     (B, K, T, seq_in_dim)
        ctx_meta:    (B, K, meta_dim)
        ctx_y:       (B, K, T, out_dim)
        """
        B, K, T, _ = ctx_seq.shape
        q_h, q_g, q_kf = self.encode_runs(q_seq, q_meta)  # (B, T, d), (B, d), (B, 2d)
        c_h, c_g, c_kf = self.encode_runs(ctx_seq.reshape(B * K, T, -1), ctx_meta.reshape(B * K, -1))
        c_g = c_g.reshape(B, K, self.d_model)
        c_kf = c_kf.reshape(B, K, self.d_model * 2)

        # In-context attention weights over the K anchors
        qk = self.q_key(q_kf)  # (B, d)
        ck = self.ctx_key(c_kf)  # (B, K, d)
        logits = torch.einsum("bd,bkd->bk", qk, ck) * self.ctx_attn_scale  # (B, K)
        attn = torch.softmax(logits, dim=-1)  # (B, K)

        # Non-parametric in-context curve prior!
        y_prior = torch.einsum("bk,bktc->btc", attn, ctx_y)  # (B, T, out_dim)

        # Context value summary
        cv_in = torch.cat([c_g, ctx_y.reshape(B, K, T * self.out_dim)], dim=-1)
        cv = self.ctx_val_emb(cv_in)  # (B, K, d)
        ctx_summary = torch.einsum("bk,bkd->bd", attn, cv)  # (B, d)

        # Per-timestep fusion
        dec_in = self.dec_norm(torch.cat([q_h, ctx_summary.unsqueeze(1).expand(-1, T, -1)], dim=-1))
        out = self.dec_head(dec_in)  # (B, T, 4*out_dim)
        resid = out[..., :self.out_dim]
        diag_gate = torch.tanh(out[..., self.out_dim : 2 * self.out_dim]) * 1.5
        prior_gate = torch.sigmoid(out[..., 2 * self.out_dim : 3 * self.out_dim])
        log_var = torch.clamp(out[..., 3 * self.out_dim :], -6.0, 4.0)

        if self.use_diag_skip:
            pred = diag_gate * q_diag_skip + prior_gate * y_prior + resid
        else:
            pred = prior_gate * y_prior + resid

        # Pin clock channel (ch 0) smoothly to 0 at merger peak index (idx ~ 61 of 64)
        ipk = int(0.96 * (T - 1))
        pred_clk = pred[..., 0:1] - pred[:, ipk : ipk + 1, 0:1]
        pred = torch.cat([pred_clk, pred[..., 1:]], dim=-1)
        return pred, log_var


def retrieve_topk_context(meta_norm, cats, pool_idx, query_idx, K=8, exclude_self=True):
    """Retrieve K nearest neighbors from pool_idx (prioritizing same category, strictly leak-free!)."""
    out = np.zeros((len(query_idx), K), dtype=np.int64)
    pool_idx = np.asarray(pool_idx)
    for qi, idx in enumerate(query_idx):
        cand = pool_idx[pool_idx != idx] if exclude_self else pool_idx
        diff = meta_norm[cand] - meta_norm[idx]
        dist = np.sum(diff ** 2, axis=-1)
        # Prefer same physics regime (adds soft penalty to different regime)
        dist = dist + np.where(cats[cand] == cats[idx], 0.0, 25.0)
        order = np.argsort(dist)[:K]
        out[qi] = cand[order]
    return out


def train_ic_clockformer_fold(
    seq_all, meta_all, diag_skip_all, y_all, cats, tr_idx, te_idx,
    use_diag_skip=True, K=8, n_seeds=3, epochs=260, device="cuda"
):
    """Train a 3-seed ensemble of ICClockFormer strictly on tr_idx and predict on te_idx."""
    # Fit normalization STRICTLY on tr_idx (zero leakage!)
    seq_mu = seq_all[tr_idx].mean(axis=(0, 1), keepdims=True)
    seq_sd = seq_all[tr_idx].std(axis=(0, 1), keepdims=True) + 1e-5
    seq_n = (seq_all - seq_mu) / seq_sd

    meta_mu = meta_all[tr_idx].mean(axis=0, keepdims=True)
    meta_sd = meta_all[tr_idx].std(axis=0, keepdims=True) + 1e-5
    meta_n = (meta_all - meta_mu) / meta_sd

    # Robust target scaling per channel (80th percentile of |y|, immune to 1 outlier blowing up scale!)
    y_sd = np.maximum(np.percentile(np.abs(y_all[tr_idx]), 85, axis=(0, 1), keepdims=True), 1e-3)
    # Clip extreme training targets only for stable normalization (eval is always unclipped exact waveform!)
    y_n = np.clip(y_all / y_sd, -8.0, 8.0)
    skip_n = np.clip(diag_skip_all / y_sd, -8.0, 8.0)

    # Time weights: emphasize late inspiral & merger (higher GW SNR!)
    T = seq_all.shape[1]
    t_w = np.linspace(0.5, 2.0, T, dtype=np.float32)
    t_w_t = torch.tensor(t_w, device=device).view(1, T, 1)

    seq_t = torch.tensor(seq_n, dtype=torch.float32, device=device)
    meta_t = torch.tensor(meta_n, dtype=torch.float32, device=device)
    skip_t = torch.tensor(skip_n, dtype=torch.float32, device=device)
    y_t = torch.tensor(y_n, dtype=torch.float32, device=device)
    cats_t = torch.tensor(cats, dtype=torch.long, device=device)

    tr_ctx_idx = retrieve_topk_context(meta_n, cats, tr_idx, tr_idx, K=K, exclude_self=True)
    te_ctx_idx = retrieve_topk_context(meta_n, cats, tr_idx, te_idx, K=K, exclude_self=False)
    tr_idx_t = torch.tensor(tr_idx, dtype=torch.long, device=device)
    te_idx_t = torch.tensor(te_idx, dtype=torch.long, device=device)
    tr_ctx_t = torch.tensor(tr_ctx_idx, dtype=torch.long, device=device)
    te_ctx_t = torch.tensor(te_ctx_idx, dtype=torch.long, device=device)

    preds_ens = []
    vars_ens = []
    for seed in range(n_seeds):
        torch.manual_seed(1000 + seed * 37)
        np.random.seed(1000 + seed * 37)
        model = ICClockFormer(
            seq_in_dim=seq_all.shape[-1],
            meta_dim=meta_all.shape[-1],
            n_t=T,
            out_dim=y_all.shape[-1],
            d_model=64,
            n_heads=4,
            n_layers=2,
            use_diag_skip=use_diag_skip,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

        model.train()
        for ep in range(epochs):
            # Mild context dropout / random permutation during training to prevent memorization
            perm = torch.randperm(len(tr_idx), device=device)
            q_i = tr_idx_t[perm]
            c_i = tr_ctx_t[perm]
            # Slight input noise augmentation on waveform tokens
            q_seq_in = seq_t[q_i] + 0.03 * torch.randn_like(seq_t[q_i])
            pred, log_var = model(q_seq_in, meta_t[q_i], skip_t[q_i], seq_t[c_i], meta_t[c_i], y_t[c_i])
            tgt = y_t[q_i]
            # Mask SO(3) channels (1..3) to only precessing runs (cat == 3)
            ch_mask = torch.ones_like(tgt)
            non_prec = (cats_t[q_i] != 3).view(-1, 1, 1)
            ch_mask[..., 1:] = torch.where(non_prec, 0.0, 1.0)
            # Robust heteroscedastic Gaussian NLL + Huber loss + smoothness reg
            diff = pred - tgt
            nll = 0.5 * (torch.exp(-log_var) * (diff ** 2) + log_var)
            huber = F.smooth_l1_loss(pred, tgt, reduction="none", beta=0.5)
            w = t_w_t * ch_mask
            loss_main = torch.sum(w * (0.35 * nll + 0.65 * huber)) / (torch.sum(w) + 1e-6)
            # Second-difference smoothness penalty (allows eccentric oscillations while suppressing jitter)
            d2 = pred[:, 2:, :] - 2.0 * pred[:, 1:-1, :] + pred[:, :-2, :]
            loss_smooth = 0.05 * torch.mean(d2 ** 2)
            loss = loss_main + loss_smooth

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            p_te, lv_te = model(
                seq_t[te_idx_t], meta_t[te_idx_t], skip_t[te_idx_t],
                seq_t[te_ctx_t], meta_t[te_ctx_t], y_t[te_ctx_t]
            )
            preds_ens.append(p_te.cpu().numpy() * y_sd)
            vars_ens.append(np.exp(lv_te.cpu().numpy()) * (y_sd ** 2))

    preds_ens = np.stack(preds_ens, axis=0)  # (S, B, T, C)
    mean_pred = np.mean(preds_ens, axis=0)
    # Total predictive variance = aleatoric (mean predicted var) + epistemic (ensemble var)!
    total_std = np.sqrt(np.mean(vars_ens, axis=0) + np.var(preds_ens, axis=0))
    return mean_pred, total_std


# ---------------------------------------------------------------------------
# 4. Run Complete 5-Fold Stratified Benchmark across BOTH Regimes!
# ---------------------------------------------------------------------------

def summarize_table(title, methods_flat, methods_m100, cats):
    print("\n" + "=" * 108)
    print(title)
    print("=" * 108)
    mnames = list(methods_flat.keys())
    for cid, cname in enumerate(CAT_NAMES):
        idx = np.where(cats == cid)[0]
        print(f"\n[{cname.upper()}] (N={len(idx)}, out-of-sample 5-fold CV)")
        print(f"  {'Method':34s} | {'Flat med':>10s} | {'Flat 90%':>10s} | {'M100 med':>10s} | {'M100 90%':>10s} | {'<5.6e-4':>8s}")
        print("  " + "-" * 96)
        for m in mnames:
            vf = methods_flat[m][idx]
            va = methods_m100[m][idx]
            ok = ~np.isnan(vf)
            if not np.any(ok):
                continue
            vf, va = vf[ok], va[ok]
            n_pass = int(np.sum(va < 5.6e-4))
            print(f"  {m:34s} | {np.median(vf):10.3e} | {np.quantile(vf,0.9):10.3e} | {np.median(va):10.3e} | {np.quantile(va,0.9):10.3e} | {n_pass:3d}/{len(va):<3d}")


def main():
    t_start = time.time()
    device = "cpu"
    if torch.cuda.is_available():
        try:
            _ = (torch.zeros(4, device="cuda") + 1.0).sum().item()
            device = "cuda"
        except Exception:
            device = "cpu"
    if device == "cpu":
        torch.set_num_threads(min(16, torch.get_num_threads()))
    print(f"Running IC-ClockFormer vs Clock-GP Benchmark on device={device} (torch {torch.__version__})")

    data = np.load(AUDIT_ROOT / "ml_dataset_120.npz", allow_pickle=True)
    sids = data["sids"]
    cats = data["cats"]
    thetas = data["thetas"]
    levs = data["levs"]
    win_bounds = data["win_bounds"]
    X_wf_L0 = data["X_wf_L0"]
    X_wf_L1 = data["X_wf_L1"]
    c01, c12, c02 = data["c01"], data["c12"], data["c02"]
    dtau01_e, dtau12_e, dtau02_e = data["dtau01_exact"], data["dtau12_exact"], data["dtau02_exact"]
    dtau01_p, dtau12_p, dtau02_p = data["dtau01_poly"], data["dtau12_poly"], data["dtau02_poly"]
    so3_c01, so3_c12, so3_c02 = data["so3_c01"], data["so3_c12"], data["so3_c02"]
    dth01, dth12, dth02 = data["dth01"], data["dth12"], data["dth02"]

    N, T, _ = X_wf_L0.shape
    cat_oh = np.eye(4, dtype=np.float32)[cats]
    # Global metadata: theta(12) + levs(3) + dlevs(2) + cat_oh(4) = 21 dims
    dlev = np.column_stack([levs[:, 1] - levs[:, 0], levs[:, 2] - levs[:, 1]]).astype(np.float32)
    meta_all = np.concatenate([thetas, levs, dlev, cat_oh], axis=1)
    # Parameter-only vector for GP: theta(12) + levs(3) + dlev(2) = 17 dims
    X_param = np.concatenate([thetas, levs, dlev], axis=1)

    # Legendre basis on N_T = 64 tokens to convert predicted deg=3 GP coeffs -> N_T clock curves
    x_tok = np.linspace(-1.0, 1.0, T)
    B_tok = s2.legendre_basis(x_tok, 3)  # (4, T)

    # Build strict 5-fold stratified CV splits (6 per category per fold = 24 test / 96 train)
    folds = [[] for _ in range(5)]
    for cid in range(4):
        idx_c = np.where(cats == cid)[0]
        rng = np.random.default_rng(42 + cid)
        idx_c = rng.permutation(idx_c)
        for k, ix in enumerate(idx_c):
            folds[k % 5].append(int(ix))
    folds = [np.array(sorted(f), dtype=np.int64) for f in folds]

    # Storage for Regime I (Single Coarse: Lev_0 -> Lev_2)
    r1_names = [
        "1. Raw Coarse Lev_0 (pk-al)",
        "2. Fine-only GP (NRSur-style)",
        "3. Param-only Clock-GP (deg3)",
        "4. IC-ClockFormer (Single-Coarse)",
        "Oracle (Exact Phase+SO3 Ceiling)",
    ]
    r1_flat = {m: np.full(N, np.nan) for m in r1_names}
    r1_m100 = {m: np.full(N, np.nan) for m in r1_names}
    r1_unc = np.zeros(N)

    # Storage for Regime II (Coarse-Ladder Diag: Lev_0 + Lev_1 -> Lev_2)
    r2_names = [
        "1. Raw Medium Lev_1 (pk-al)",
        "2. Naive Richardson Scaling",
        "3. Param-only Clock-GP (deg3)",
        "4. Diag-Clock-GP (deg3 + c01)",
        "5. Diag-TS-GP (Full 64-pt + d01)",
        "6. IC-ClockFormer-Diag (Ours)",
        "Oracle (Exact Phase+SO3 Ceiling)",
    ]
    r2_flat = {m: np.full(N, np.nan) for m in r2_names}
    r2_m100 = {m: np.full(N, np.nan) for m in r2_names}
    r2_unc = np.zeros(N)
    r2_zscores = []

    # Prepare sequence inputs for Transformer
    # Regime I sequence: X_wf_L0 (6) + cat_oh broadcast (4) = 10 channels
    cat_seq = np.repeat(cat_oh[:, None, :], T, axis=1)
    seq_r1 = np.concatenate([X_wf_L0, cat_seq], axis=-1).astype(np.float32)
    y_r1 = np.concatenate([dtau02_e[:, :, None], dth02], axis=-1).astype(np.float32)
    skip_r1 = np.zeros_like(y_r1)

    # Regime II sequence: X_wf_L1 (6) + dtau01_e (1) + dth01 (3) + cat_oh (4) = 14 channels
    diag_r2 = np.concatenate([dtau01_e[:, :, None], dth01], axis=-1).astype(np.float32)
    seq_r2 = np.concatenate([X_wf_L1, diag_r2, cat_seq], axis=-1).astype(np.float32)
    y_r2 = np.concatenate([dtau12_e[:, :, None], dth12], axis=-1).astype(np.float32)

    for fi in range(5):
        te_idx = folds[fi]
        tr_idx = np.setdiff1d(np.arange(N), te_idx)
        print(f"  Fold {fi+1}/5: train={len(tr_idx)}, test={len(te_idx)} ...")

        # ----- REGIME I (Single Coarse: Lev_0 -> Lev_2) -----
        # (2) Fine-only GP baseline
        f_fl, f_m100 = eval_fine_only_gp_baseline(sids, cats, thetas, win_bounds, tr_idx, te_idx)
        r1_flat["2. Fine-only GP (NRSur-style)"][te_idx] = f_fl
        r1_m100["2. Fine-only GP (NRSur-style)"][te_idx] = f_m100

        # (3) Param-only Clock-GP (per-category for strongest possible GP!)
        gp1_dtau = np.zeros((len(te_idx), T), dtype=np.float32)
        gp1_dth = np.zeros((len(te_idx), T, 3), dtype=np.float32)
        for cid in range(4):
            tr_c = [i for i in tr_idx if cats[i] == cid]
            te_c = [k for k, i in enumerate(te_idx) if cats[i] == cid]
            mu, sd = X_param[tr_c].mean(0), X_param[tr_c].std(0) + 1e-6
            Xtr_n, Xte_n = (X_param[tr_c] - mu) / sd, (X_param[[te_idx[k] for k in te_c]] - mu) / sd
            # Predict deg=3 Legendre coeffs c_02[1:] (shape) and convert to T curve!
            c_pred = multi_gp_predict(Xtr_n, c02[tr_c], Xte_n)
            for j, k in enumerate(te_c):
                gp1_dtau[k] = (c_pred[j] @ B_tok).astype(np.float32)
            if cid == 3:
                s_pred = multi_gp_predict(Xtr_n, so3_c02[tr_c].reshape(len(tr_c), 12), Xte_n).reshape(-1, 3, 4)
                for j, k in enumerate(te_c):
                    gp1_dth[k] = (s_pred[j] @ B_tok).T.astype(np.float32)

        # (4) IC-ClockFormer (Single-Coarse)
        ic1_pred, ic1_std = train_ic_clockformer_fold(
            seq_r1, meta_all, skip_r1, y_r1, cats, tr_idx, te_idx,
            use_diag_skip=False, K=8, n_seeds=3, epochs=240, device=device
        )

        for k, idx in enumerate(te_idx):
            cid = int(cats[idx])
            z_clk = np.zeros(T, dtype=np.float32)
            z_dth = np.zeros((T, 3), dtype=np.float32)
            r1_flat["1. Raw Coarse Lev_0 (pk-al)"][idx], r1_m100["1. Raw Coarse Lev_0 (pk-al)"][idx] = eval_waveform_mismatch(sids[idx], cid, 0, z_clk, z_dth, win_bounds[idx])
            r1_flat["3. Param-only Clock-GP (deg3)"][idx], r1_m100["3. Param-only Clock-GP (deg3)"][idx] = eval_waveform_mismatch(sids[idx], cid, 0, gp1_dtau[k], gp1_dth[k], win_bounds[idx])
            r1_flat["4. IC-ClockFormer (Single-Coarse)"][idx], r1_m100["4. IC-ClockFormer (Single-Coarse)"][idx] = eval_waveform_mismatch(sids[idx], cid, 0, ic1_pred[k, :, 0], ic1_pred[k, :, 1:], win_bounds[idx])
            r1_flat["Oracle (Exact Phase+SO3 Ceiling)"][idx], r1_m100["Oracle (Exact Phase+SO3 Ceiling)"][idx] = eval_waveform_mismatch(sids[idx], cid, 0, dtau02_e[idx], dth02[idx], win_bounds[idx])
            r1_unc[idx] = float(np.mean(ic1_std[k, :, 0])) if cid != 3 else float(np.mean(ic1_std[k, :, 1:]))

        # ----- REGIME II (Coarse-Ladder Diag: Lev_0 + Lev_1 -> Lev_2) -----
        # (2) Naive Richardson Scaling
        rich_dtau, rich_dth = fit_eval_richardson(dtau01_e, dth01, dtau12_e, dth12, cats, tr_idx, te_idx)

        # (3) Param-only Clock-GP, (4) Diag-Clock-GP (deg3), (5) Diag-TS-GP (Full 64-pt!)
        gp2_p_dtau = np.zeros((len(te_idx), T), dtype=np.float32)
        gp2_p_dth = np.zeros((len(te_idx), T, 3), dtype=np.float32)
        gp2_d_dtau = np.zeros((len(te_idx), T), dtype=np.float32)
        gp2_d_dth = np.zeros((len(te_idx), T, 3), dtype=np.float32)
        gp2_ts_dtau = np.zeros((len(te_idx), T), dtype=np.float32)
        gp2_ts_dth = np.zeros((len(te_idx), T, 3), dtype=np.float32)

        # Build diagnostic feature matrix for GP: X_param + c01(4) + summary of dtau01_e(8) + so3_c01(12)
        dtau01_sub = dtau01_e[:, ::8]  # 8 coarse time samples
        X_diag_gp = np.concatenate([X_param, c01, dtau01_sub, so3_c01.reshape(N, 12)], axis=1)

        for cid in range(4):
            tr_c = [i for i in tr_idx if cats[i] == cid]
            te_c = [k for k, i in enumerate(te_idx) if cats[i] == cid]
            # Param-only GP
            mu, sd = X_param[tr_c].mean(0), X_param[tr_c].std(0) + 1e-6
            Xp_tr, Xp_te = (X_param[tr_c] - mu) / sd, (X_param[[te_idx[k] for k in te_c]] - mu) / sd
            cp = multi_gp_predict(Xp_tr, c12[tr_c], Xp_te)
            for j, k in enumerate(te_c):
                gp2_p_dtau[k] = (cp[j] @ B_tok).astype(np.float32)
            # Diag-GP (deg=3) AND Diag-TS-GP (full 64-pt!)
            mud, sdd = X_diag_gp[tr_c].mean(0), X_diag_gp[tr_c].std(0) + 1e-6
            Xd_tr, Xd_te = (X_diag_gp[tr_c] - mud) / sdd, (X_diag_gp[[te_idx[k] for k in te_c]] - mud) / sdd
            cd = multi_gp_predict(Xd_tr, c12[tr_c], Xd_te)
            ts_d = multi_gp_predict(Xd_tr, dtau12_e[tr_c], Xd_te)
            for j, k in enumerate(te_c):
                gp2_d_dtau[k] = (cd[j] @ B_tok).astype(np.float32)
                gp2_ts_dtau[k] = ts_d[j].astype(np.float32)
            if cid == 3:
                sp = multi_gp_predict(Xp_tr, so3_c12[tr_c].reshape(len(tr_c), 12), Xp_te).reshape(-1, 3, 4)
                sd3 = multi_gp_predict(Xd_tr, so3_c12[tr_c].reshape(len(tr_c), 12), Xd_te).reshape(-1, 3, 4)
                ts_s = multi_gp_predict(Xd_tr, dth12[tr_c].reshape(len(tr_c), T * 3), Xd_te).reshape(-1, T, 3)
                for j, k in enumerate(te_c):
                    gp2_p_dth[k] = (sp[j] @ B_tok).T.astype(np.float32)
                    gp2_d_dth[k] = (sd3[j] @ B_tok).T.astype(np.float32)
                    gp2_ts_dth[k] = ts_s[j].astype(np.float32)

        # (6) IC-ClockFormer-Diag (Ours!)
        ic2_pred, ic2_std = train_ic_clockformer_fold(
            seq_r2, meta_all, diag_r2, y_r2, cats, tr_idx, te_idx,
            use_diag_skip=True, K=8, n_seeds=3, epochs=260, device=device
        )

        for k, idx in enumerate(te_idx):
            cid = int(cats[idx])
            z_clk = np.zeros(T, dtype=np.float32)
            z_dth = np.zeros((T, 3), dtype=np.float32)
            r2_flat["1. Raw Medium Lev_1 (pk-al)"][idx], r2_m100["1. Raw Medium Lev_1 (pk-al)"][idx] = eval_waveform_mismatch(sids[idx], cid, 1, z_clk, z_dth, win_bounds[idx])
            r2_flat["2. Naive Richardson Scaling"][idx], r2_m100["2. Naive Richardson Scaling"][idx] = eval_waveform_mismatch(sids[idx], cid, 1, rich_dtau[k], rich_dth[k], win_bounds[idx])
            r2_flat["3. Param-only Clock-GP (deg3)"][idx], r2_m100["3. Param-only Clock-GP (deg3)"][idx] = eval_waveform_mismatch(sids[idx], cid, 1, gp2_p_dtau[k], gp2_p_dth[k], win_bounds[idx])
            r2_flat["4. Diag-Clock-GP (deg3 + c01)"][idx], r2_m100["4. Diag-Clock-GP (deg3 + c01)"][idx] = eval_waveform_mismatch(sids[idx], cid, 1, gp2_d_dtau[k], gp2_d_dth[k], win_bounds[idx])
            r2_flat["5. Diag-TS-GP (Full 64-pt + d01)"][idx], r2_m100["5. Diag-TS-GP (Full 64-pt + d01)"][idx] = eval_waveform_mismatch(sids[idx], cid, 1, gp2_ts_dtau[k], gp2_ts_dth[k], win_bounds[idx])
            r2_flat["6. IC-ClockFormer-Diag (Ours)"][idx], r2_m100["6. IC-ClockFormer-Diag (Ours)"][idx] = eval_waveform_mismatch(sids[idx], cid, 1, ic2_pred[k, :, 0], ic2_pred[k, :, 1:], win_bounds[idx])
            r2_flat["Oracle (Exact Phase+SO3 Ceiling)"][idx], r2_m100["Oracle (Exact Phase+SO3 Ceiling)"][idx] = eval_waveform_mismatch(sids[idx], cid, 1, dtau12_e[idx], dth12[idx], win_bounds[idx])

            # Predictive UQ & calibration z-score
            if cid != 3:
                r2_unc[idx] = float(np.mean(ic2_std[k, :, 0]))
                z = np.abs(ic2_pred[k, :, 0] - dtau12_e[idx]) / np.maximum(ic2_std[k, :, 0], 1e-6)
                r2_zscores.extend(z.tolist())
            else:
                r2_unc[idx] = float(np.mean(ic2_std[k, :, 1:]))
                z = np.abs(ic2_pred[k, :, 1:] - dth12[idx]) / np.maximum(ic2_std[k, :, 1:], 1e-6)
                r2_zscores.extend(z.ravel().tolist())

    summarize_table("REGIME I — SINGLE COARSE LEVEL (Lev_0 -> Lev_2, ZERO Lev_1 Diagnostic)", r1_flat, r1_m100, cats)
    summarize_table("REGIME II — COARSE-LADDER DIAGNOSTIC EXTRAPOLATION (Lev_0 + Lev_1 -> Lev_2)", r2_flat, r2_m100, cats)

    # UQ Calibration & Hybrid Direct-NR Active Fallback Analysis!
    z_arr = np.array(r2_zscores)
    print("\n" + "=" * 108)
    print("HYBRID DIRECT-NR ACTIVE FALLBACK & UNCERTAINTY CALIBRATION (IC-ClockFormer-Diag, Regime II)")
    print("=" * 108)
    print(f"  Predictive UQ Calibration: 68% cov (|z|<1) = {100*np.mean(z_arr<1.0):.1f}% | 95% cov (|z|<2) = {100*np.mean(z_arr<2.0):.1f}% | med |z| = {np.median(z_arr):.2f}")
    mm_ic = r2_m100["6. IC-ClockFormer-Diag (Ours)"]
    # Normalize uncertainty within each category so fallback allocates fairly across regimes
    unc_norm = np.zeros(N)
    for cid in range(4):
        idx = np.where(cats == cid)[0]
        unc_norm[idx] = r2_unc[idx] / (np.median(r2_unc[idx]) + 1e-9)
    # Spearman correlation between predicted uncertainty and actual waveform mismatch!
    r_rank = np.corrcoef(np.argsort(np.argsort(unc_norm)), np.argsort(np.argsort(mm_ic)))[0, 1]
    print(f"  Rank correlation (predicted sigma vs true aLIGO M100 mismatch): rho = {r_rank:+.3f}")
    for frac in (0.0, 0.10, 0.20, 0.30):
        k_fb = int(round(frac * N))
        mm_hyb = mm_ic.copy()
        if k_fb > 0:
            worst_u = np.argsort(unc_norm)[-k_fb:]
            mm_hyb[worst_u] = 0.0  # Exact fine Lev_2 NR evaluated on flagged uncertain binaries!
        n_pass = int(np.sum(mm_hyb < 5.6e-4))
        print(f"  Fine-NR Fallback Budget {int(frac*100):2d}% ({k_fb:2d}/{N} runs) -> M100 med={np.median(mm_hyb):.3e} | 90%={np.quantile(mm_hyb,0.9):.3e} | 95%={np.quantile(mm_hyb,0.95):.3e} | <5.6e-4: {n_pass}/{N}")

    out_summary = {
        "wall_s": time.time() - t_start,
        "device": device,
        "cats": cats.tolist(),
        "r1_flat": {k: v.tolist() for k, v in r1_flat.items()},
        "r1_m100": {k: v.tolist() for k, v in r1_m100.items()},
        "r2_flat": {k: v.tolist() for k, v in r2_flat.items()},
        "r2_m100": {k: v.tolist() for k, v in r2_m100.items()},
        "r2_unc": r2_unc.tolist(),
        "uq_cov68": float(np.mean(z_arr < 1.0)),
        "uq_cov95": float(np.mean(z_arr < 2.0)),
        "uq_rank_corr": float(r_rank),
    }
    (AUDIT_ROOT / "benchmark_transformer_vs_gp_results.json").write_text(json.dumps(out_summary, indent=2))
    print(f"\nCompleted full 5-fold benchmark in {time.time() - t_start:.1f}s -> saved to benchmark_transformer_vs_gp_results.json")


if __name__ == "__main__":
    main()
