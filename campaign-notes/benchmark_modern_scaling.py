#!/usr/bin/env python3
"""Homogeneous Modern SXS v3.0.0 Scaling & Residual-Waveform Transformer Benchmark.

Tests TWO decisive ML-for-NR questions on 180 homogeneous modern (ID >= 2000, levs=(1,2,3)/(2,3,4))
3-Lev SXS simulations (60 Eccentric e > 0.03 + 120 Precessing 3D chi_p > 0.15):
  1. True Data-Scaling Law (N_train = 24 -> 60 -> 96 on Precessing; N_train = 24 -> 48 on Eccentric):
       Does IC-ClockFormer beat Param-Clock-GP and Diag-Clock-GP as N_train grows in 7D spin/ecc space?
  2. Direct Waveform-Residual Transformer (Clock + Residual delta_logA(u), delta_phi(u)):
       On Eccentric waveforms where deg=3 polynomial clocks hit a periastron-advance floor,
       does predicting the non-polynomial phase & amplitude residual directly from coarse waveform
       tokens + coarse-ladder residual (Lev_0 -> Lev_1) break through the polynomial clock ceiling?

Uses EXACT continuous-(t_c, phi_ref) LIGO/RIFT matched-filter mismatch (eliminating BOTH dt=0.5M
FFT quantization AND unobservable constant merger orbital-phase phi_ref nuisance!).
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
from build_ml_dataset import canonicalize_corot, interp_q, extract_wf_features
from benchmark_transformer_vs_gp import (
    continuous_tc_mismatch,
    continuous_tc_multimode_l2_mismatch,
    enforce_monotone_tau,
    multi_gp_predict,
    ICClockFormer,
    retrieve_topk_context,
)

AUDIT_ROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/sxs_audit")
DATA_DIR = AUDIT_ROOT / "dataset"
N_T = 64


def continuous_tc_phiref_precessing_mismatch(q_w, cor_w, dth_g, ine_hi, dt, mass=None):
    """Exact LIGO/RIFT precessing l=2 mismatch optimized over continuous (t_c, phi_ref).
    phi_ref is a constant body-frame z-rotation R_z(phi_ref) (unobservable initial orbital phase!)."""
    # Coarse 12-point scan over phi_ref in [-pi, pi] + 2-stage zoom to 0.002 rad precision!
    def eval_at(phi_ref):
        dth_try = dth_g.copy()
        dth_try[:, 2] += phi_ref
        q_corr = rpdmb.quat_mul(q_w, rpdmb.quat_exp_vec(0.5 * dth_try))
        h_in = np.einsum("nij,nj->ni", rpdmb.wigner_D_l(rpdmb.quat_conj(q_corr), 2), cor_w)
        ine_m = {m: h_in[:, i] for i, m in enumerate((-2, -1, 0, 1, 2))}
        return continuous_tc_multimode_l2_mismatch(ine_m, ine_hi, dt, mass=mass)

    # First coarse scan (12 angles covering [-pi, pi))
    grid = np.linspace(-np.pi, np.pi, 13)[:-1]
    vals = [eval_at(float(p)) for p in grid]
    best_p = float(grid[int(np.argmin(vals))])
    best_v = float(min(vals))
    for span in (np.pi / 6.0, np.pi / 24.0, np.pi / 96.0):
        pts = np.linspace(best_p - span, best_p + span, 7)
        vs = [eval_at(float(p)) for p in pts]
        j = int(np.argmin(vs))
        if vs[j] < best_v:
            best_v = float(vs[j])
            best_p = float(pts[j])
    return best_v


def build_modern_tensors():
    """Extract clean spike-free tensors for all 180 modern eccentric + precessing 3-Lev SXS runs."""
    cache_p = AUDIT_ROOT / "ml_modern_scaling.npz"
    manifest = json.loads((AUDIT_ROOT / "modern_scaling_manifest.json").read_text())
    print(f"Building ML tensors for {len(manifest)} homogeneous modern 3-Lev SXS runs...")
    t0_all = time.time()
    dt = 0.5

    sids, cats, thetas, levs_arr, win_bounds = [], [], [], [], []
    X_wf_L0, X_wf_L1 = [], []
    # For Eccentric: store deg=3 clock c + post-clock complex waveform residual (dlogA, dphi) on N_T=64!
    # For Precessing: store deg=3 orb clock c + phi_ref-removed time-varying SO(3) drift dth_drift(64, 3)!
    c01_l, c12_l, c02_l = [], [], []
    dtau01_l, dtau12_l, dtau02_l = [], [], []
    # Post-clock residual channels (3 channels: [dlogA, dphi_resid, 0] for ecc; [dth_x, dth_y, dth_z_drift] for prec!)
    res01_l, res12_l, res02_l = [], [], []
    so3_c01_l, so3_c12_l, so3_c02_l = [], [], []

    for rec in manifest:
        sid = rec["sid"]
        npz_p = DATA_DIR / f"{sid.replace(':', '_')}.npz"
        if not npz_p.exists():
            continue
        d = np.load(npz_p)
        ts = d["t"]
        levs = [int(x) for x in d["levs"]]
        if len(levs) < 3:
            continue
        lv0, lv1, lv2 = levs[0], levs[1], levs[-1]
        t_pk_hi = float(d["t_pk_hi"])
        t_pks = []
        for lv in (lv0, lv1, lv2):
            n2 = np.sqrt(sum(np.abs(d[f"cor_L{lv}_l2_m{m}"]) ** 2 for m in (-2, -1, 0, 1, 2)))
            t_pks.append(float(ts[int(np.argmax(n2))]))
        max_dt = max(abs(tp - t_pk_hi) for tp in t_pks)
        t0 = max(float(ts[0]) + max_dt + 15.0, t_pk_hi - 1800.0)
        t1 = min(float(ts[-1]) - max_dt - 15.0, t_pk_hi + 60.0)
        if t1 - t0 < 300.0:
            continue
        tg = np.arange(t0, t1, dt)
        t_tok = np.linspace(t0, t1, N_T)
        x_tok = 2.0 * (t_tok - tg[0]) / (tg[-1] - tg[0]) - 1.0
        B3_tok = s2.legendre_basis(x_tok, 3)

        q = float(rec["q"])
        eta = q / ((1.0 + q) ** 2)
        s1 = [float(x) for x in rec["s1"]]
        s2v = [float(x) for x in rec["s2"]]
        chi_eff = (q * s1[2] + s2v[2]) / (1.0 + q)
        s1p = float(np.hypot(s1[0], s1[1]))
        s2p = float(np.hypot(s2v[0], s2v[1]))
        chi_p = max(s1p, ((3.0 + 4.0 / q) / (4.0 + 3.0 / q)) * (1.0 / q) * s2p)
        ecc = float(rec["ecc"])
        theta = np.array([q, eta, s1[0], s1[1], s1[2], s2v[0], s2v[1], s2v[2], chi_eff, chi_p, ecc, np.log(t1 - t0)], dtype=np.float32)

        is_prec = (rec["category"] == "precessing")
        wf0 = extract_wf_features(d, lv0, np.clip(t_tok + (t_pks[0] - t_pk_hi), ts[0], ts[-1]))
        wf1 = extract_wf_features(d, lv1, np.clip(t_tok + (t_pks[1] - t_pk_hi), ts[0], ts[-1]))

        def fit_pair(lva, lvb):
            if not is_prec:
                ha = d[f"ine_L{lva}_l2_m2"].astype(np.complex128)
                hb = d[f"ine_L{lvb}_l2_m2"].astype(np.complex128)
                hbg = np.interp(tg, ts, hb.real) + 1j * np.interp(tg, ts, hb.imag)
                c3, phi0, tau3, hm3 = asc.fit_sxs_clock_strain(ts, ha, tg, hbg, deg=3, amp_weight=0.15)
                ipk = int(np.argmax(np.abs(hbg)))
                dt_pk = float((tau3 - tg)[ipk])
                dtau_tok = (c3 @ B3_tok - dt_pk).astype(np.float32)
                # Direct post-clock waveform residuals: dlogA(u) and dphi_resid(u) (pinned to 0 at merger peak!)
                dlogA = np.clip(np.log((np.abs(hbg) + 1e-6) / (np.abs(hm3) + 1e-6)), -1.5, 1.5)
                dphi = np.unwrap(np.angle(hbg / (hm3 + 1e-30)))
                dphi = dphi - dphi[ipk]
                res_tok = np.column_stack([
                    np.interp(t_tok, tg, dlogA),
                    np.interp(t_tok, tg, dphi),
                    np.zeros(N_T),
                ]).astype(np.float32)
                # Also fit deg=3 coeffs to res_tok for Diag-GP fairness!
                B3_g = s2.legendre_basis(2.0 * (tg - tg[0]) / (tg[-1] - tg[0]) - 1.0, 3)
                sc = np.zeros((3, 4), dtype=np.float32)
                sc[0] = np.linalg.lstsq(B3_g.T, dlogA, rcond=None)[0]
                sc[1] = np.linalg.lstsq(B3_g.T, dphi, rcond=None)[0]
                return c3.astype(np.float32), dtau_tok, res_tok, sc
            else:
                ms = np.array([-2, -1, 0, 1, 2])
                def get_orb(lv):
                    q = d[f"q_L{lv}"]
                    dq = np.gradient(q, ts, axis=0)
                    om = 2.0 * rpdmb.quat_mul(rpdmb.quat_conj(q), dq)[:, 1:]
                    phi = np.cumsum(np.linalg.norm(om, axis=1)) * (ts[1] - ts[0])
                    n2 = np.sqrt(sum(np.abs(d[f"cor_L{lv}_l2_m{m}"]) ** 2 for m in (-2, -1, 0, 1, 2)))
                    return n2 * np.exp(2j * phi), q

                hca, qa = get_orb(lva)
                hcb, qb = get_orb(lvb)
                hbg = np.interp(tg, ts, hcb.real) + 1j * np.interp(tg, ts, hcb.imag)
                c3, _, tau3, _ = asc.fit_sxs_clock_strain(ts, hca, tg, hbg, deg=3, amp_weight=0.25)
                ipk = int(np.argmax(np.abs(hbg)))
                dt_pk = float((tau3 - tg)[ipk])
                dtau_tok = (c3 @ B3_tok - dt_pk).astype(np.float32)

                q_ac, cor_ac = canonicalize_corot(ts, qa, {m: d[f"cor_L{lva}_l2_m{m}"] for m in (-2, -1, 0, 1, 2)})
                q_aw = interp_q(ts, q_ac, tau3)
                cor_aw = np.column_stack([np.interp(tau3, ts, cor_ac[:, i].real) + 1j * np.interp(tau3, ts, cor_ac[:, i].imag) for i in range(5)])
                cor_b_raw = np.column_stack([np.interp(tg, ts, d[f"cor_L{lvb}_l2_m{m}"].real) + 1j * np.interp(tg, ts, d[f"cor_L{lvb}_l2_m{m}"].imag) for m in (-2, -1, 0, 1, 2)])
                q_b_raw = interp_q(ts, qb, tg)
                b0 = 0.5 * float(np.angle(cor_aw[ipk, 4] / (cor_b_raw[ipk, 4] + 1e-30)))
                best_b = min((b0, b0 + np.pi), key=lambda b: float(np.linalg.norm(cor_b_raw * np.exp(1j * ms[None, :] * b) - cor_aw)))
                qz = rpdmb.quat_exp_vec(np.array([[0.0, 0.0, best_b / 2.0]]))
                q_bg = rpdmb.quat_mul(q_b_raw, np.repeat(qz, len(tg), axis=0))

                dq = rpdmb.quat_mul(rpdmb.quat_conj(q_aw), q_bg)
                if dq[ipk, 0] < 0.0: dq[ipk] = -dq[ipk]
                for i in range(ipk + 1, len(dq)):
                    if float(np.dot(dq[i], dq[i - 1])) < 0.0: dq[i] = -dq[i]
                for i in range(ipk - 1, -1, -1):
                    if float(np.dot(dq[i], dq[i + 1])) < 0.0: dq[i] = -dq[i]
                v = dq[:, 1:]; vn = np.linalg.norm(v, axis=1)
                ang = 2.0 * np.arctan2(vn, np.clip(dq[:, 0], -1.0, 1.0))
                dth = v * np.where(vn > 1e-12, ang / np.where(vn > 1e-12, vn, 1.0), 2.0)[:, None]
                # Remove unobservable constant merger-peak orientation dth[ipk] -> pure physical drift!
                dth_drift = dth - dth[ipk : ipk + 1, :]
                res_tok = np.column_stack([np.interp(t_tok, tg, dth_drift[:, k]) for k in range(3)]).astype(np.float32)
                B3_g = s2.legendre_basis(2.0 * (tg - tg[0]) / (tg[-1] - tg[0]) - 1.0, 3)
                sc = np.zeros((3, 4), dtype=np.float32)
                for k in range(3):
                    sc[k] = np.linalg.lstsq(B3_g.T, dth_drift[:, k], rcond=None)[0]
                return c3.astype(np.float32), dtau_tok, res_tok, sc

        c01, t01, r01, sc01 = fit_pair(lv0, lv1)
        c12, t12, r12, sc12 = fit_pair(lv1, lv2)
        c02, t02, r02, sc02 = fit_pair(lv0, lv2)

        sids.append(sid)
        cats.append(1 if is_prec else 0)  # 0 = eccentric, 1 = precessing
        thetas.append(theta)
        levs_arr.append([lv0, lv1, lv2])
        win_bounds.append([t0, t1, t_pk_hi])
        X_wf_L0.append(wf0); X_wf_L1.append(wf1)
        c01_l.append(c01); c12_l.append(c12); c02_l.append(c02)
        dtau01_l.append(t01); dtau12_l.append(t12); dtau02_l.append(t02)
        res01_l.append(r01); res12_l.append(r12); res02_l.append(r02)
        so3_c01_l.append(sc01); so3_c12_l.append(sc12); so3_c02_l.append(sc02)

    np.savez_compressed(
        cache_p,
        sids=np.array(sids), cats=np.array(cats, dtype=np.int64),
        thetas=np.stack(thetas), levs=np.array(levs_arr, dtype=np.float32),
        win_bounds=np.array(win_bounds, dtype=np.float64),
        X_wf_L0=np.stack(X_wf_L0), X_wf_L1=np.stack(X_wf_L1),
        c01=np.stack(c01_l), c12=np.stack(c12_l), c02=np.stack(c02_l),
        dtau01=np.stack(dtau01_l), dtau12=np.stack(dtau12_l), dtau02=np.stack(dtau02_l),
        res01=np.stack(res01_l), res12=np.stack(res12_l), res02=np.stack(res02_l),
        so3_c01=np.stack(so3_c01_l), so3_c12=np.stack(so3_c12_l), so3_c02=np.stack(so3_c02_l),
    )
    print(f"Built {len(sids)} modern 3-Lev runs (ecc={int(np.sum(np.array(cats)==0))}, prec={int(np.sum(np.array(cats)==1))}) in {time.time()-t0_all:.1f}s")
    return np.load(cache_p, allow_pickle=True)


def eval_modern_mismatch(sid, is_prec, src_lv_idx, dtau_tok, res_tok, win_bound, apply_resid=True, dt=0.5):
    d = np.load(DATA_DIR / f"{sid.replace(':', '_')}.npz")
    ts = d["t"]
    levs = [int(x) for x in d["levs"]]
    lv_src, lv_hi = levs[src_lv_idx], levs[-1]
    t0, t1, t_pk_hi = float(win_bound[0]), float(win_bound[1]), float(win_bound[2])
    tg = np.arange(t0, t1, dt)
    t_tok = np.linspace(t0, t1, len(dtau_tok))

    n2_src = np.sqrt(sum(np.abs(d[f"cor_L{lv_src}_l2_m{m}"]) ** 2 for m in (-2, -1, 0, 1, 2)))
    dt_pk_src = float(ts[int(np.argmax(n2_src))]) - t_pk_hi
    dtau_g = np.interp(tg, t_tok, dtau_tok.astype(np.float64))
    ipk_g = int(np.argmin(np.abs(tg - t_pk_hi)))
    dtau_g -= dtau_g[ipk_g]
    tau = enforce_monotone_tau(tg, dtau_g, dt_pk_src, float(ts[0]), float(ts[-1]))

    if not is_prec:
        h_src = d[f"ine_L{lv_src}_l2_m2"].astype(np.complex128)
        h_hi = d[f"ine_L{lv_hi}_l2_m2"].astype(np.complex128)
        h_hi_g = np.interp(tg, ts, h_hi.real) + 1j * np.interp(tg, ts, h_hi.imag)
        hm = s2.apply_clock(ts, h_src, tg, tau)
        if apply_resid:
            dlogA_g = np.clip(np.interp(tg, t_tok, res_tok[:, 0].astype(np.float64)), -1.0, 1.0)
            dphi_g = np.interp(tg, t_tok, res_tok[:, 1].astype(np.float64))
            hm = hm * np.exp(dlogA_g + 1j * dphi_g)
        return continuous_tc_mismatch(hm, h_hi_g, dt), continuous_tc_mismatch(hm, h_hi_g, dt, mass=100.0)
    else:
        q_sc, cor_sc = canonicalize_corot(ts, d[f"q_L{lv_src}"], {m: d[f"cor_L{lv_src}_l2_m{m}"] for m in (-2, -1, 0, 1, 2)})
        q_w = interp_q(ts, q_sc, tau)
        cor_w = np.column_stack([np.interp(tau, ts, cor_sc[:, i].real) + 1j * np.interp(tau, ts, cor_sc[:, i].imag) for i in range(5)])
        dth_g = np.column_stack([np.interp(tg, t_tok, res_tok[:, k].astype(np.float64)) for k in range(3)]) if apply_resid else np.zeros((len(tg), 3))
        ine_hi = {m: np.interp(tg, ts, d[f"ine_L{lv_hi}_l2_m{m}"].real) + 1j * np.interp(tg, ts, d[f"ine_L{lv_hi}_l2_m{m}"].imag) for m in (-2, -1, 0, 1, 2)}
        mm_f = continuous_tc_phiref_precessing_mismatch(q_w, cor_w, dth_g, ine_hi, dt, mass=None)
        mm_a = continuous_tc_phiref_precessing_mismatch(q_w, cor_w, dth_g, ine_hi, dt, mass=100.0)
        return mm_f, mm_a


def train_resid_former(seq_all, meta_all, skip_all, y_all, tr_idx, te_idx, use_diag_skip=True, K=8, n_seeds=3, epochs=260, device="cuda"):
    """Train a 3-seed ensemble of ICClockFormer specifically on one homogeneous regime."""
    seq_mu = seq_all[tr_idx].mean(axis=(0, 1), keepdims=True)
    seq_sd = seq_all[tr_idx].std(axis=(0, 1), keepdims=True) + 1e-5
    seq_n = (seq_all - seq_mu) / seq_sd

    meta_mu = meta_all[tr_idx].mean(axis=0, keepdims=True)
    meta_sd = meta_all[tr_idx].std(axis=0, keepdims=True) + 1e-5
    meta_n = (meta_all - meta_mu) / meta_sd

    y_sd = np.maximum(np.percentile(np.abs(y_all[tr_idx]), 85, axis=(0, 1), keepdims=True), 1e-3)
    y_n = np.clip(y_all / y_sd, -8.0, 8.0)
    skip_n = np.clip(skip_all / y_sd, -8.0, 8.0)

    T = seq_all.shape[1]
    t_w_t = torch.tensor(np.linspace(0.5, 2.0, T, dtype=np.float32), device=device).view(1, T, 1)
    seq_t = torch.tensor(seq_n, dtype=torch.float32, device=device)
    meta_t = torch.tensor(meta_n, dtype=torch.float32, device=device)
    skip_t = torch.tensor(skip_n, dtype=torch.float32, device=device)
    y_t = torch.tensor(y_n, dtype=torch.float32, device=device)

    cats_zero = np.zeros(len(seq_all), dtype=np.int64)
    K_use = min(K, len(tr_idx) - 1)
    tr_ctx_t = torch.tensor(retrieve_topk_context(meta_n, cats_zero, tr_idx, tr_idx, K=K_use, exclude_self=True), dtype=torch.long, device=device)
    te_ctx_t = torch.tensor(retrieve_topk_context(meta_n, cats_zero, tr_idx, te_idx, K=K_use, exclude_self=False), dtype=torch.long, device=device)
    tr_idx_t = torch.tensor(tr_idx, dtype=torch.long, device=device)
    te_idx_t = torch.tensor(te_idx, dtype=torch.long, device=device)

    preds_ens = []
    for seed in range(n_seeds):
        torch.manual_seed(2026 + seed * 53)
        model = ICClockFormer(
            seq_in_dim=seq_all.shape[-1], meta_dim=meta_all.shape[-1],
            n_t=T, out_dim=y_all.shape[-1], d_model=64, n_heads=4, n_layers=2, use_diag_skip=use_diag_skip
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
        model.train()
        for _ in range(epochs):
            perm = torch.randperm(len(tr_idx), device=device)
            qi, ci = tr_idx_t[perm], tr_ctx_t[perm]
            pred, log_var = model(seq_t[qi] + 0.03 * torch.randn_like(seq_t[qi]), meta_t[qi], skip_t[qi], seq_t[ci], meta_t[ci], y_t[ci])
            tgt = y_t[qi]
            nll = 0.5 * (torch.exp(-log_var) * ((pred - tgt) ** 2) + log_var)
            huber = F.smooth_l1_loss(pred, tgt, reduction="none", beta=0.5)
            d2 = pred[:, 2:, :] - 2.0 * pred[:, 1:-1, :] + pred[:, :-2, :]
            loss = torch.mean(t_w_t * (0.3 * nll + 0.7 * huber)) + 0.04 * torch.mean(d2 ** 2)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step(); sched.step()
        model.eval()
        with torch.no_grad():
            p_te, _ = model(seq_t[te_idx_t], meta_t[te_idx_t], skip_t[te_idx_t], seq_t[te_ctx_t], meta_t[te_ctx_t], y_t[te_ctx_t])
            preds_ens.append(p_te.cpu().numpy() * y_sd)
    return np.mean(preds_ens, axis=0)


def run_scaling_experiment(data, is_prec, train_sizes, src_lv_idx=1, use_diag=True, device="cuda"):
    """Run held-out test scaling curve (fixed 20% test split, growing N_train!) on homogeneous modern cohort."""
    reg_tag = "Lev_0+Lev_1 -> Lev_2 (Diag)" if use_diag else "Single Coarse Lev_0 -> Lev_2"
    name = ("PRECESSING 3D (t_c + phi_ref)" if is_prec else "ECCENTRIC (Clock + Direct Resid)") + f" | {reg_tag}"
    idx_cat = np.where(data["cats"] == (1 if is_prec else 0))[0]
    rng = np.random.default_rng(123 if is_prec else 456)
    perm = rng.permutation(idx_cat)
    n_test = max(12, len(perm) // 5)
    te_idx = perm[:n_test]
    pool_tr = perm[n_test:]

    sids = data["sids"]; thetas = data["thetas"]; levs = data["levs"]; wb = data["win_bounds"]
    dlev = np.column_stack([levs[:, 1] - levs[:, 0], levs[:, 2] - levs[:, 1]]).astype(np.float32)
    meta_all = np.concatenate([thetas, levs, dlev], axis=1)

    if use_diag:
        diag_all = np.concatenate([data["dtau01"][:, :, None], data["res01"]], axis=-1).astype(np.float32)
        wf_in = data["X_wf_L1"] if src_lv_idx == 1 else data["X_wf_L0"]
        seq_all = np.concatenate([wf_in, diag_all], axis=-1).astype(np.float32)
        tgt_dtau = data["dtau12"] if src_lv_idx == 1 else data["dtau02"]
        tgt_res = data["res12"] if src_lv_idx == 1 else data["res02"]
        tgt_c = data["c12"] if src_lv_idx == 1 else data["c02"]
        tgt_sc = data["so3_c12"] if src_lv_idx == 1 else data["so3_c02"]
        X_gp = np.concatenate([meta_all, data["c01"], data["dtau01"][:, ::8], data["so3_c01"].reshape(len(sids), 12)], axis=1)
        gp_label = "Diag-Clock+Resid-GP (deg3)"
    else:
        diag_all = np.zeros((len(sids), N_T, 4), dtype=np.float32)
        seq_all = data["X_wf_L0"].astype(np.float32)
        tgt_dtau, tgt_res, tgt_c, tgt_sc = data["dtau02"], data["res02"], data["c02"], data["so3_c02"]
        X_gp = meta_all
        gp_label = "Param-Clock+Resid-GP (deg3)"

    y_all = np.concatenate([tgt_dtau[:, :, None], tgt_res], axis=-1).astype(np.float32)
    x_tok = np.linspace(-1.0, 1.0, N_T)
    B3_tok = s2.legendre_basis(x_tok, 3)

    print("\n" + "=" * 106)
    print(f"HOMOGENEOUS MODERN SXS SCALING: {name} (N_total={len(idx_cat)}, N_test={n_test})")
    print("=" * 106)
    raw_f, raw_a, ora_c_f, ora_c_a, ora_r_f, ora_r_a = [], [], [], [], [], []
    for i in te_idx:
        rf, ra = eval_modern_mismatch(sids[i], is_prec, src_lv_idx, np.zeros(N_T), np.zeros((N_T, 3)), wb[i], apply_resid=False)
        cf, ca = eval_modern_mismatch(sids[i], is_prec, src_lv_idx, tgt_dtau[i], np.zeros((N_T, 3)), wb[i], apply_resid=False)
        of, oa = eval_modern_mismatch(sids[i], is_prec, src_lv_idx, tgt_dtau[i], tgt_res[i], wb[i], apply_resid=True)
        raw_f.append(rf); raw_a.append(ra); ora_c_f.append(cf); ora_c_a.append(ca); ora_r_f.append(of); ora_r_a.append(oa)
    print(f"  Raw Lev_{src_lv_idx} (t_c,phi_ref): flat med={np.median(raw_f):.3e} (90%={np.quantile(raw_f,0.9):.3e}) | M100 med={np.median(raw_a):.3e}")
    print(f"  Oracle (deg3 Clock only): flat med={np.median(ora_c_f):.3e} (90%={np.quantile(ora_c_f,0.9):.3e}) | M100 med={np.median(ora_c_a):.3e}")
    print(f"  Oracle (Clock + Resid)  : flat med={np.median(ora_r_f):.3e} (90%={np.quantile(ora_r_f,0.9):.3e}) | M100 med={np.median(ora_r_a):.3e}")
    print("-" * 106)
    print(f"  {'N_train':>7s} | {'Method':30s} | {'Flat med':>10s} | {'Flat 90%':>10s} | {'M100 med':>10s} | {'M100 90%':>10s}")

    summary = {"raw_flat": float(np.median(raw_f)), "oracle_clk_flat": float(np.median(ora_c_f)), "oracle_res_flat": float(np.median(ora_r_f)), "scaling": []}
    for n_tr in train_sizes:
        if n_tr > len(pool_tr):
            n_tr = len(pool_tr)
        tr_idx = pool_tr[:n_tr]
        mu, sd = X_gp[tr_idx].mean(0), X_gp[tr_idx].std(0) + 1e-6
        Xd_tr, Xd_te = (X_gp[tr_idx] - mu) / sd, (X_gp[te_idx] - mu) / sd
        c_p = multi_gp_predict(Xd_tr, tgt_c[tr_idx], Xd_te)
        s_p = multi_gp_predict(Xd_tr, tgt_sc[tr_idx].reshape(len(tr_idx), 12), Xd_te).reshape(-1, 3, 4)
        gp_f, gp_a = [], []
        for k, i in enumerate(te_idx):
            mf, ma = eval_modern_mismatch(sids[i], is_prec, src_lv_idx, (c_p[k] @ B3_tok), (s_p[k] @ B3_tok).T, wb[i], apply_resid=True)
            gp_f.append(mf); gp_a.append(ma)

        ic_p = train_resid_former(seq_all, meta_all, diag_all, y_all, tr_idx, te_idx, use_diag_skip=use_diag, K=8, n_seeds=3, epochs=260, device=device)
        ic_f, ic_a = [], []
        for k, i in enumerate(te_idx):
            mf, ma = eval_modern_mismatch(sids[i], is_prec, src_lv_idx, ic_p[k, :, 0], ic_p[k, :, 1:], wb[i], apply_resid=True)
            ic_f.append(mf); ic_a.append(ma)

        print(f"  {n_tr:7d} | {gp_label:30s} | {np.median(gp_f):10.3e} | {np.quantile(gp_f,0.9):10.3e} | {np.median(gp_a):10.3e} | {np.quantile(gp_a,0.9):10.3e}")
        print(f"  {n_tr:7d} | {'WaveformResidFormer (Ours)':30s} | {np.median(ic_f):10.3e} | {np.quantile(ic_f,0.9):10.3e} | {np.median(ic_a):10.3e} | {np.quantile(ic_a,0.9):10.3e}")
        summary["scaling"].append({
            "n_train": int(n_tr),
            "gp_flat_med": float(np.median(gp_f)), "gp_flat_90": float(np.quantile(gp_f, 0.9)),
            "gp_m100_med": float(np.median(gp_a)), "gp_m100_90": float(np.quantile(gp_a, 0.9)),
            "tf_flat_med": float(np.median(ic_f)), "tf_flat_90": float(np.quantile(ic_f, 0.9)),
            "tf_m100_med": float(np.median(ic_a)), "tf_m100_90": float(np.quantile(ic_a, 0.9)),
        })
    return summary


def main():
    device = "cpu"
    if torch.cuda.is_available():
        try:
            _ = (torch.zeros(4, device="cuda") + 1.0).sum().item()
            device = "cuda"
        except Exception:
            device = "cpu"
    print(f"Modern SXS Scaling & Residual Transformer Benchmark on device={device}")
    data = build_modern_tensors()
    out = {
        "ecc_L0_single": run_scaling_experiment(data, is_prec=False, train_sizes=[20, 45], src_lv_idx=0, use_diag=False, device=device),
        "ecc_L1_diag":   run_scaling_experiment(data, is_prec=False, train_sizes=[20, 45], src_lv_idx=1, use_diag=True,  device=device),
        "prec_L0_single": run_scaling_experiment(data, is_prec=True, train_sizes=[24, 56, 92], src_lv_idx=0, use_diag=False, device=device),
        "prec_L1_diag":   run_scaling_experiment(data, is_prec=True, train_sizes=[24, 56, 92], src_lv_idx=1, use_diag=True,  device=device),
    }
    (AUDIT_ROOT / "modern_scaling_results.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
