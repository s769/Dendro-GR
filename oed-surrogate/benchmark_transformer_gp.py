#!/usr/bin/env python3
"""Step 2 Bake-Off: Transformer + GP Fusion Architectures on Multi-Mode 5D Eccentric (Suites A/B/C)
& 100% Real SXS 7D Precessing Multi-Mode Waveforms!

Compares 7 models at EXACT ISO-COMPUTE (c_hi / c_lo = 6):
  1. FineOnlyGP                (single-fidelity NRSur baseline at equal total cost B!)
  2. CoarseOnlyGP              (coarse-only bias floor)
  3. EnergyWeightedMFGP        (pure GP: Kennedy & O'Hagan + physical waveform-energy gamma_d)
  4. MFWaveFormerEnsemble      (pure Transformer Deep Ensemble, n_ens=6)
  5. MFResDKLWaveFormerGP      (Spectral-Normalized Skip-Connection DKL Transformer + Energy-Weighted MF-GP)
  6. MFNARTransformerGP        (Nonlinear Autoregressive Cross-Mode Attention Transformer + Perdikaris NARGP)
  7. TFMeanOOFMFResGP          (Regularized MFWaveFormer mean + 5-fold OOF Residual Energy-Weighted MF-GP)

Explicitly audits Ober, Rasmussen & van der Wilk (UAI 2021) DKL failure mode via OOD sigma_OOD / sigma_ID ratio!
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/campaign-notes")
sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/oed-surrogate")
import benchmark_transformer_vs_gp as bm
import sxs_rpdmb_reader as sxs_r
from mf_surrogates import FineOnlyGP, MFWaveFormerEnsemble
from transformer_gp import (
    MultiModeEccSVDBasis, Precessing7DSVDBasis,
    EnergyWeightedMFGP, MFResDKLWaveFormerGP, MFNARTransformerGP, TFMeanOOFMFResGP,
)

OED_ROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_eccentric")


def eval_multimode_ecc_m60(H_pred, H_true, dt=2.0):
    """Exact inclined (iota=pi/3) multi-mode (2,2)+(2,1)+(3,3)+(4,4) + (2,2)-only aLIGO M60 mismatches."""
    # Exact spin-weighted spherical harmonics at iota=pi/3, phi=0 for (2,2),(2,1),(3,3),(4,4)
    w = np.array([0.4431, 0.3133, 0.3432, 0.2496], dtype=np.float64)
    m22, mmm = [], []
    for i in range(len(H_true)):
        m22.append(bm.continuous_tc_mismatch(H_pred[i, 0], H_true[i, 0], dt, mass=60.0))
        sp = np.sum(w[:, None] * H_pred[i], axis=0)
        st = np.sum(w[:, None] * H_true[i], axis=0)
        mmm.append(bm.continuous_tc_mismatch(sp, st, dt, mass=60.0))
    return np.array(m22), np.array(mmm)


def eval_prec7d_m60(Z_pred, basis, Hine_true, dt=2.0):
    """Exact continuous-(t_c, body-frame phi_ref) l=2 multi-mode precessing aLIGO M60 mismatch!"""
    ms = (-2, -1, 0, 1, 2)
    Z2 = Z_pred.reshape(-1, basis.kc + basis.kr + basis.kp)
    B = len(Z2); Nt = basis.Nt
    C = (Z2[:, : basis.kc] * basis.sd_C) @ basis.VC + basis.mu_C
    R = (Z2[:, basis.kc : basis.kc + basis.kr] * basis.sd_R) @ basis.VR + basis.mu_R
    P = (Z2[:, basis.kc + basis.kr :] * basis.sd_P) @ basis.VP + basis.mu_P
    Hcor = C[:, : 5 * Nt].reshape(B, 5, Nt) + 1j * C[:, 5 * Nt :].reshape(B, 5, Nt)
    rv = R.reshape(B, 3, Nt).transpose(0, 2, 1)
    th = np.linalg.norm(rv, axis=-1, keepdims=True)
    half = 0.5 * th
    s = np.where(th > 1e-10, np.sin(half) / np.maximum(th, 1e-10), 0.5)
    q_copr = np.concatenate([np.cos(half), rv * s], axis=-1)

    m60 = []
    for i in range(B):
        ine_t = {m: Hine_true[i, k] for k, m in enumerate(ms)}
        def eval_phi(pr):
            ph = P[i] + pr
            rz = np.stack([np.cos(0.5 * ph), np.zeros(Nt), np.zeros(Nt), np.sin(0.5 * ph)], axis=-1)
            q_rel = sxs_r.quat_mul(q_copr[i], rz)
            D2 = sxs_r.wigner_D_l(sxs_r.quat_conj(q_rel), 2)
            h_in = np.einsum("tmn,nt->mt", D2, Hcor[i])
            return bm.continuous_tc_multimode_l2_mismatch({m: h_in[k] for k, m in enumerate(ms)}, ine_t, dt, mass=60.0)

        grid = np.linspace(-np.pi, np.pi, 13)[:-1]
        vs = [eval_phi(float(p)) for p in grid]
        bp = float(grid[int(np.argmin(vs))]); bv = float(min(vs))
        for span in (np.pi / 6.0, np.pi / 24.0):
            pts = np.linspace(bp - span, bp + span, 5)
            vs2 = [eval_phi(float(p)) for p in pts]
            j = int(np.argmin(vs2))
            if vs2[j] < bv:
                bv, bp = float(vs2[j]), float(pts[j])
        m60.append(bv)
    return np.array(m60)


def ood_ratio(model_pred_fn, X_tr, X_te):
    """Ober, Rasmussen & van der Wilk (UAI 2021) distance-awareness audit: sigma_OOD / sigma_ID."""
    mu = X_tr.mean(0, keepdims=True); sd = X_tr.std(0, keepdims=True) + 1e-6
    rng = np.random.default_rng(999)
    dirs = rng.standard_normal((24, X_tr.shape[1]))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    X_ood = mu + 4.5 * sd * dirs
    _, sd_id = model_pred_fn(X_te)
    _, sd_ood = model_pred_fn(X_ood)
    return float(np.median(sd_ood) / max(np.median(sd_id), 1e-9))


def run_benchmark_table(name, X, Yc, Yf, mode_energy, eval_fn, cases, te_idx, pool_idx, device="cuda"):
    print("\n" + "=" * 124, flush=True)
    print(f"TRANSFORMER + GP FUSION BAKE-OFF — {name} (N_total={len(X)}, N_test={len(te_idx)}, D_x={X.shape[1]}, D_y={Yf.shape[1]})", flush=True)
    print("=" * 124, flush=True)
    print(f"  {'Budget (Nc,Nf)':>14s} | {'Model':26s} | {'MM med':>9s} | {'MM 90%':>9s} | {'<5.6e-4':>7s} | {'UQ 68/95%':>9s} | {'OOD rat':>7s} | {'Fit(s)':>6s} | {'Inf/s':>8s}", flush=True)
    print("  " + "-" * 118, flush=True)

    Z_te_true = Yf[te_idx]
    out_recs = []

    for nc, nf, nf_eq in cases:
        idx_c = pool_idx[:nc]
        idx_f = pool_idx[:nf]
        idx_feq = pool_idx[:nf_eq]

        def report(tag, lbl, Zp, Zsd, fit_s, inf_s, ood_r, extra=""):
            mm = eval_fn(Zp)
            z = np.abs(Zp - Z_te_true) / np.maximum(Zsd, 1e-6)
            c68, c95 = 100.0 * float(np.mean(z < 1.0)), 100.0 * float(np.mean(z < 2.0))
            n_pass = int(np.sum(mm < 5.6e-4))
            print(
                f"  {tag:>14s} | {lbl:26s} | {np.median(mm):9.2e} | {np.quantile(mm, 0.9):9.2e} | "
                f"{n_pass:3d}/{len(te_idx):<3d} | {c68:4.0f}/{c95:3.0f}% | {ood_r:6.2f}x | {fit_s:5.1f}s | {len(te_idx)/max(inf_s,1e-5):7.0f}/s {extra}",
                flush=True,
            )
            out_recs.append({
                "tag": tag, "model": lbl, "mm_med": float(np.median(mm)), "mm_90": float(np.quantile(mm, 0.9)),
                "n_pass": n_pass, "n_test": len(te_idx), "uq68": c68, "uq95": c95, "ood_ratio": ood_r, "fit_s": fit_s,
            })

        # 1. Iso-Compute FineOnlyGP (0, nf_eq)
        t0 = time.time(); m1 = FineOnlyGP().fit(X[idx_feq], Yf[idx_feq]); f1 = time.time() - t0
        t0 = time.time(); Zp, Zsd = m1.predict(X[te_idx]); i1 = time.time() - t0
        report(f"Iso(0,{nf_eq})", "1. FineOnlyGP (NRSur)", Zp, Zsd, f1, i1, ood_ratio(m1.predict, X[idx_feq], X[te_idx]))

        # 2. CoarseOnlyGP (nc, 0)
        t0 = time.time(); m2 = FineOnlyGP().fit(X[idx_c], Yc[idx_c]); f2 = time.time() - t0
        t0 = time.time(); Zp, Zsd = m2.predict(X[te_idx]); i2 = time.time() - t0
        report(f"({nc},0)", "2. CoarseOnlyGP (0f)", Zp, Zsd, f2, i2, ood_ratio(m2.predict, X[idx_c], X[te_idx]))

        # 3. EnergyWeightedMFGP (pure GP)
        t0 = time.time(); m3 = EnergyWeightedMFGP(mode_energy=mode_energy).fit(X[idx_c], Yc[idx_c], X[idx_f], Yf[idx_f]); f3 = time.time() - t0
        t0 = time.time(); Zp, Zsd = m3.predict_fine(X[te_idx]); i3 = time.time() - t0
        report(f"({nc},{nf})", "3. EnergyWeightedMFGP", Zp, Zsd, f3, i3, ood_ratio(m3.predict_fine, X[idx_c], X[te_idx]), f"(gd={m3.gamma_d:.3f})")

        # 4. MFWaveFormerEnsemble (pure Transformer)
        t0 = time.time(); m4 = MFWaveFormerEnsemble(n_ens=6, d_model=64, epochs=380, device=device).fit(X[idx_c], Yc[idx_c], X[idx_f], Yf[idx_f]); f4 = time.time() - t0
        t0 = time.time(); Zp, Zsd = m4.predict_fine(X[te_idx]); i4 = time.time() - t0
        report(f"({nc},{nf})", "4. MFWaveFormer (Pure TF)", Zp, Zsd, f4, i4, ood_ratio(m4.predict_fine, X[idx_c], X[te_idx]))

        # 5. MFResDKLWaveFormerGP (Spectral-Normalized Skip-Connection DKL Transformer + GP!)
        t0 = time.time(); m5 = MFResDKLWaveFormerGP(d_lat=6, d_model=48, epochs=260, device=device).fit(X[idx_c], Yc[idx_c], X[idx_f], Yf[idx_f], mode_energy=mode_energy); f5 = time.time() - t0
        t0 = time.time(); Zp, Zsd = m5.predict_fine(X[te_idx]); i5 = time.time() - t0
        report(f"({nc},{nf})", "5. MF-ResDKL-TF-GP (Ours)", Zp, Zsd, f5, i5, ood_ratio(m5.predict_fine, X[idx_c], X[te_idx]), f"(a={m5.alpha:.2f})")

        # 6. MFNARTransformerGP (Nonlinear Autoregressive Cross-Mode Attention + Perdikaris NARGP!)
        t0 = time.time(); m6 = MFNARTransformerGP(d_lat=6, epochs=220, device=device).fit(X[idx_c], Yc[idx_c], X[idx_f], Yf[idx_f], mode_energy=mode_energy); f6 = time.time() - t0
        t0 = time.time(); Zp, Zsd = m6.predict_fine(X[te_idx]); i6 = time.time() - t0
        report(f"({nc},{nf})", "6. MF-NAR-TF-GP (Ours)", Zp, Zsd, f6, i6, ood_ratio(m6.predict_fine, X[idx_c], X[te_idx]), f"(wd={m6.w_d:.2f})")

        # 7. TFMeanOOFMFResGP (Regularized MFWaveFormer mean + 5-fold OOF Residual MF-GP!)
        t0 = time.time(); m7 = TFMeanOOFMFResGP(d_model=64, epochs=300, k_folds=5, device=device).fit(X[idx_c], Yc[idx_c], X[idx_f], Yf[idx_f], mode_energy=mode_energy); f7 = time.time() - t0
        t0 = time.time(); Zp, Zsd = m7.predict_fine(X[te_idx]); i7 = time.time() - t0
        report(f"({nc},{nf})", "7. TF-Mean+OOF-ResGP", Zp, Zsd, f7, i7, ood_ratio(m7.predict_fine, X[idx_c], X[te_idx]))
        print("  " + "-" * 118, flush=True)
    return out_recs


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running Step 2 Transformer+GP Fusion Bake-Off on device={device}", flush=True)

    # --- A, B, C: Multi-Mode 5D Eccentric ((2,2), (2,1), (3,3), (4,4)) ---
    de = np.load(OED_ROOT / "eccentric_multimode_dataset.npz", allow_pickle=True)
    Xe = de["feat7"]
    rng = np.random.default_rng(42)
    pe = rng.permutation(len(Xe))
    te_e, pool_e = pe[:34], pe[34:]

    all_out = {}
    for key, lbl, Hc_key in [
        ("ecc_mm_A", "5D Multi-Mode Eccentric — Suite A (100% Real SXS Lev_lo)", "H_lo"),
        ("ecc_mm_B", "5D Multi-Mode Eccentric — Suite B (Smooth AMR Coarse)", "H_amr"),
        ("ecc_mm_C", "5D Multi-Mode Eccentric — Suite C (Adversarial Non-Smooth AMR)", "H_adv"),
    ]:
        H_hi, H_c = de["H_hi"], de[Hc_key]
        basis = MultiModeEccSVDBasis(16, 16, 18).fit(np.vstack([H_c[pool_e], H_hi[pool_e]]))
        Yc, Yf = basis.encode(H_c), basis.encode(H_hi)
        # Check lossless SVD floor on held-out multi-mode test set
        _, svd_mm = eval_multimode_ecc_m60(basis.decode(Yf[te_e]), H_hi[te_e])
        print(f"\n[{key}] Multi-Mode SVD floor (inclined pi/3 M60): med={np.median(svd_mm):.2e} (90%={np.quantile(svd_mm,0.9):.2e})", flush=True)
        eval_fn = lambda Zp, b=basis, Ht=H_hi[te_e]: eval_multimode_ecc_m60(b.decode(Zp), Ht)[1]
        all_out[key] = run_benchmark_table(
            lbl, Xe, Yc, Yf, basis.mode_energy, eval_fn,
            cases=[(90, 15, 30), (120, 20, 40)], te_idx=te_e, pool_idx=pool_e, device=device
        )

    # --- D: 100% REAL SXS 7D Precessing Multi-Mode (l=2 coprecessing + 3D so(3) frame!) ---
    dp = np.load(OED_ROOT / "precessing_7d_dataset.npz", allow_pickle=True)
    Xp = dp["feat10"]
    rngp = np.random.default_rng(42)
    pp = rngp.permutation(len(Xp))
    te_p, pool_p = pp[:16], pp[16:]  # 16 held-out test, 58 train pool!
    basis_p = Precessing7DSVDBasis(20, 12, 12).fit(
        np.vstack([dp["Hcor_lo"][pool_p], dp["Hcor_hi"][pool_p]]),
        np.vstack([dp["Rv_lo"][pool_p], dp["Rv_hi"][pool_p]]),
    )
    Yc_p = basis_p.encode(dp["Hcor_lo"], dp["Rv_lo"])
    Yf_p = basis_p.encode(dp["Hcor_hi"], dp["Rv_hi"])
    svd_p = eval_prec7d_m60(Yf_p[te_p], basis_p, dp["Hine_hi"][te_p])
    raw_p = eval_prec7d_m60(Yc_p[te_p], basis_p, dp["Hine_hi"][te_p])
    print(f"\n[prec_7d] 100% Real SXS 7D Precessing SVD floor: M60 med={np.median(svd_p):.2e} | Raw Lev_lo->Lev_hi (exact body phi_ref): med={np.median(raw_p):.2e} (90%={np.quantile(raw_p,0.9):.2e})", flush=True)
    eval_fn_p = lambda Zp: eval_prec7d_m60(Zp, basis_p, dp["Hine_hi"][te_p])
    all_out["prec_7d_real"] = run_benchmark_table(
        "7D Precessing Multi-Mode (l=2) — 100% REAL SXS Lev_lo vs Lev_hi",
        Xp, Yc_p, Yf_p, basis_p.mode_energy, eval_fn_p,
        cases=[(48, 12, 20), (58, 18, 28)], te_idx=te_p, pool_idx=pool_p, device=device
    )

    (OED_ROOT / "transformer_gp_bakeoff_results.json").write_text(json.dumps(all_out, indent=2))
    print(f"\nCompleted Step 2 Transformer+GP Bake-Off in {time.time()-t0:.1f}s -> {OED_ROOT / 'transformer_gp_bakeoff_results.json'}", flush=True)


if __name__ == "__main__":
    main()
