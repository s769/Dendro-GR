#!/usr/bin/env python3
"""Reviewer-Proof Equal-NH Direct-NR & Hybrid EOB-MF SOTA Benchmarks on Live Frontier q=6..12
(Runs in /ccs/proj/geo165/srvenkat/envs/h5torch on local MI210 GPU — 0 extra Frontier NH!).

Compares on EXACT EQUAL Frontier Node-Hours (NH) and EXACT HELD-OUT Dendro-GR L17_15 truth:
  1. Track A (Ours): 2T MF-GP (ChannelDIS-GP) & Fused GP (+) DI-GW-MF-PFN  [12c + 4f]
  2. Track B (Single-Fidelity Active-NR SOTA): Fine-Only Active OED GP     [7f, isolated basis]
  3. Hybrid Free-EOB + Fine-NR Residual GPs (strongest test of "why coarse NR instead of free EOB?"):
       - SEOBNRv5HM (0 NH, QC)       + Track-B Fine-NR Residual GP         [7f, exact EOB(theta*) at test!]
       - SEOBNRv5EHM (0 NH, Ecc)     + Track-B Fine-NR Residual GP         [7f, exact EOB(theta*) at test!]
       - TEOBResumS-Dali (0 NH, Ecc) + Track-B Fine-NR Residual GP         [7f, exact EOB(theta*) at test!]
  4. RIFT-Style Direct-NR Likelihood-GP (Lange, O'Shaughnessy & Rizzo 2018):
       - Fine-Only RIFT-GP (7f) & MF RIFT-GP (12c+4f) interpolating ln L(theta) directly,
         compared head-to-head against Waveform-Level Surrogate inference at LIGO SNR=30 & LISA SNR=200!
  5. Coarse-Only L17_14 GP [12c]
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/campaign-notes")
sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/oed-surrogate")
sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/oed-surrogate/frontier_live_campaign")

from transformer_gp import MultiModeEccSVDBasis
from mf_surrogates import FineOnlyGP
from benchmark_sota_unbiased import MultiChannelFineGP, MultiChannelMFGP
from gw_mf_pfn import load_pretrained_pfn
from dino_gw_mf_pfn import DINO_CKPT
from ablation_and_fusion import FusedGPMFPFN
from wave_oed_driver import (
    theta3_to_feat7, multimode_mismatch, BOX_LO, BOX_HI, MODES,
)

PROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_live_frontier_q6_12")
MS = np.array([2.0, 1.0, 3.0, 4.0], dtype=np.float64)


def project_iota(H_modes, iota=math.pi / 3.0, phi0=0.4):
    """Exact s=-2 spin-weighted 4-mode strain projection at off-axis inclination iota."""
    c = math.cos(0.5 * iota); s = math.sin(0.5 * iota)
    Yp = np.array([
        math.sqrt(5.0 / (4.0 * math.pi)) * (c ** 4),
        math.sqrt(5.0 / math.pi) * (c ** 3) * s,
        math.sqrt(21.0 / (2.0 * math.pi)) * (c ** 5) * s,
        3.0 * math.sqrt(7.0 / (4.0 * math.pi)) * (c ** 6) * (s ** 2),
    ])
    Ym = np.array([
        math.sqrt(5.0 / (4.0 * math.pi)) * (s ** 4),
        -math.sqrt(5.0 / math.pi) * (s ** 3) * c,
        -math.sqrt(21.0 / (2.0 * math.pi)) * (s ** 5) * c,
        3.0 * math.sqrt(7.0 / (4.0 * math.pi)) * (s ** 6) * (c ** 2),
    ])
    par = np.array([1.0, 1.0, -1.0, 1.0])
    ep = np.exp(1j * MS * phi0); em = np.exp(-1j * MS * phi0)
    return np.sum((Yp * ep)[:, None] * H_modes + (Ym * par * em)[:, None] * np.conj(H_modes), axis=0)


def exact_extrinsic_max_loglike(H_cand, H_data, snr=30.0, iota=math.pi / 3.0, phi0_true=0.4):
    """RIFT-style extrinsic-maximized log-likelihood ln L_max(theta) = -0.5 * SNR^2 * min_{dt,phi0,A} ||d - A h||^2 / ||d||^2.
    Uses exact analytical optimal amplitude A* and fine grid search over orbital phase phi0 & time shift dt."""
    d = project_iota(H_data, iota=iota, phi0=phi0_true)
    nd2 = float(np.real(np.vdot(d, d)))
    # Optimize over orbital phase phi0 (16 angles) and integer sample shifts dt in [-4..+4] (du=0.5M)
    best_rho2 = 0.0
    nt = H_cand.shape[1]
    for sh in range(-4, 5):
        if sh == 0:
            Hs = H_cand
        elif sh > 0:
            Hs = np.pad(H_cand[:, sh:], ((0, 0), (0, sh)))
        else:
            Hs = np.pad(H_cand[:, :nt + sh], ((0, 0), (-sh, 0)))
        for p0 in np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False):
            h = project_iota(Hs, iota=iota, phi0=p0)
            nh2 = float(np.real(np.vdot(h, h)))
            if nh2 < 1e-30:
                continue
            # Optimal real amplitude + polarization phase (complex inner product |<h|d>|^2 / (<h|h><d|d>))
            ov2 = float(abs(np.vdot(h, d)) ** 2) / (nh2 * nd2)
            if ov2 > best_rho2:
                best_rho2 = ov2
    best_rho2 = min(1.0, best_rho2)
    # Exact zero-noise profile log-likelihood (shifted so exact match = 0.0):
    # ln L_max = -0.5 * SNR^2 * (1 - best_rho2)
    return -0.5 * (snr ** 2) * (1.0 - best_rho2)


def eval_wave_metrics(H_pred, H_true):
    pm, mm4 = multimode_mismatch(H_pred, H_true)
    dA = 100.0 * (float(np.linalg.norm(H_pred[0])) / max(float(np.linalg.norm(H_true[0])), 1e-30) - 1.0)
    rl2 = {
        f"{ell}{m}": float(np.linalg.norm(H_pred[k] - H_true[k]) / max(float(np.linalg.norm(H_true[k])), 1e-30))
        for k, (ell, m) in enumerate(MODES)
    }
    return {"mm4": float(mm4), "dA22_pct": float(dA), "per_mode": {str(k).replace("(", "").replace(")", "").replace(",", "").replace(" ", ""): float(v) for k, v in pm.items()}, "rel_l2": rl2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(PROOT / "frontier_live_q6_12_dataset.npz"))
    ap.add_argument("--eob-cache", default=str(PROOT / "frontier_eob_tier0_cache.npz"))
    a = ap.parse_args()

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = np.load(a.dataset, allow_pickle=True)
    u_grid = ds["u_grid"]
    names = list(ds["names"])
    roles = list(ds["roles"])
    th3 = ds["th3"]
    feat7 = ds["feat7"]
    H_str = ds["H_str"]
    nh = ds["nh"]
    ipk0 = int(np.argmin(np.abs(u_grid)))

    ic = [i for i, r in enumerate(roles) if r == "coarse"]
    ifi = [i for i, r in enumerate(roles) if r == "fine"]
    ifb = [i for i, (n, r) in enumerate(zip(names, roles)) if r == "fine_base" or n in ("f01_q6_e12_s0", "f05_q9_e28_s0")]
    it_list = [i for i, r in enumerate(roles) if r == "target"]

    nh_A = float(np.sum(nh[ic]) + np.sum(nh[ifi]))
    nh_B = float(np.sum(nh[ifb]))

    print("=" * 116)
    print(f"REVIEWER-PROOF EQUAL-NH DIRECT-NR & HYBRID EOB-MF BENCHMARKS ON LIVE FRONTIER (device={device})")
    print(f"  Track A (Ours): {len(ic)}c + {len(ifi)}f ({nh_A:.1f} NH) | Track B (Equal-NH Fine-Only): {len(ifb)}f ({nh_B:.1f} NH)")
    print("=" * 116)

    # 1. Fit Track A (isolated basis_A) & Track B (isolated basis_B)
    basis_A = MultiModeEccSVDBasis(k_a=8, k_p=8, k_hm=10, ipk_u0=ipk0).fit(np.vstack([H_str[ic], H_str[ifi]]))
    sl_A = [(0, basis_A.ka), (basis_A.ka, basis_A.ka + basis_A.kp), (basis_A.ka + basis_A.kp, basis_A.ka + basis_A.kp + basis_A.kh)]
    Xc, Yc = feat7[ic], basis_A.encode(H_str[ic])
    Xf, Yf = feat7[ifi], basis_A.encode(H_str[ifi])

    m_co = MultiChannelFineGP(sl_A, basis_A.mode_energy).fit(Xc, Yc)
    m_mfgp = MultiChannelMFGP(sl_A, basis_A.mode_energy).fit(Xc, Yc, Xf, Yf)
    pfn = load_pretrained_pfn(DINO_CKPT, device=device)
    m_fused = FusedGPMFPFN(pfn, sl_A, basis_A.mode_energy, device=device).fit(Xc, Yc, Xf, Yf)

    basis_B = MultiModeEccSVDBasis(k_a=min(8, len(ifb)), k_p=min(8, len(ifb)), k_hm=min(10, len(ifb)), ipk_u0=ipk0).fit(H_str[ifb])
    sl_B = [(0, basis_B.ka), (basis_B.ka, basis_B.ka + basis_B.kp), (basis_B.ka + basis_B.kp, basis_B.ka + basis_B.kp + basis_B.kh)]
    Xfb, Yfb = feat7[ifb], basis_B.encode(H_str[ifb])
    m_fb = MultiChannelFineGP(sl_B, basis_B.mode_energy).fit(Xfb, Yfb)

    # 2. Load Tier-0 Free Analytical EOB Cache & fit STRONGEST Residual-GP baselines:
    #    Y_pred(theta*) = Y_EOB(theta*) + GP_res(theta*) where GP_res learns (Fine_NR - EOB) on Track B's 7f runs!
    eob_models = {}
    eob_cache_p = Path(a.eob_cache)
    if eob_cache_p.exists():
        ec = np.load(eob_cache_p, allow_pickle=True)
        ec_names = list(ec["names"])
        idx_map = [ec_names.index(nm) for nm in names]
        for label, key in [
            ("Hybrid SEOBNRv5HM(0NH)+Fine(7f)", "H_v5hm"),
            ("Hybrid SEOBNRv5EHM(0NH)+Fine(7f)", "H_v5ehm"),
            ("Hybrid TEOB-Dali(0NH)+Fine(7f)", "H_dali"),
        ]:
            H_eob_all = ec[key][idx_map]
            # Fit basis strictly on Track-B fine runs + Track-B EOB runs (zero target leakage!)
            bas_e = MultiModeEccSVDBasis(k_a=8, k_p=8, k_hm=10, ipk_u0=ipk0).fit(np.vstack([H_eob_all[ifb], H_str[ifb]]))
            sl_e = [(0, bas_e.ka), (bas_e.ka, bas_e.ka + bas_e.kp), (bas_e.ka + bas_e.kp, bas_e.ka + bas_e.kp + bas_e.kh)]
            Y_eob_fb = bas_e.encode(H_eob_all[ifb])
            Y_nr_fb = bas_e.encode(H_str[ifb])
            # Exact residual learning: dY = Y_NR - Y_EOB, evaluated with EXACT analytical EOB(theta*) at test time!
            gp_res = MultiChannelFineGP(sl_e, bas_e.mode_energy).fit(Xfb, Y_nr_fb - Y_eob_fb)
            eob_models[label] = (bas_e, gp_res, H_eob_all)
    else:
        print(f"  [WARN] EOB cache {eob_cache_p} not found; skipping Hybrid EOB+Fine-NR baselines.")

    summary = {
        "nh_trackA": nh_A, "nh_trackB": nh_B, "n_coarse": len(ic), "n_fine_A": len(ifi), "n_fine_B": len(ifb),
        "waveform_comparison": {}, "rift_inference_comparison": {},
    }

    # 3. Waveform Accuracy Head-to-Head on EVERY Held-Out Target
    print("\n=== PART 1: WAVEFORM ACCURACY HEAD-TO-HEAD (EXACT EQUAL NH vs FREE-EOB + FINE-NR HYBRIDS) ===")
    for it in it_list:
        tname = names[it]
        q_t, c2_t, pt_t = th3[it]
        X_t = feat7[it:it + 1]
        H_true = H_str[it]
        print(f"\n  Target: {tname} (q={q_t:.2f}, chi2={c2_t:+.2f}, pt={pt_t:.3f})")
        tdict = {}

        preds = [
            (f"Coarse-Only L17_14 GP ({len(ic)}c)", basis_A.decode(m_co.predict_fine(X_t)[0])[0]),
            (f"Track B Fine-Only GP ({len(ifb)}f, {nh_B:.0f}NH)", basis_B.decode(m_fb.predict_fine(X_t)[0])[0]),
            (f"Track A 2T MF-GP ({len(ic)}c+{len(ifi)}f, {nh_A:.0f}NH)", basis_A.decode(m_mfgp.predict_fine(X_t)[0])[0]),
            (f"Track A Fused GP+PFN ({len(ic)}c+{len(ifi)}f)", basis_A.decode(m_fused.predict_fine(X_t)[0])[0]),
        ]
        for lbl, (bas_e, gp_res, H_eob_all) in eob_models.items():
            # EXACT analytical EOB(theta*) + learned GP residual delta(theta*)!
            y_eob_t = bas_e.encode(H_eob_all[it:it + 1])
            dy_hat, _ = gp_res.predict_fine(X_t)
            H_hyb = bas_e.decode(y_eob_t + dy_hat)[0]
            preds.append((lbl, H_hyb))

        for lbl, H_p in preds:
            m = eval_wave_metrics(H_p, H_true)
            tdict[lbl] = m
            pm = m["per_mode"]
            print(
                f"    {lbl:38s} | 4M={m['mm4']:.3e} | dA={m['dA22_pct']:+5.1f}% | "
                f"(22)={pm['22']:.3e} (21)={pm['21']:.3e} (33)={pm['33']:.3e} (44)={pm['44']:.3e}"
            )
        summary["waveform_comparison"][tname] = tdict

    # 4. PART 2: RIFT-Style Direct-NR Likelihood-GP vs Waveform-Level Surrogate Inference!
    #    Dense 3D intrinsic evaluation grid (13 x 9 x 9 = 1,053 points across [6,12] x [-0.3,0.3] x [0.84,0.95])
    print("\n=== PART 2: RIFT DIRECT-NR LIKELIHOOD-GP vs WAVEFORM-LEVEL MF SURROGATE (EXACT SAME NR RUNS!) ===")
    qs = np.linspace(BOX_LO[0], BOX_HI[0], 13)
    cs = np.linspace(BOX_LO[1], BOX_HI[1], 9)
    ps = np.linspace(BOX_LO[2], BOX_HI[2], 9)
    Q, C, P = np.meshgrid(qs, cs, ps, indexing="ij")
    G3 = np.column_stack([Q.ravel(), C.ravel(), P.ravel()])
    G7 = theta3_to_feat7(G3)

    # Pre-decode waveform surrogate grids once (takes < 0.5s!)
    H_grid_A = basis_A.decode(m_fused.predict_fine(G7)[0])
    H_grid_B = basis_B.decode(m_fb.predict_fine(G7)[0])

    for it in it_list:
        tname = names[it]
        th_true = th3[it]
        H_true = H_str[it]
        summary["rift_inference_comparison"][tname] = {}

        for snr in (30.0, 200.0):
            print(f"\n  Target: {tname} | SNR = {snr:.0f} (LIGO-like)" if snr < 100 else f"\n  Target: {tname} | SNR = {snr:.0f} (LISA-like)")
            # Textbook fair RIFT-GP (Lange, O'Shaughnessy & Rizzo 2018):
            # Interpolate bounded smooth mismatch distance d(theta) = sqrt(max(1 - rho_max^2(theta), 0)) in [0, 1]
            # in 3D intrinsic coordinates (prevents corner overshoot!), then form ln L_hat = -0.5 * SNR^2 * d_hat^2!
            span = BOX_HI - BOX_LO
            X3_fb = (th3[ifb] - BOX_LO) / span
            X3_c  = (th3[ic]  - BOX_LO) / span
            X3_f  = (th3[ifi] - BOX_LO) / span
            G3_n  = (G3 - BOX_LO) / span

            d_fb = np.sqrt(np.clip(-2.0 * np.array([exact_extrinsic_max_loglike(H_str[i], H_true, snr=1.0) for i in ifb]), 0.0, 1.0))[:, None]
            d_c  = np.sqrt(np.clip(-2.0 * np.array([exact_extrinsic_max_loglike(H_str[i], H_true, snr=1.0) for i in ic]),  0.0, 1.0))[:, None]
            d_f  = np.sqrt(np.clip(-2.0 * np.array([exact_extrinsic_max_loglike(H_str[i], H_true, snr=1.0) for i in ifi]), 0.0, 1.0))[:, None]

            # RIFT #1: Fair Textbook Fine-Only Direct-NR Likelihood-GP (Track B 7f)
            gp_rift_fb = FineOnlyGP().fit(X3_fb, d_fb)
            d_hat_fb = np.clip(gp_rift_fb.predict(G3_n)[0][:, 0], 0.0, 1.0)
            ll_hat_rift_fb = -0.5 * (snr ** 2) * (d_hat_fb ** 2)

            # RIFT #2: Fair Textbook Multifidelity Direct-NR Likelihood-GP (Track A 12c + 4f)
            from mf_surrogates import MFCoKrigingGP
            gp_rift_mf = MFCoKrigingGP().fit(X3_c, d_c, X3_f, d_f)
            d_hat_mf = np.clip(gp_rift_mf.predict_fine(G3_n)[0][:, 0], 0.0, 1.0)
            ll_hat_rift_mf = -0.5 * (snr ** 2) * (d_hat_mf ** 2)

            # Waveform-Level #1: Track B Fine-Only Waveform Surrogate (7f)
            ll_hat_wav_B = np.array([exact_extrinsic_max_loglike(H_grid_B[j], H_true, snr=snr) for j in range(len(G3))])

            # Waveform-Level #2: Track A Fused GP+PFN Waveform Surrogate (12c + 4f, Ours!)
            ll_hat_wav_A = np.array([exact_extrinsic_max_loglike(H_grid_A[j], H_true, snr=snr) for j in range(len(G3))])

            sres = {}
            for lbl, ll_g in [
                (f"RIFT-GP Likelihood (Fine-Only {len(ifb)}f)", ll_hat_rift_fb),
                (f"RIFT-GP Likelihood (MF {len(ic)}c+{len(ifi)}f)", ll_hat_rift_mf),
                (f"Waveform GP (Track B Fine-Only {len(ifb)}f)", ll_hat_wav_B),
                (f"Waveform Fused GP+PFN (Track A {len(ic)}c+{len(ifi)}f)", ll_hat_wav_A),
            ]:
                # Exact normalized posterior on dense 3D intrinsic box
                lw = ll_g - np.max(ll_g)
                w = np.exp(np.clip(lw, -700.0, 0.0))
                w /= np.sum(w)
                mean_th = np.sum(w[:, None] * G3, axis=0)
                sd_th = np.sqrt(np.maximum(np.sum(w[:, None] * (G3 - mean_th[None, :]) ** 2, axis=0), 1e-12))
                map_th = G3[int(np.argmax(ll_g))]
                # Standardized L2 error across normalized box (q/6, chi2/0.6, pt/0.11)
                span = BOX_HI - BOX_LO
                err_mean = float(np.linalg.norm((mean_th - th_true) / span))
                err_map = float(np.linalg.norm((map_th - th_true) / span))
                z_bias = (mean_th - th_true) / sd_th
                # 90% credible interval check per parameter
                in90 = []
                for d_i in range(3):
                    ord_i = np.argsort(G3[:, d_i])
                    cdf = np.cumsum(w[ord_i])
                    q05 = float(G3[ord_i[np.searchsorted(cdf, 0.05)], d_i])
                    q95 = float(G3[ord_i[min(len(cdf) - 1, np.searchsorted(cdf, 0.95))], d_i])
                    in90.append(bool(q05 <= th_true[d_i] <= q95))
                sres[lbl] = {
                    "mean": mean_th.tolist(), "std": sd_th.tolist(), "map": map_th.tolist(),
                    "box_norm_err_mean": err_mean, "box_norm_err_map": err_map,
                    "max_abs_z_bias": float(np.max(np.abs(z_bias))), "in_ci90": in90,
                }
                print(
                    f"    {lbl:44s} | mean=({mean_th[0]:5.2f},{mean_th[1]:+.2f},{mean_th[2]:.3f}) "
                    f"| boxErr={err_mean:.3f} (MAP={err_map:.3f}) | max|z|={np.max(np.abs(z_bias)):5.2f}s | 90%CI={sum(in90)}/3"
                )
            summary["rift_inference_comparison"][tname][f"SNR_{int(snr)}"] = sres

    out_p = PROOT / f"frontier_direct_nr_baselines_c{len(ic)}f{len(ifi)}_fb{len(ifb)}.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved Direct-NR & Hybrid EOB-MF Baselines -> {out_p} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
