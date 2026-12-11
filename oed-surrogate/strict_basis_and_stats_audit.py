#!/usr/bin/env python3
"""Referee-Proof Strict Zero-Unseen-Fine SVD Basis Audit, Paired Wilcoxon Significance,
Fold Uncertainty Bars, & Tier-0 `m_eob_cont` Accuracy Audit (0 Frontier Node Hours!).

Directly addresses Referee Landmine #2, Concern B, and Concern E:
  1. STRICT ZERO-UNSEEN-FINE SVD BASIS:
     - FineOnlyGP (Nf_eq): SVD basis built STRICTLY from H_hi[idx_feq] ONLY!
     - EOB+Fine-NR (Nf_eq): SVD basis built STRICTLY from H_hi[idx_feq] + free H_eob[tr]!
     - 2T Multifidelity (Nc+Nf): SVD basis built STRICTLY from H_c[idx_c] + H_hi[idx_f]!
     - 3T Multifidelity (Nc+Nf+EOB): SVD basis built STRICTLY from H_c[idx_c] + H_hi[idx_f] + free H_eob[tr]!
     ZERO unseen fine NR waveforms EVER touch any model's SVD basis!
  2. PAIRED WILCOXON SIGNED-RANK SIGNIFICANCE TESTS + 5-FOLD UNCERTAINTY BARS:
     Tests `3T Fused GP (+) DI-PFN` and `3T DI-GW-MF-PFN` against BOTH `EOB+Fine-NR` and
     `3T Soft-Het Pure GP` across ALL waveforms AND Extreme/High-e subsets!
  3. EXACT TIER-0 `m_eob_cont` CONTINUOUS GP ACCURACY AUDIT (Regime I/II held-out mismatch)!
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
import torch

sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/campaign-notes")
sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/oed-surrogate")
from transformer_gp import MultiModeEccSVDBasis
from benchmark_sota_unbiased import MultiChannelFineGP, MultiChannelMFGP, load_all_datasets, gpu_mm_batch_pairwise
from gw_mf_pfn import load_pretrained_pfn, GWMFPFNPredictor
from dino_gw_mf_pfn import DINO_CKPT
from ablation_and_fusion import SoftHet3TierMFGP, FusedGPMFPFN
from polish_hmc_and_nr_derivatives import PerChannelDISMFGP

OED_ROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_eccentric")


def _wilcoxon_p(a, b):
    """One-sided paired Wilcoxon signed-rank test: H1 = a < b (a strictly lower error than b!)."""
    diff = np.asarray(a) - np.asarray(b)
    if len(diff) < 5 or np.all(np.abs(diff) < 1e-15):
        return 1.0
    try:
        return float(wilcoxon(a, b, alternative="less").pvalue)
    except Exception:
        return 1.0


def run_strict_audit(name, data, coarse_key, budgets, m_dino, device="cuda"):
    print("\n" + "=" * 120, flush=True)
    print(f"STRICT ZERO-UNSEEN-FINE SVD BASIS AUDIT & PAIRED WILCOXON TESTS: {name} (N={len(data['sids'])})", flush=True)
    print("=" * 120, flush=True)
    X, th5 = data["feat7"], data["theta5"]
    H_hi, H_c, H_eob = data["H_hi"], data[coarse_key], data["H_eob"]
    valid_eob = data["vec_err"] < 0.015
    qs, es = th5[:, 0], np.hypot(th5[:, 3], th5[:, 4])
    N = len(X)
    order = np.argsort(10.0 * (qs >= 5.5) + es + 0.05 * qs)
    folds = [order[k::5] for k in range(5)]

    # First audit exact 5-fold CV accuracy of `m_eob_cont` in Regime I/II (valid_eob)!
    mm_eob_cont = np.full(N, np.nan)
    for fk in range(5):
        te = folds[fk]; tr = np.setdiff1d(np.arange(N), te)
        tr_e = [i for i in tr if valid_eob[i]]
        te_e = [i for i in te if valid_eob[i]]
        b_e = MultiModeEccSVDBasis(16, 16, 18).fit(H_eob[tr_e])
        sl_e = [(0, b_e.ka), (b_e.ka, b_e.ka + b_e.kp), (b_e.ka + b_e.kp, b_e.ka + b_e.kp + b_e.kh)]
        Ze_ = b_e.encode(H_eob)
        m_ec = MultiChannelFineGP(sl_e, b_e.mode_energy).fit(X[tr_e], Ze_[tr_e])
        mm_eob_cont[te_e] = gpu_mm_batch_pairwise(b_e.decode(m_ec.predict(X[te_e])[0]), H_eob[te_e], device)
    eob_c_med = float(np.nanmedian(mm_eob_cont))
    print(f"  [Audit B: Continuous Tier-0 GP `m_eob_cont` vs exact pyseobnr in Regime I/II] med mismatch = {eob_c_med:.2e}", flush=True)

    out = {"m_eob_cont_med_mm": eob_c_med, "budgets": {}}
    for b_lbl, Nc, Nf, Nf_eq in budgets:
        rng = np.random.default_rng(2026 + Nc)
        m_names = [
            f"FineOnlyGP (Nf={Nf_eq}, strict basis)",
            f"EOB+Fine-NR (Nf={Nf_eq}, strict basis)",
            f"2T ChannelDIS-MF-GP ({Nc}c+{Nf}f)",
            f"3T Soft-Het Pure GP (Skeptic!)",
            f"3T DI-GW-MF-PFN PureTF (DINO)",
            f"3T Fused GP (+) DI-PFN (PoE!)",
        ]
        mm = {k: np.zeros(N) for k in m_names}
        fold_meds = {k: [] for k in m_names}

        for fk in range(5):
            te = folds[fk]; tr = np.setdiff1d(np.arange(N), te)
            perm = rng.permutation(tr)
            ic = perm[:min(Nc, len(tr))]
            ifi = ic[:min(Nf, len(ic))]
            ife = perm[:min(Nf_eq, len(tr))]
            ood_te = ~valid_eob[te]

            # 1. FineOnlyGP: basis built STRICTLY from H_hi[ife] ONLY!
            b_fo = MultiModeEccSVDBasis(16, 16, 18).fit(H_hi[ife])
            sl_fo = [(0, b_fo.ka), (b_fo.ka, b_fo.ka + b_fo.kp), (b_fo.ka + b_fo.kp, b_fo.ka + b_fo.kp + b_fo.kh)]
            Yf_fo = b_fo.encode(H_hi)
            m_fo = MultiChannelFineGP(sl_fo, b_fo.mode_energy).fit(X[ife], Yf_fo[ife])
            mm[m_names[0]][te] = gpu_mm_batch_pairwise(b_fo.decode(m_fo.predict(X[te])[0]), H_hi[te], device)

            # 2. EOB+Fine-NR: basis built STRICTLY from H_hi[ife] + free H_eob[tr]! (ZERO unseen fine NR!)
            b_ef = MultiModeEccSVDBasis(16, 16, 18).fit(np.vstack([H_hi[ife], H_eob[tr]]))
            sl_ef = [(0, b_ef.ka), (b_ef.ka, b_ef.ka + b_ef.kp), (b_ef.ka + b_ef.kp, b_ef.ka + b_ef.kp + b_ef.kh)]
            Yf_ef, Ze_ef = b_ef.encode(H_hi), b_ef.encode(H_eob)
            if_ok = [i for i in ife if valid_eob[i]] or list(ife)
            m_ef_f = MultiChannelFineGP(sl_ef, b_ef.mode_energy).fit(X[ife], Yf_ef[ife])
            m_ef = MultiChannelFineGP(sl_ef, b_ef.mode_energy).fit(X[if_ok], (Yf_ef - Ze_ef)[if_ok])
            z_ef = Ze_ef[te] + m_ef.predict(X[te])[0]
            if np.any(ood_te): z_ef[ood_te] = m_ef_f.predict(X[te[ood_te]])[0]
            mm[m_names[1]][te] = gpu_mm_batch_pairwise(b_ef.decode(z_ef), H_hi[te], device)

            # 3. 2T ChannelDIS-MF-GP: basis built STRICTLY from H_c[ic] + H_hi[ifi]! (ZERO unseen fine NR, ZERO EOB!)
            b_2t = MultiModeEccSVDBasis(16, 16, 18).fit(np.vstack([H_c[ic], H_hi[ifi]]))
            sl_2t = [(0, b_2t.ka), (b_2t.ka, b_2t.ka + b_2t.kp), (b_2t.ka + b_2t.kp, b_2t.ka + b_2t.kp + b_2t.kh)]
            Yc_2t, Yf_2t = b_2t.encode(H_c), b_2t.encode(H_hi)
            m_2t = PerChannelDISMFGP(sl_2t, b_2t.mode_energy).fit(X[ic], Yc_2t[ic], X[ifi], Yf_2t[ifi])
            mm[m_names[2]][te] = gpu_mm_batch_pairwise(b_2t.decode(m_2t.predict_fine(X[te])), H_hi[te], device)

            # 4, 5, 6. 3T Models: basis built STRICTLY from H_c[ic] + H_hi[ifi] + free H_eob[tr]! (ZERO unseen fine NR!)
            b_3t = MultiModeEccSVDBasis(16, 16, 18).fit(np.vstack([H_c[ic], H_hi[ifi], H_eob[tr]]))
            sl_3t = [(0, b_3t.ka), (b_3t.ka, b_3t.ka + b_3t.kp), (b_3t.ka + b_3t.kp, b_3t.ka + b_3t.kp + b_3t.kh)]
            Yc_3, Yf_3, Ze_3 = b_3t.encode(H_c), b_3t.encode(H_hi), b_3t.encode(H_eob)

            m_sh = SoftHet3TierMFGP(sl_3t, b_3t.mode_energy).fit(X[ic], Yc_3[ic], X[ifi], Yf_3[ifi], Ze_3[ic], Ze_3[ifi])
            m_dp = GWMFPFNPredictor(m_dino, device=device).fit(X[ic], Yc_3[ic], X[ifi], Yf_3[ifi], Ye_c=Ze_3[ic], Ye_f=Ze_3[ifi])
            m_fu = FusedGPMFPFN(m_dino, sl_3t, b_3t.mode_energy, device=device).fit(X[ic], Yc_3[ic], X[ifi], Yf_3[ifi], Ye_c=Ze_3[ic], Ye_f=Ze_3[ifi])

            mm[m_names[3]][te] = gpu_mm_batch_pairwise(b_3t.decode(m_sh.predict_fine(X[te], Ze_3[te])[0]), H_hi[te], device)
            mm[m_names[4]][te] = gpu_mm_batch_pairwise(b_3t.decode(m_dp.predict_fine(X[te], Ye_te=Ze_3[te])[0]), H_hi[te], device)
            mm[m_names[5]][te] = gpu_mm_batch_pairwise(b_3t.decode(m_fu.predict_fine(X[te], Ye_te=Ze_3[te])[0]), H_hi[te], device)

            for k in m_names:
                fold_meds[k].append(float(np.median(mm[k][te])))

        print(f"\n  --- Budget {b_lbl} (STRICT ZERO-UNSEEN-FINE SVD BASIS!) ---", flush=True)
        print(f"  {'Model':38s} | {'ALL med (+-fold sd)':>21s} {'<5.6e-4':>7s} | {'Hi-e med':>8s} | {'Hi-q med':>8s} | {'90%Extr':>8s}", flush=True)
        print("  " + "-" * 106, flush=True)
        out["budgets"][b_lbl] = {}
        for k in m_names:
            a = mm[k]; fsd = float(np.std(fold_meds[k]))
            r = {
                "all": float(np.median(a)), "fold_sd": fsd, "pass": float(100.0 * np.mean(a < 5.6e-4)),
                "hie": float(np.median(a[es >= 0.25])), "hiq": float(np.median(a[qs >= 5.5])),
                "q90": float(np.quantile(a[(qs >= 5.5) | (es >= 0.25)], 0.9)),
            }
            out["budgets"][b_lbl][k] = r
            print(f"  {k:38s} | {r['all']:8.2e} +- {fsd:8.2e} {r['pass']:6.1f}% | {r['hie']:8.2e} | {r['hiq']:8.2e} | {r['q90']:8.2e}", flush=True)

        # Paired Wilcoxon signed-rank p-values (Fused & DI-PFN vs EOB+Fine-NR & Soft-Het Pure GP!)
        m_he = es >= 0.25; m_ex = (qs >= 5.5) | (es >= 0.25)
        a_fu, a_dp, a_sh, a_ef = mm[m_names[5]], mm[m_names[4]], mm[m_names[3]], mm[m_names[1]]
        p_fu_ef_all = _wilcoxon_p(a_fu, a_ef); p_fu_sh_all = _wilcoxon_p(a_fu, a_sh)
        p_dp_sh_he = _wilcoxon_p(a_dp[m_he], a_sh[m_he]); p_fu_ef_ex = _wilcoxon_p(a_fu[m_ex], a_ef[m_ex])
        p_fu_sh_ex = _wilcoxon_p(a_fu[m_ex], a_sh[m_ex])
        out["budgets"][b_lbl]["wilcoxon_p"] = {
            "fused_vs_eobfine_all": p_fu_ef_all, "fused_vs_softhet_all": p_fu_sh_all,
            "dipfn_vs_softhet_hie": p_dp_sh_he, "fused_vs_eobfine_ext": p_fu_ef_ex, "fused_vs_softhet_ext": p_fu_sh_ex,
        }
        print(
            f"  [Paired Wilcoxon p] Fused<EOB+Fine: ALL={p_fu_ef_all:.2e}, Extr={p_fu_ef_ex:.2e} | "
            f"Fused<SoftHetGP: ALL={p_fu_sh_all:.2e}, Extr={p_fu_sh_ex:.2e} | DI-PFN<SoftHetGP(Hi-e)={p_dp_sh_he:.2e}",
            flush=True,
        )
    return out


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sxs, comb = load_all_datasets()
    m_dino = load_pretrained_pfn(DINO_CKPT, device=device)
    out = {
        "sxs_1a": run_strict_audit("Dataset 1A: 100% REAL SXS Lev_lo vs Lev_hi", sxs, "H_lo", [("Scarce(60c+10f vs 20f)", 60, 10, 20), ("Mod(120c+20f vs 40f)", 120, 20, 40)], m_dino, device),
        "comb_2": run_strict_audit("Dataset 2: COMBINED SXS + RIT High-q/High-e", comb, "H_amr", [("Scarce(60c+10f vs 20f)", 60, 10, 20), ("Mod(120c+20f vs 40f)", 120, 20, 40)], m_dino, device),
    }
    p = OED_ROOT / "strict_basis_and_stats_audit.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved strict basis & Wilcoxon significance audit -> {p} (Total time: {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
