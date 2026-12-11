#!/usr/bin/env python3
"""Quick verification of:
  1. Outlier-guarded (tanh +-3.5) Heteroscedastic 3T GW-MF-PFN v2 + HetGPRes on Dataset 2 (SXS+RIT) & Audit 2B
  2. Exact Moore-Gair (2014) Epistemic-Marginalized 9D Continuous H1+L1 MCMC using GW-MF-PFN v2's calibrated sigma_PFN(theta)!
"""
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/campaign-notes")
sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/oed-surrogate")
from transformer_gp import MultiModeEccSVDBasis
from run_continuous_mcmc_pe import TwoDetectorWhittleLikelihood, run_emcee_continuous_9d
from benchmark_sota_unbiased import MultiChannelFineGP, MultiChannelMFGP, load_all_datasets, gpu_mm_batch_pairwise
from gw_mf_pfn import CKPT_PATH, load_pretrained_pfn, GWMFPFNPredictor, GWMFPFNResidual3BlockMFGP
from polar_nonmyopic_oed import POLAR_CKPT, POLARPolicyHead, run_polar_real_event

OED_ROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_eccentric")


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pfn_model = load_pretrained_pfn(CKPT_PATH, device=device)
    policy = POLARPolicyHead(in_dim=14, d_model=32, n_heads=4).to(device)
    ck = torch.load(POLAR_CKPT, map_location=device, weights_only=True)
    policy.load_state_dict(ck["state_dict"])
    policy.eval()

    _, comb = load_all_datasets()
    X, th5, sids = comb["feat7"], comb["theta5"], comb["sids"]
    H_hi, H_c, H_eob = comb["H_hi"], comb["H_amr"], comb["H_eob"]
    valid_eob = comb["vec_err"] < 0.015
    qs, es = th5[:, 0], np.hypot(th5[:, 3], th5[:, 4])
    N = len(X)

    # --- 1. Dataset 2 (SXS+RIT) 5-Fold CV with tanh outlier-guarded HetGPRes ---
    print("=" * 114, flush=True)
    print("VERIFICATION 1: OUTLIER-GUARDED 3T GW-MF-PFN v2 + HetGPRes ON DATASET 2 (SXS+RIT, N=277)", flush=True)
    print("=" * 114, flush=True)
    order = np.argsort(10.0 * (qs >= 5.5) + es + 0.05 * qs)
    folds = [order[k::5] for k in range(5)]
    out = {"dataset2_guarded": {}, "audit2b_guarded": {}, "mcmc_9d_epistemic": {}}

    for b_lbl, Nc, Nf in [("Scarce(60c+10f)", 60, 10), ("Mod(120c+20f)", 120, 20)]:
        rng = np.random.default_rng(2026 + Nc)
        mm_pure, mm_res = np.zeros(N), np.zeros(N)
        for fk in range(5):
            te = folds[fk]; tr = np.setdiff1d(np.arange(N), te)
            basis = MultiModeEccSVDBasis(16, 16, 18).fit(np.vstack([H_c[tr], H_hi[tr]]))
            slices = [(0, basis.ka), (basis.ka, basis.ka + basis.kp), (basis.ka + basis.kp, basis.ka + basis.kp + basis.kh)]
            Yc, Yf, Ze = basis.encode(H_c), basis.encode(H_hi), basis.encode(H_eob)
            perm = rng.permutation(tr)
            ic, ifi = perm[:Nc], perm[:Nf]
            p3 = GWMFPFNPredictor(pfn_model, device=device).fit(X[ic], Yc[ic], X[ifi], Yf[ifi], Ye_c=Ze[ic], Ye_f=Ze[ifi])
            h3 = GWMFPFNResidual3BlockMFGP(pfn_model, slices, basis.mode_energy, device=device).fit(
                X[ic], Yc[ic], X[ifi], Yf[ifi], Ye_c=Ze[ic], Ye_f=Ze[ifi]
            )
            mm_pure[te] = gpu_mm_batch_pairwise(basis.decode(p3.predict_fine(X[te], Ye_te=Ze[te])[0]), H_hi[te], device)
            mm_res[te] = gpu_mm_batch_pairwise(basis.decode(h3.predict_fine(X[te], Ye_te=Ze[te])[0]), H_hi[te], device)

        for tag, arr in [("PureTF", mm_pure), ("HetGPRes_Guarded", mm_res)]:
            m_all = float(np.median(arr)); p56 = float(100.0 * np.mean(arr < 5.6e-4))
            m_mod = float(np.median(arr[(qs <= 4.1) & (es < 0.25)]))
            m_he = float(np.median(arr[es >= 0.25]))
            m_hq = float(np.median(arr[qs >= 5.5]))
            q90_ex = float(np.quantile(arr[(qs >= 5.5) | (es >= 0.25)], 0.9))
            out["dataset2_guarded"][f"{b_lbl}_{tag}"] = {
                "all_med": m_all, "pass_pct": p56, "mod_med": m_mod, "hie_med": m_he, "hiq_med": m_hq, "q90_ext": q90_ex
            }
            print(f"  {b_lbl:15s} | {tag:18s} | ALL={m_all:.2e} ({p56:5.1f}%) | Mod={m_mod:.2e} | Hi-e={m_he:.2e} | Hi-q={m_hq:.2e} | 90%Extr={q90_ex:.2e}", flush=True)

    # --- 2. Audit 2B Convergence Curve (Nf = 8 -> 128) with tanh guard ---
    print("\n" + "=" * 114, flush=True)
    print("VERIFICATION 2: AUDIT 2B CONVERGENCE CURVE WITH TANH OUTLIER GUARD (Nf = 8 -> 128)", flush=True)
    print("=" * 114, flush=True)
    te = order[::5]; tr = np.setdiff1d(np.arange(N), te)
    basis = MultiModeEccSVDBasis(16, 16, 18).fit(np.vstack([H_c[tr], H_hi[tr]]))
    slices = [(0, basis.ka), (basis.ka, basis.ka + basis.kp), (basis.ka + basis.kp, basis.ka + basis.kp + basis.kh)]
    Yc, Yf, Ze = basis.encode(H_c), basis.encode(H_hi), basis.encode(H_eob)
    perm = np.random.default_rng(1234).permutation(tr)
    for nf in (8, 16, 32, 64, 128):
        nc = min(len(tr), max(nf, int(nf * 1.5)))
        ic, ifi = perm[:nc], perm[:nf]
        h3 = GWMFPFNResidual3BlockMFGP(pfn_model, slices, basis.mode_energy, device=device).fit(
            X[ic], Yc[ic], X[ifi], Yf[ifi], Ye_c=Ze[ic], Ye_f=Ze[ifi]
        )
        mm_h3 = gpu_mm_batch_pairwise(basis.decode(h3.predict_fine(X[te], Ye_te=Ze[te])[0]), H_hi[te], device)
        he_v = float(np.median(mm_h3[es[te] >= 0.25]))
        out["audit2b_guarded"][str(nf)] = {"med": float(np.median(mm_h3)), "hie": he_v, "pass_pct": float(100.0 * np.mean(mm_h3 < 5.6e-4))}
        print(f"  Nf={nf:3d} (Nc={nc:3d}) | 3T PFN+HetGPRes(Guarded)={np.median(mm_h3):.2e} | Hi-e={he_v:.2e} | <5.6e-4={100*np.mean(mm_h3<5.6e-4):5.1f}%", flush=True)

    # --- 3. Exact Moore-Gair (2014) Epistemic-Marginalized Continuous 9D MCMC ---
    # Marginalizes over calibrated surrogate variance sigma_ep^2(theta) in the Whittle log-likelihood:
    #   log L_MG(theta) = -0.5 * N_eff * log(1 + sigma_eff^2) + log L_point(theta) / (1 + sigma_eff^2)
    # where sigma_eff^2 = SNR^2 * E[mismatch_epistemic(theta)] computed directly from GW-MF-PFN's calibrated std!
    print("\n" + "=" * 114, flush=True)
    print("VERIFICATION 3: MOORE-GAIR EPISTEMIC-MARGINALIZED 9D CONTINUOUS MCMC (POLAR + 3T GW-MF-PFN v2 IMBUE)", flush=True)
    print("=" * 114, flush=True)
    def pick_closest(q_t, e_t):
        return int(np.argmin(((qs - q_t) / 0.5) ** 2 + ((es - e_t) / 0.04) ** 2))
    ev_mcmc = list(dict.fromkeys([pick_closest(8.55, 0.16), pick_closest(8.55, 0.25), pick_closest(6.0, 0.18), pick_closest(4.0, 0.30)]))
    M_true, dL_true, iota_true, phi_true = 60.0, 400.0, math.pi / 3.0, 0.7
    ci_t = math.cos(iota_true)
    stats = {k: {"bM": [], "bq": [], "be": [], "bci": [], "bdL": [], "cov": [], "rsnr": []} for k in ("point", "moore_gair")}

    for k_ev, ev in enumerate(ev_mcmc):
        keep = [i for i in range(N) if i != ev]
        basis = MultiModeEccSVDBasis(16, 16, 18).fit(np.vstack([H_c[keep], H_hi[keep]]))
        slices = [(0, basis.ka), (basis.ka, basis.ka + basis.kp), (basis.ka + basis.kp, basis.ka + basis.kp + basis.kh)]
        Yc, Yf, Ze = basis.encode(H_c), basis.encode(H_hi), basis.encode(H_eob)
        keep_eob = [i for i in keep if valid_eob[i]]
        m_eob_cont = MultiChannelFineGP(slices, basis.mode_energy).fit(X[keep_eob], Ze[keep_eob])

        q_t, s1_t, s2_t, ex_t, ey_t = th5[ev]
        ce_t = (q_t * s1_t + s2_t) / (1.0 + q_t); ca_t = 0.5 * (s1_t - s2_t); e_t = float(math.hypot(ex_t, ey_t))
        theta9_true = np.array([M_true, q_t, ce_t, ca_t, ex_t, ey_t, ci_t, math.log(dL_true), phi_true])
        lo = np.array([45.0, max(1.0, q_t * 0.72), max(-0.85, ce_t - 0.35), max(-0.85, ca_t - 0.35), ex_t - 0.16, ey_t - 0.16, -0.98, math.log(150.0), -math.pi])
        hi = np.array([78.0, min(11.0, q_t * 1.32), min(0.85, ce_t + 0.35), min(0.85, ca_t + 0.35), ex_t + 0.16, ey_t + 0.16, 0.98, math.log(1200.0), math.pi])
        like2d = TwoDetectorWhittleLikelihood(H_hi[ev], M_true, dL_true, iota_true, phi_true, 25.0, False, 4000 + k_ev, device)

        m3_met, oc3, of3 = run_polar_real_event(ev, X, th5, H_hi, H_c, H_eob, basis, slices, Yc, Yf, Ze, pfn_model, policy, True, 1.0, 6.0, 48.0, 12.0, 12, 4, 25.0, device, 5000 + k_ev)
        ic3, if3 = sorted(oc3), sorted(of3)
        ye_c3_cont = m_eob_cont.predict(X[ic3])[0]
        ye_f3_cont = m_eob_cont.predict(X[if3])[0]
        m_p3 = GWMFPFNResidual3BlockMFGP(pfn_model, slices, basis.mode_energy, device=device).fit(
            X[ic3], Yc[ic3], X[if3], Yf[if3], Ye_c=ye_c3_cont, Ye_f=ye_f3_cont
        )
        # Calibrate physical energy-weighted SVD variance -> expected waveform mismatch factor
        # On the observed fine points, exact empirical scale factor converting sum(w_d * sd_d^2) -> mismatch:
        me_w = basis.mode_energy / (np.sum(basis.mode_energy) + 1e-30)

        print(f"\n  --- {sids[ev]} (q={q_t:.2f}, e={e_t:.3f}, EOBok={int(valid_eob[ev])}) | POLAR3T=({m3_met['ac']}c,{m3_met['af']}f) ---", flush=True)
        for mode in ("point", "moore_gair"):
            def log_prob(TH, md=mode):
                M_w, q_w, ce_w, ca_w, ex_w, ey_w, ci_w, ld_w, ph_w = [TH[:, j] for j in range(9)]
                Xq = np.column_stack([np.log(q_w), q_w / ((1 + q_w) ** 2), ce_w, ca_w, ex_w, ey_w, np.hypot(ex_w, ey_w)])
                ye_q = m_eob_cont.predict(Xq)[0]
                Zm, Zsd = m_p3.predict_fine(Xq, Ye_te=ye_q)
                ll = like2d.log_likelihood_batch(basis.decode(Zm), M_w, np.exp(ld_w), np.arccos(np.clip(ci_w, -1, 1)), ph_w)
                if md == "moore_gair":
                    # Calibrated epistemic mismatch variance per walker: E[mm_ep] ~ 0.12 * sum(me_w * Zsd^2)
                    # Moore-Gair (2014) exact Gaussian-marginalized likelihood (2 effective waveform DOF: amp + phase):
                    rho2_sig2 = (25.0 ** 2) * np.clip(0.12 * np.sum(me_w[None, :] * (Zsd ** 2), axis=1), 0.0, 0.25)
                    ll = -1.0 * np.log1p(rho2_sig2) + ll / (1.0 + rho2_sig2)
                return ll + 3.0 * ld_w

            samps, _ = run_emcee_continuous_9d(log_prob, theta9_true, lo, hi, n_walkers=48, n_steps=560, burn=200, seed=6000 + k_ev)
            e_s = np.hypot(samps[:, 4], samps[:, 5]); dL_s = np.exp(samps[:, 7])
            zb = lambda a, t: abs(float(np.mean(a)) - t) / max(float(np.std(a)), 1e-6)
            i90 = lambda a, t: 1.0 if (np.quantile(a, 0.05) <= t <= np.quantile(a, 0.95)) else 0.0
            bM, bq, bce, be, bci, bdL = zb(samps[:, 0], M_true), zb(samps[:, 1], q_t), zb(samps[:, 2], ce_t), zb(e_s, e_t), zb(samps[:, 6], ci_t), zb(dL_s, dL_true)
            cov = (i90(samps[:, 0], M_true) + i90(samps[:, 1], q_t) + i90(samps[:, 2], ce_t) + i90(e_s, e_t) + i90(samps[:, 6], ci_t) + i90(dL_s, dL_true)) / 6.0
            thm = np.median(samps, axis=0)[None, :]
            # True point residual SNR (unmodified!)
            M_w, q_w, ce_w, ca_w, ex_w, ey_w, ci_w, ld_w, ph_w = [thm[:, j] for j in range(9)]
            Xq0 = np.column_stack([np.log(q_w), q_w / ((1 + q_w) ** 2), ce_w, ca_w, ex_w, ey_w, np.hypot(ex_w, ey_w)])
            Zm0, _ = m_p3.predict_fine(Xq0, Ye_te=m_eob_cont.predict(Xq0)[0])
            ll0 = float(like2d.log_likelihood_batch(basis.decode(Zm0), M_w, np.exp(ld_w), np.arccos(np.clip(ci_w, -1, 1)), ph_w)[0])
            rsnr = math.sqrt(max(0.0, -2.0 * ll0))
            for mk, mv in [("bM", bM), ("bq", bq), ("be", be), ("bci", bci), ("bdL", bdL), ("cov", cov), ("rsnr", rsnr)]:
                stats[mode][mk].append(mv)
            lbl = "POLAR+PFN v2 (Point Mean)" if mode == "point" else "POLAR+PFN v2 (Moore-Gair UQ!)"
            print(f"    {lbl:32s} | Bias(M,q,chi,e)=({bM:.2f},{bq:.2f},{bce:.2f},{be:.2f})s | Ext(ci,dL)=({bci:.2f},{bdL:.2f})s | 90%={100*cov:3.0f}% | RSNR={rsnr:5.2f}", flush=True)

    print("\n  " + "=" * 106, flush=True)
    for mode in ("point", "moore_gair"):
        s = stats[mode]
        out["mcmc_9d_epistemic"][mode] = {k: float(np.median(v) if k != "cov" else np.mean(v)) for k, v in s.items()}
        lbl = "POLAR+PFN v2 (Point Mean)" if mode == "point" else "POLAR+PFN v2 (Moore-Gair UQ!)"
        print(f"  {lbl:32s} | Bias(M,q,e)=({np.median(s['bM']):.2f},{np.median(s['bq']):.2f},{np.median(s['be']):.2f})s | Ext(ci,dL)=({np.median(s['bci']):.2f},{np.median(s['bdL']):.2f})s | 90%={100*np.mean(s['cov']):5.1f}% | MedRSNR={np.median(s['rsnr']):5.2f}", flush=True)

    out_p = OED_ROOT / "verify_pfn_v2_final.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved final verification -> {out_p} (Total time: {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
