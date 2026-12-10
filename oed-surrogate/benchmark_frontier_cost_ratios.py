#!/usr/bin/env python3
"""Hardware-Grounded Frontier MI250X Cost-Ratio Sweep (c_hi / c_lo = 5.0x [q=4], 9.1x [q=8], 16.3x [q=12])!
Uses the EXACT live-measured Frontier Dendro-GR coarse/fine cost ratios on the 12 Scarce High-q / High-e
(SXS + RIT Release 5) events at fixed total Frontier budget B_oed = 48 coarse-units (4 parallel rounds of 12),
comparing GPAL (PRD'24), Batch Fine-Only EIG, Batch EOB+Fine-NR EIG, Schur 2-Tier MF-EIG, and Schur 3-Tier MF-EIG!"""
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/campaign-notes")
sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/oed-surrogate")
from transformer_gp import MultiModeEccSVDBasis
from benchmark_sota_unbiased import load_all_datasets, run_oed_strategy_3block

OED_ROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_eccentric")


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, comb = load_all_datasets()
    X, th5 = comb["feat7"], comb["theta5"]
    H_hi, H_c, H_eob = comb["H_hi"], comb["H_amr"], comb["H_eob"]
    valid_eob = comb["vec_err"] < 0.015
    qs = th5[:, 0]; es = np.hypot(th5[:, 3], th5[:, 4])
    N = len(X)

    # Exact same 12 scarce high-q / high-e events as benchmark_sota_unbiased.py
    hiq_idx = np.where(qs >= 5.5)[0]
    hie_idx = np.where((qs < 5.5) & (es >= 0.25))[0]
    mod_idx = np.where((qs <= 4.1) & (es < 0.25))[0]
    comb_ev = [int(i) for i in dict.fromkeys(
        list(hiq_idx[np.linspace(0, len(hiq_idx) - 1, min(6, len(hiq_idx)), dtype=int)])
        + list(hie_idx[np.linspace(0, len(hie_idx) - 1, min(4, len(hie_idx)), dtype=int)])
        + list(mod_idx[np.linspace(0, len(mod_idx) - 1, 2, dtype=int)])
    )]

    # Precompute SVD encodings per event once!
    ev_cache = {}
    for ev in comb_ev:
        keep = [i for i in range(N) if i != ev]
        basis = MultiModeEccSVDBasis(16, 16, 18).fit(np.vstack([H_c[keep], H_hi[keep]]))
        slices = [(0, basis.ka), (basis.ka, basis.ka + basis.kp), (basis.ka + basis.kp, basis.ka + basis.kp + basis.kh)]
        ev_cache[ev] = (basis, slices, basis.encode(H_c), basis.encode(H_hi), basis.encode(H_eob))

    strats = [
        ("gpal_fine_imse",     "1. GPAL Fine-Only IMSE (PRD'24)"),
        ("batch_fine_eig",     "2. Batch Fine-Only Goal EIG"),
        ("batch_eob_fine_eig", "3. Batch EOB + Fine-NR Goal EIG"),
        ("schur_2tier_mf_eig", "4. Schur Batch 2-Tier MF-EIG"),
        ("schur_3tier_mf_eig", "5. Schur Batch 3-Tier MF-EIG"),
    ]
    # Exact measured Frontier MI250X Dendro-GR coarse/fine cost ratios!
    # At q=12 (c_hi=16.3), scale B_oed = 66 (4 rounds of 16.5) so fine-only gets 4 fine runs (1/round, feasible!)
    configs = [
        ("Frontier q=4  (c_hi/c_lo = 5.0x)",  5.0, 40.0, 10.0, 10, 4),
        ("Frontier q=8  (c_hi/c_lo = 9.1x)",  9.1, 56.0, 14.0, 12, 3),
        ("Frontier q=12 (c_hi/c_lo = 16.3x)", 16.3, 66.0, 16.5, 16, 2),
    ]
    out_all = {}
    print("\n" + "=" * 114, flush=True)
    print("FRONTIER HARDWARE-GROUNDED COST-RATIO SWEEP (12 Scarce High-q / High-e Events, 4 Parallel HPC Rounds)", flush=True)
    print("=" * 114, flush=True)

    for lbl_c, c_hi, tot_b, bat_b, ni_c, ni_f in configs:
        print(f"\n  === {lbl_c} | B_init={ni_c + ni_f*c_hi:.1f}, B_oed={tot_b:.1f} (4 rounds of {bat_b:.1f}) ===", flush=True)
        print(f"  {'Strategy':34s} | {'Med KL':>8s} | {'Mean KL':>8s} | {'Med MM':>9s} | {'Avg(C,F)':>10s}", flush=True)
        print("  " + "-" * 80, flush=True)
        out_all[lbl_c] = {}
        for sk, slbl in strats:
            kls, mms, acs, afs = [], [], [], []
            for k_ev, ev in enumerate(comb_ev):
                basis, slices, Yc, Yf, Ze = ev_cache[ev]
                met, _, _, _, _ = run_oed_strategy_3block(
                    ev, X, th5, H_hi, H_c, H_eob, basis, slices, Yc, Yf, Ze, valid_eob,
                    sk, 1.0, c_hi, tot_b, bat_b, ni_c, ni_f, 25.0, device, seed=9100 + k_ev
                )
                kls.append(met["kl"]); mms.append(met["ev_mm"]); acs.append(met["ac"]); afs.append(met["af"])
            out_all[lbl_c][sk] = {
                "med_kl": float(np.median(kls)), "mean_kl": float(np.mean(kls)),
                "med_mm": float(np.median(mms)), "avg_c": float(np.mean(acs)), "avg_f": float(np.mean(afs)),
            }
            print(f"  {slbl:34s} | {np.median(kls):8.4f} | {np.mean(kls):8.4f} | {np.median(mms):9.2e} | ({np.mean(acs):4.1f},{np.mean(afs):3.1f})", flush=True)

    out_p = OED_ROOT / "frontier_cost_ratio_sweep.json"
    out_p.write_text(json.dumps(out_all, indent=2))
    print(f"\nSaved -> {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
