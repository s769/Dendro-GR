#!/usr/bin/env python3
"""Step 2 Benchmark: Honest Comparison of Multifidelity Surrogates in the Scarce Eccentric BBH Regime.

Compares:
  1. FineOnlyGP         (standard single-fidelity GP surrogate, N_fine runs only)
  2. CoarseOnlyGP       (single-fidelity GP trained ONLY on coarse runs - checks coarse bias floor!)
  3. MFCoKrigingGP      (Kennedy & O'Hagan 2000 exact block-matrix multi-fidelity Co-Kriging GP)
  4. MFWaveFormer       (Resolution-Conditioned Multifidelity Transformer Ensemble on PyTorch ROCm)

Tested across BOTH:
  - Suite A: 100% Real SXS Multi-Resolution Eccentric Catalog (Lev_lo vs Lev_hi)
  - Suite B: Real SXS Lev_hi + Dendro-Calibrated Coarse BSSN/AMR Tier (~1e-2 coarse bias, 10x cheaper)
across scarce training budgets (N_coarse, N_fine) with exact continuous-t_c aLIGO M60 & M100 mismatches,
UQ calibration, and millisecond inference throughput!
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
from mf_surrogates import WaveformSVDBasis, FineOnlyGP, MFCoKrigingGP, MFWaveFormerEnsemble

OED_ROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_eccentric")


def eval_surrogate_mismatches(A_pred, P_pred, A_true, P_true, dt=2.0):
    m60, m100 = [], []
    for i in range(len(A_true)):
        hp = np.maximum(A_pred[i], 0.0) * np.exp(1j * P_pred[i])
        ht = A_true[i] * np.exp(1j * P_true[i])
        m60.append(bm.continuous_tc_mismatch(hp, ht, dt, mass=60.0))
        m100.append(bm.continuous_tc_mismatch(hp, ht, dt, mass=100.0))
    return np.array(m60), np.array(m100)


def run_suite(data, suite_name, A_coarse, P_coarse, budgets, device):
    X = data["feat7"]
    A_hi, P_hi = data["A_hi"], data["P_hi"]
    N = len(X)
    rng = np.random.default_rng(42)
    perm = rng.permutation(N)
    n_test = max(30, N // 5)
    te_idx = perm[:n_test]
    pool_idx = perm[n_test:]

    # Fit lossless SVD basis strictly on training pool coarse + fine!
    basis = WaveformSVDBasis(k_amp=22, k_ph=22).fit(
        np.vstack([A_coarse[pool_idx], A_hi[pool_idx]]),
        np.vstack([P_coarse[pool_idx], P_hi[pool_idx]]),
    )
    # Check SVD truncation floor on held-out test set!
    Z_te_true = basis.encode(A_hi[te_idx], P_hi[te_idx])
    A_svd, P_svd = basis.decode(Z_te_true)
    svd_60, svd_100 = eval_surrogate_mismatches(A_svd, P_svd, A_hi[te_idx], P_hi[te_idx])

    Y_c_all = basis.encode(A_coarse, P_coarse)
    Y_f_all = basis.encode(A_hi, P_hi)

    print("\n" + "=" * 112)
    print(f"SCARCE ECCENTRIC SURROGATE BENCHMARK — {suite_name} (N_total={N}, N_test={n_test})")
    print(f"  SVD Basis (22+22 modes) lossless floor: M60 med={np.median(svd_60):.2e} (90%={np.quantile(svd_60,0.9):.2e}) | M100 med={np.median(svd_100):.2e}")
    print("=" * 112)
    print(f"  {'(Nc, Nf)':>10s} | {'Surrogate Model':24s} | {'M60 med':>9s} | {'M60 90%':>9s} | {'M100 med':>9s} | {'<5.6e-4':>8s} | {'UQ 68/95%':>10s} | {'Speed':>10s}")
    print("  " + "-" * 106)

    records = []
    for (nc, nf) in budgets:
        nc = min(nc, len(pool_idx))
        nf = min(nf, len(pool_idx))
        idx_c = pool_idx[:nc]
        idx_f = pool_idx[:nf]

        # 1) FineOnlyGP (nf fine runs only)
        t0 = time.time()
        m_fgp = FineOnlyGP().fit(X[idx_f], Y_f_all[idx_f])
        Z_p, Z_sd = m_fgp.predict(X[te_idx])
        dt_ms = (time.time() - t0) * 1000.0
        Ap, Pp = basis.decode(Z_p)
        m60, m100 = eval_surrogate_mismatches(Ap, Pp, A_hi[te_idx], P_hi[te_idx])
        z = np.abs(Z_p - Z_te_true) / np.maximum(Z_sd, 1e-6)
        print(f"  {f'({0},{nf})':>10s} | {'1. FineOnlyGP (NRSur)':24s} | {np.median(m60):9.2e} | {np.quantile(m60,0.9):9.2e} | {np.median(m100):9.2e} | {int(np.sum(m60<5.6e-4)):3d}/{n_test:<3d} | {100*np.mean(z<1):4.0f}/{100*np.mean(z<2):4.0f}% | {len(te_idx)/(max(dt_ms,1e-3)/1e3):7.0f}/s")
        records.append({"nc": 0, "nf": nf, "model": "FineOnlyGP", "m60_med": float(np.median(m60)), "m60_90": float(np.quantile(m60, 0.9)), "m100_med": float(np.median(m100))})

        if nc == 0:
            continue

        # 2) CoarseOnlyGP (nc coarse runs only, ZERO fine runs!)
        m_cgp = FineOnlyGP().fit(X[idx_c], Y_c_all[idx_c])
        Z_p, Z_sd = m_cgp.predict(X[te_idx])
        Ap, Pp = basis.decode(Z_p)
        m60, m100 = eval_surrogate_mismatches(Ap, Pp, A_hi[te_idx], P_hi[te_idx])
        z = np.abs(Z_p - Z_te_true) / np.maximum(Z_sd, 1e-6)
        print(f"  {f'({nc},{0})':>10s} | {'2. CoarseOnlyGP (0f)':24s} | {np.median(m60):9.2e} | {np.quantile(m60,0.9):9.2e} | {np.median(m100):9.2e} | {int(np.sum(m60<5.6e-4)):3d}/{n_test:<3d} | {100*np.mean(z<1):4.0f}/{100*np.mean(z<2):4.0f}% | {'—':>10s}")
        records.append({"nc": nc, "nf": 0, "model": "CoarseOnlyGP", "m60_med": float(np.median(m60)), "m60_90": float(np.quantile(m60, 0.9)), "m100_med": float(np.median(m100))})

        # 3) MFCoKrigingGP (nc coarse + nf fine)
        m_mfgp = MFCoKrigingGP(rho=1.0).fit(X[idx_c], Y_c_all[idx_c], X[idx_f], Y_f_all[idx_f])
        t0 = time.time()
        Z_p, Z_sd = m_mfgp.predict_fine(X[te_idx])
        t_inf = max(time.time() - t0, 1e-5)
        Ap, Pp = basis.decode(Z_p)
        m60, m100 = eval_surrogate_mismatches(Ap, Pp, A_hi[te_idx], P_hi[te_idx])
        z = np.abs(Z_p - Z_te_true) / np.maximum(Z_sd, 1e-6)
        print(f"  {f'({nc},{nf})':>10s} | {'3. MFCoKrigingGP (K&O)':24s} | {np.median(m60):9.2e} | {np.quantile(m60,0.9):9.2e} | {np.median(m100):9.2e} | {int(np.sum(m60<5.6e-4)):3d}/{n_test:<3d} | {100*np.mean(z<1):4.0f}/{100*np.mean(z<2):4.0f}% | {len(te_idx)/t_inf:7.0f}/s")
        records.append({"nc": nc, "nf": nf, "model": "MFCoKrigingGP", "m60_med": float(np.median(m60)), "m60_90": float(np.quantile(m60, 0.9)), "m100_med": float(np.median(m100))})

        # 4) MFWaveFormer (Resolution-Conditioned Transformer Ensemble on ROCm GPU)
        m_tf = MFWaveFormerEnsemble(n_ens=6, d_model=64, n_heads=4, n_layers=2, epochs=450, device=device).fit(
            X[idx_c], Y_c_all[idx_c], X[idx_f], Y_f_all[idx_f]
        )
        t0 = time.time()
        Z_p, Z_sd = m_tf.predict_fine(X[te_idx])
        t_inf = max(time.time() - t0, 1e-5)
        Ap, Pp = basis.decode(Z_p)
        m60, m100 = eval_surrogate_mismatches(Ap, Pp, A_hi[te_idx], P_hi[te_idx])
        z = np.abs(Z_p - Z_te_true) / np.maximum(Z_sd, 1e-6)
        print(f"  {f'({nc},{nf})':>10s} | {'4. MFWaveFormer (ROCm)':24s} | {np.median(m60):9.2e} | {np.quantile(m60,0.9):9.2e} | {np.median(m100):9.2e} | {int(np.sum(m60<5.6e-4)):3d}/{n_test:<3d} | {100*np.mean(z<1):4.0f}/{100*np.mean(z<2):4.0f}% | {len(te_idx)/t_inf:7.0f}/s")
        records.append({"nc": nc, "nf": nf, "model": "MFWaveFormer", "m60_med": float(np.median(m60)), "m60_90": float(np.quantile(m60, 0.9)), "m100_med": float(np.median(m100))})
        print("  " + "-" * 106)
    return records


def main():
    device = "cpu"
    if torch.cuda.is_available():
        try:
            _ = (torch.zeros(4, device="cuda") + 1.0).sum().item()
            device = "cuda"
        except Exception:
            device = "cpu"
    print(f"Running Multifidelity Surrogate Benchmark on device={device} (torch {torch.__version__})")
    data = np.load(OED_ROOT / "eccentric_oed_dataset.npz", allow_pickle=True)
    budgets = [(60, 12), (90, 15), (120, 20), (120, 40)]
    r_a = run_suite(data, "SUITE A: 100% Real SXS Multi-Resolution (Lev_lo vs Lev_hi)", data["A_lo"], data["P_lo"], budgets, device)
    r_b = run_suite(data, "SUITE B: Real SXS Lev_hi + Dendro-Calibrated Coarse AMR Tier", data["A_amr"], data["P_amr"], budgets, device)
    (OED_ROOT / "surrogate_benchmark_results.json").write_text(json.dumps({"suite_A": r_a, "suite_B": r_b}, indent=2))


if __name__ == "__main__":
    main()
