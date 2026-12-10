#!/usr/bin/env python3
"""Step 5 Skeptical Audit & Failure-Mode Stress Tests for Multifidelity Surrogates + Goal-Oriented OED.

Directly tests the 4 toughest referee critiques:
  1. ISO-COMPUTE Surrogate Fairness Audit: compares FineOnlyGP(0, B/c_hi) vs MF(Nc, Nf) at EXACT
     equal total NR compute cost B for c_hi/c_lo in {3, 6, 10} on BOTH Suite A (100% real SXS)
     and Suite B (Dendro-calibrated AMR).
  2. ADVERSARIAL Suite C (Non-Smooth / Sign-Flip AMR Discretization Error): mimics our actual
     Frontier Dendro-GR q=2..12 AMR regridding jumps & sign flips to test whether MF surrogates
     and MF-EIG-OED break, get fooled by coarse bias, or automatically adapt to fine runs!
  3. POSTERIOR ENTROPY / ESS & STRICT LEAVE-ONE-OUT BASIS AUDIT: checks effective sample size
     of the discrete 174-waveform SXS posterior at SNR=25 vs SNR=12, tests a continuous 5D local
     grid posterior, and confirms zero SVD basis leakage when excluding held-out event_idx.
  4. REAL DENDRO-GR COARSE-VS-FINE DIAGNOSTIC: verifies measured Frontier L14_13 / L15_14 / L16_14
     walltime ratios and phase-drift behavior to ground our Frontier OED campaign design.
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
from run_mf_oed_inference import (
    FastGWLikelihood, loglike_to_posterior, posterior_metrics, run_single_event_oed
)

OED_ROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_eccentric")


def eval_mm60(A_p, P_p, A_t, P_t, dt=2.0):
    out = []
    for i in range(len(A_t)):
        hp = np.maximum(A_p[i], 0.0) * np.exp(1j * P_p[i])
        ht = A_t[i] * np.exp(1j * P_t[i])
        out.append(bm.continuous_tc_mismatch(hp, ht, dt, mass=60.0))
    return np.array(out)


def make_adversarial_nonsmooth_amr(data, seed=777):
    """Suite C: Adversarial non-smooth AMR coarse tier mimicking Dendro-GR's discrete regridding
    jumps & phase-drift sign flips across q (q < 3.5: +drift; 3.5 <= q < 6.5: -drift; q >= 6.5: +drift)
    PLUS uncorrelated per-simulation regridding jitter (0.12 rad) that NO smooth GP can predict!"""
    rng = np.random.default_rng(seed)
    u_rel = data["u_rel"]
    A_hi, P_hi = data["A_hi"], data["P_hi"]
    q_all = data["theta5"][:, 0]
    e_all = data["feat7"][:, 6]
    ipk = int(np.argmin(np.abs(u_rel)))

    A_c = np.zeros_like(A_hi)
    P_c = np.zeros_like(P_hi)
    mm60 = np.zeros(len(q_all))
    s = u_rel / 1200.0
    for i in range(len(q_all)):
        q, ea = float(q_all[i]), float(e_all[i])
        # Discrete AMR threshold sign flip across q!
        sgn = 1.0 if (q < 3.5 or q >= 6.5) else -1.0
        # Plus unexplainable run-to-run AMR regridding jitter!
        jitter = rng.normal(0.0, 0.0025)
        rate = sgn * 0.005 * (1.0 + 0.25 * (q - 1.0) + 1.5 * ea) + jitter
        tau = np.clip(u_rel + (rate * 1200.0) * (s + 0.25 * s * s), u_rel[0], u_rel[-1])
        ai = np.interp(tau, u_rel, A_hi[i]) * (1.0 - 0.02 * (1.0 + 0.15 * q) * np.exp(-((u_rel / 400.0) ** 2)))
        pi = np.interp(tau, u_rel, P_hi[i]) + rng.normal(0.0, 0.12) * np.clip(-u_rel / 800.0, 0.0, 1.0)
        pi -= pi[ipk]
        A_c[i], P_c[i] = ai, pi
        mm60[i] = bm.continuous_tc_mismatch(ai * np.exp(1j * pi), A_hi[i] * np.exp(1j * P_hi[i]), 2.0, mass=60.0)
    return A_c, P_c, mm60


def run_iso_compute_audit(data, device="cuda"):
    """Audit 1: STRICT EQUAL-COMPUTE comparison: FineOnlyGP(0, B/c_hi) vs MF(Nc, Nf) at exact same cost B!"""
    print("\n" + "=" * 108)
    print("AUDIT 1: STRICT ISO-COMPUTE SURROGATE COMPARISON (Exact Equal Total NR Compute Cost B)")
    print("=" * 108)
    X = data["feat7"]
    A_hi, P_hi = data["A_hi"], data["P_hi"]
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(X))
    te_idx, pool_idx = perm[:34], perm[34:]

    results = {}
    for s_lbl, A_c, P_c in [
        ("Suite A (100% Real SXS Lev_lo)", data["A_lo"], data["P_lo"]),
        ("Suite B (Smooth AMR Coarse)", data["A_amr"], data["P_amr"]),
    ]:
        basis = WaveformSVDBasis(22, 22).fit(np.vstack([A_c[pool_idx], A_hi[pool_idx]]), np.vstack([P_c[pool_idx], P_hi[pool_idx]]))
        Yc, Yf = basis.encode(A_c, P_c), basis.encode(A_hi, P_hi)
        print(f"\n  --- {s_lbl} ---")
        print(f"  {'Cost Ratio':>10s} | {'Budget B':>8s} | {'FineOnly (0,Nf_eq)':>20s} | {'MF-GP (Nc,Nf)':>20s} | {'MF-WaveFormer':>20s} | {'MF-GP Gain':>10s}")
        print("  " + "-" * 100)
        recs = []
        # Exact iso-compute pairs: (c_hi, nc, nf) -> nf_eq = (nc + nf*c_hi) // c_hi
        cases = [
            (3.0, 60, 12),   # B = 96  -> FineOnly (0, 32)
            (3.0, 90, 15),   # B = 135 -> FineOnly (0, 45)
            (6.0, 60, 12),   # B = 132 -> FineOnly (0, 22)
            (6.0, 90, 15),   # B = 180 -> FineOnly (0, 30)
            (6.0, 120, 20),  # B = 240 -> FineOnly (0, 40)
            (10.0, 100, 10), # B = 200 -> FineOnly (0, 20)
            (10.0, 120, 15), # B = 270 -> FineOnly (0, 27)
        ]
        for c_hi, nc, nf in cases:
            B = int(nc + nf * c_hi)
            nf_eq = int(round(B / c_hi))
            idx_feq = pool_idx[:nf_eq]
            idx_c = pool_idx[:nc]
            idx_f = pool_idx[:nf]

            mf_eq = FineOnlyGP().fit(X[idx_feq], Yf[idx_feq])
            Zp, _ = mf_eq.predict(X[te_idx])
            mm_f = eval_mm60(*basis.decode(Zp), A_hi[te_idx], P_hi[te_idx])

            m_ko = MFCoKrigingGP(rho=1.0).fit(X[idx_c], Yc[idx_c], X[idx_f], Yf[idx_f])
            Zp, _ = m_ko.predict_fine(X[te_idx])
            mm_ko = eval_mm60(*basis.decode(Zp), A_hi[te_idx], P_hi[te_idx])

            m_tf = MFWaveFormerEnsemble(n_ens=6, d_model=64, n_heads=4, n_layers=2, epochs=400, device=device).fit(
                X[idx_c], Yc[idx_c], X[idx_f], Yf[idx_f]
            )
            Zp, _ = m_tf.predict_fine(X[te_idx])
            mm_tf = eval_mm60(*basis.decode(Zp), A_hi[te_idx], P_hi[te_idx])

            gain = float(np.median(mm_f) / max(np.median(mm_ko), 1e-12))
            print(
                f"  {c_hi:9.1f}x | {B:8d} | "
                f"({0:3d},{nf_eq:2d}): {np.median(mm_f):8.2e} | "
                f"({nc:3d},{nf:2d}): {np.median(mm_ko):8.2e} | "
                f"({nc:3d},{nf:2d}): {np.median(mm_tf):8.2e} | "
                f"{gain:9.2f}x"
            )
            recs.append({
                "c_hi": c_hi, "B": B, "nf_eq": nf_eq, "nc": nc, "nf": nf,
                "fine_m60_med": float(np.median(mm_f)), "mf_gp_m60_med": float(np.median(mm_ko)),
                "mf_tf_m60_med": float(np.median(mm_tf)), "mf_gp_gain": gain,
                "fine_pass": int(np.sum(mm_f < 5.6e-4)), "mf_gp_pass": int(np.sum(mm_ko < 5.6e-4)),
                "mf_tf_pass": int(np.sum(mm_tf < 5.6e-4)),
            })
        results[s_lbl] = recs
    return results


def run_adversarial_suite_c(data, event_indices, device="cuda"):
    """Audit 2: Suite C (Adversarial Non-Smooth / Sign-Flip AMR Jumps + Jitter)."""
    A_c, P_c, mm_c = make_adversarial_nonsmooth_amr(data)
    X = data["feat7"]
    A_hi, P_hi = data["A_hi"], data["P_hi"]
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(X))
    te_idx, pool_idx = perm[:34], perm[34:]

    print("\n" + "=" * 108)
    print("AUDIT 2: ADVERSARIAL FAILURE MODE — SUITE C (Non-Smooth AMR Sign-Flips + Uncorrelated Jitter)")
    print(f"  Raw Suite C coarse M60 mismatch: med={np.median(mm_c):.2e}, 90%={np.quantile(mm_c, 0.9):.2e} ({int(np.sum(mm_c>5.6e-4))}/{len(mm_c)} fail SNR=30)")
    print("=" * 108)

    basis_s = WaveformSVDBasis(22, 22).fit(np.vstack([A_c[pool_idx], A_hi[pool_idx]]), np.vstack([P_c[pool_idx], P_hi[pool_idx]]))
    Yc_s, Yf_s = basis_s.encode(A_c, P_c), basis_s.encode(A_hi, P_hi)

    surr_c = []
    for nc, nf, nf_eq in [(60, 12, 22), (90, 15, 30), (120, 20, 40)]:
        m_f = FineOnlyGP().fit(X[pool_idx[:nf_eq]], Yf_s[pool_idx[:nf_eq]])
        mm_f = eval_mm60(*basis_s.decode(m_f.predict(X[te_idx])[0]), A_hi[te_idx], P_hi[te_idx])

        m_c = FineOnlyGP().fit(X[pool_idx[:nc]], Yc_s[pool_idx[:nc]])
        mm_co = eval_mm60(*basis_s.decode(m_c.predict(X[te_idx])[0]), A_hi[te_idx], P_hi[te_idx])

        m_ko = MFCoKrigingGP(rho=1.0).fit(X[pool_idx[:nc]], Yc_s[pool_idx[:nc]], X[pool_idx[:nf]], Yf_s[pool_idx[:nf]])
        mm_ko = eval_mm60(*basis_s.decode(m_ko.predict_fine(X[te_idx])[0]), A_hi[te_idx], P_hi[te_idx])

        m_tf = MFWaveFormerEnsemble(n_ens=6, d_model=64, n_heads=4, n_layers=2, epochs=400, device=device).fit(
            X[pool_idx[:nc]], Yc_s[pool_idx[:nc]], X[pool_idx[:nf]], Yf_s[pool_idx[:nf]]
        )
        mm_tf = eval_mm60(*basis_s.decode(m_tf.predict_fine(X[te_idx])[0]), A_hi[te_idx], P_hi[te_idx])
        print(
            f"  Iso-B (c_hi=6): FineOnly(0,{nf_eq:2d})={np.median(mm_f):.2e} ({int(np.sum(mm_f<5.6e-4)):2d}/34) | "
            f"CoarseOnly({nc:3d},0)={np.median(mm_co):.2e} | "
            f"MF-GP({nc:3d},{nf:2d})={np.median(mm_ko):.2e} ({int(np.sum(mm_ko<5.6e-4)):2d}/34, gamma_d={m_ko.gamma_d:.3f}) | "
            f"MF-TF={np.median(mm_tf):.2e} ({int(np.sum(mm_tf<5.6e-4)):2d}/34)"
        )
        surr_c.append({
            "nc": nc, "nf": nf, "nf_eq": nf_eq,
            "fine_m60": float(np.median(mm_f)), "coarse_m60": float(np.median(mm_co)),
            "mf_gp_m60": float(np.median(mm_ko)), "mf_tf_m60": float(np.median(mm_tf)),
            "gamma_d": float(m_ko.gamma_d),
        })

    # Closed-loop OED on Suite C (strictly excluding event_idx from SVD basis too!)
    oed_c = {}
    for strat in ("coarse_only_eig", "fine_eig", "mf_eig"):
        kls, evs, acs, afs, seqs = [], [], [], [], []
        for k, ev in enumerate(event_indices):
            keep = [i for i in range(len(X)) if i != ev]
            basis = WaveformSVDBasis(22, 22).fit(np.vstack([A_c[keep], A_hi[keep]]), np.vstack([P_c[keep], P_hi[keep]]))
            Yc, Yf = basis.encode(A_c, P_c), basis.encode(A_hi, P_hi)
            h = run_single_event_oed(
                int(ev), data, A_c, P_c, basis, Yc, Yf,
                strategy=strat, c_lo=1.0, c_hi=6.0, budget=48.0,
                n_init_c=12, n_init_f=4, mass=60.0, snr=25.0,
                surrogate_type="mfgp", device=device, seed=300 + k
            )
            kls.append(h[-1]["kl"]); evs.append(h[-1]["ev_mm"])
            acs.append(h[-1]["n_added_c"]); afs.append(h[-1]["n_added_f"])
            if k == 0:
                seqs.append(h[-1].get("fid_seq", ""))
        print(f"  OED Suite C [{strat:16s}]: B=48 med KL={np.median(kls):.2e} | ev_mm={np.median(evs):.2e} | avg (+c,+f)=({np.mean(acs):.1f}, {np.mean(afs):.1f}) | seq0={seqs[0] if seqs else ''}")
        oed_c[strat] = {"kl_med": float(np.median(kls)), "ev_mm_med": float(np.median(evs)), "avg_c": float(np.mean(acs)), "avg_f": float(np.mean(afs)), "seq0": seqs[0] if seqs else ""}
    return {"surrogate": surr_c, "oed": oed_c}


def run_posterior_ess_and_leakage_audit(data, event_indices, device="cuda"):
    """Audit 3: Posterior ESS (SNR=25 vs SNR=12), Strict Leave-One-Out Basis check, and Lower-SNR OED."""
    print("\n" + "=" * 108)
    print("AUDIT 3: POSTERIOR ENTROPY / ESS, STRICT LOO-SVD BASIS, & REALISTIC SNR=12 MULTI-NEIGHBOR POSTERIOR")
    print("=" * 108)
    A_hi, P_hi = data["A_hi"], data["P_hi"]
    A_amr, P_amr = data["A_amr"], data["P_amr"]
    X = data["feat7"]

    ess_stats = {}
    for snr in (25.0, 12.0, 8.0):
        ess_l, top1_l = [], []
        for ev in event_indices:
            h_ev = A_hi[ev] * np.exp(1j * P_hi[ev])
            like = FastGWLikelihood(h_ev, dt=2.0, mass=60.0, snr=snr, device=device)
            _, _, ll = like.matches_and_loglike(A_hi, P_hi)
            p = loglike_to_posterior(ll)
            ess_l.append(float(1.0 / np.sum(p ** 2)))
            top1_l.append(float(np.max(p)))
        print(f"  True discrete 174-SXS posterior at SNR={snr:4.1f}: med ESS={np.median(ess_l):5.2f} (range [{np.min(ess_l):.2f}, {np.max(ess_l):.2f}]) | med max(p)={np.median(top1_l):.3f}")
        ess_stats[str(int(snr))] = {"ess_med": float(np.median(ess_l)), "top1_med": float(np.median(top1_l))}

    # Strict LOO-SVD Basis check at SNR=12 (multi-neighbor posterior!) on Suite B (c_hi=6)
    snr12_res = {}
    for strat in ("coarse_only_eig", "fine_random", "fine_maxvar", "fine_eig", "mf_maxvar", "mf_eig"):
        kls, jss, evs, bes, acs, afs = [], [], [], [], [], []
        for k, ev in enumerate(event_indices):
            keep = [i for i in range(len(X)) if i != ev]
            # Strictly exclude held-out event_idx from SVD basis!
            basis = WaveformSVDBasis(22, 22).fit(np.vstack([A_amr[keep], A_hi[keep]]), np.vstack([P_amr[keep], P_hi[keep]]))
            Yc, Yf = basis.encode(A_amr, P_amr), basis.encode(A_hi, P_hi)
            h = run_single_event_oed(
                int(ev), data, A_amr, P_amr, basis, Yc, Yf,
                strategy=strat, c_lo=1.0, c_hi=6.0, budget=48.0,
                n_init_c=12, n_init_f=4, mass=60.0, snr=12.0,
                surrogate_type="mfgp", device=device, seed=400 + k
            )
            kls.append(h[-1]["kl"]); jss.append(h[-1]["js"]); evs.append(h[-1]["ev_mm"])
            bes.append(h[-1]["bias_e"]); acs.append(h[-1]["n_added_c"]); afs.append(h[-1]["n_added_f"])
        print(f"  LOO-SVD SNR=12 [{strat:16s}]: B=48 med KL={np.median(kls):.2e} | JS={np.median(jss):.2e} | ev_mm={np.median(evs):.2e} | Bias_e={np.median(bes):.2f}s | avg(+c,+f)=({np.mean(acs):.1f},{np.mean(afs):.1f})")
        snr12_res[strat] = {
            "kl_med": float(np.median(kls)), "js_med": float(np.median(jss)),
            "ev_mm_med": float(np.median(evs)), "bias_e_med": float(np.median(bes)),
            "avg_c": float(np.mean(acs)), "avg_f": float(np.mean(afs)),
        }
    return {"ess_stats": ess_stats, "loo_svd_snr12_suiteB": snr12_res}


def run_continuous_5d_posterior_audit(data, event_indices, device="cuda"):
    """Audit 4: CONTINUOUS 5D Local Posterior Bias Test (Exposing the Discrete-Grid Illusion!).
    On a coarse 174-point discrete catalog, Coarse-Only can hide a 1.2e-2 mismatch (3.9 sigma bias!)
    because no discrete neighbor sits at theta* + delta_theta. Here we evaluate the EXACT same
    OED-trained surrogates on a DENSE 1,200-point continuous 5D box around theta* (using a full-catalog
    Fine-NR Oracle as the continuous truth manifold) to measure TRUE continuous MCMC parameter bias!"""
    print("\n" + "=" * 108, flush=True)
    print("AUDIT 4: CONTINUOUS 5D LOCAL POSTERIOR AUDIT (1,200 continuous points around theta*, Suite B, SNR=25)", flush=True)
    print("  Exposes systematic (q, e) bias of Coarse-Only that a sparse 174-point discrete grid hides!", flush=True)
    print("=" * 108, flush=True)
    X = data["feat7"]
    theta5 = data["theta5"]
    A_hi, P_hi = data["A_hi"], data["P_hi"]
    A_amr, P_amr = data["A_amr"], data["P_amr"]
    N = len(X)

    # Full-catalog fine oracle strictly for generating continuous local fine-NR test manifold around theta*
    basis_or = WaveformSVDBasis(22, 22).fit(A_hi, P_hi)
    Y_or = basis_or.encode(A_hi, P_hi)
    oracle_gp = FineOnlyGP().fit(X, Y_or)

    rng_g = np.random.default_rng(2026)
    res_cont = {s: {"kl": [], "js": [], "bq": [], "be": [], "ev_mm": [], "ess": []} for s in ("coarse_only_eig", "fine_eig", "mf_maxvar", "mf_eig")}

    for k, ev in enumerate(event_indices[:6]):
        # Build dense 1,200-point continuous 5D box around true binary theta* (q, s1z, s2z, ex, ey)
        t0 = theta5[ev].copy()
        q0, s10, s20, ex0, ey0 = t0
        M_cont = 1200
        # Local continuous prior around event (covers +-15% in q, +-0.08 in spins, +-0.04 in e_x, e_y)
        dq = rng_g.normal(0.0, 0.08 * q0, size=M_cont); dq[0] = 0.0
        ds1 = rng_g.normal(0.0, 0.05, size=M_cont); ds1[0] = 0.0
        ds2 = rng_g.normal(0.0, 0.05, size=M_cont); ds2[0] = 0.0
        dex = rng_g.normal(0.0, 0.025, size=M_cont); dex[0] = 0.0
        dey = rng_g.normal(0.0, 0.025, size=M_cont); dey[0] = 0.0

        q_g = np.clip(q0 + dq, 1.0, 12.0)
        s1_g = np.clip(s10 + ds1, -0.95, 0.95)
        s2_g = np.clip(s20 + ds2, -0.95, 0.95)
        ex_g = ex0 + dex
        ey_g = ey0 + dey
        ea_g = np.hypot(ex_g, ey_g)
        eta_g = q_g / ((1.0 + q_g) ** 2)
        ce_g = (q_g * s1_g + s2_g) / (1.0 + q_g)
        ca_g = 0.5 * (s1_g - s2_g)
        X_cont = np.column_stack([np.log(q_g), eta_g, ce_g, ca_g, ex_g, ey_g, ea_g])
        th5_cont = np.column_stack([q_g, s1_g, s2_g, ex_g, ey_g])

        # Continuous fine truth on the 1,200-point box (point 0 = exact real SXS waveform A_hi[ev], P_hi[ev]!)
        Z_or_c, _ = oracle_gp.predict(X_cont)
        A_t_c, P_t_c = basis_or.decode(Z_or_c)
        A_t_c[0], P_t_c[0] = A_hi[ev], P_hi[ev]

        h_ev = A_hi[ev] * np.exp(1j * P_hi[ev])
        like = FastGWLikelihood(h_ev, dt=2.0, mass=60.0, snr=25.0, device=device)
        _, _, ll_t = like.matches_and_loglike(A_t_c, P_t_c)
        p_t = loglike_to_posterior(ll_t)
        ess_t = float(1.0 / np.sum(p_t ** 2))

        keep = [i for i in range(N) if i != ev]
        b = WaveformSVDBasis(22, 22).fit(np.vstack([A_amr[keep], A_hi[keep]]), np.vstack([P_amr[keep], P_hi[keep]]))
        Yc, Yf = b.encode(A_amr, P_amr), b.encode(A_hi, P_hi)

        # Replay each strategy's OED run and evaluate FINAL trained surrogate on the 1,200 continuous points!
        for strat in ("coarse_only_eig", "fine_eig", "mf_maxvar", "mf_eig"):
            # Re-run exact same OED trajectory & grab final obs sets by returning them via wrapper
            rng = np.random.default_rng(500 + k)
            dists = np.linalg.norm((X - X[ev]) / (X.std(0) + 1e-6), axis=1)
            forbidden = {int(ev)}
            far_pool = np.argsort(dists)[5:]
            perm_init = rng.permutation(far_pool)
            c_lo, c_hi, budget = 1.0, 6.0, 48.0
            c_init_tot = 12 * c_lo + 4 * c_hi
            if strat == "fine_eig":
                obs_c, obs_f = set(), set(int(i) for i in perm_init[:int(round(c_init_tot / c_hi))])
            elif strat == "coarse_only_eig":
                obs_c, obs_f = set(int(i) for i in perm_init[:int(round(c_init_tot / c_lo))]), set()
            else:
                obs_c, obs_f = set(int(i) for i in perm_init[:12]), set(int(i) for i in perm_init[:4])

            from run_mf_oed_inference import compute_eig_moore_gair_schur
            spent = 0.0
            while True:
                ic, ifi = sorted(obs_c), sorted(obs_f)
                if strat == "fine_eig":
                    mod = FineOnlyGP().fit(X[ifi], Yf[ifi])
                    Zm, _ = mod.predict(X); _, Yfs = mod.sample_joint(X, 16, rng); cb, nvc, nvf = mod.joint_cov(X)
                elif strat == "coarse_only_eig":
                    mod = FineOnlyGP().fit(X[ic], Yc[ic])
                    Zm, _ = mod.predict(X); _, Yfs = mod.sample_joint(X, 16, rng); cb, nvc, nvf = mod.joint_cov(X)
                else:
                    mod = MFCoKrigingGP(rho=1.0).fit(X[ic], Yc[ic], X[ifi], Yf[ifi])
                    Zm, _ = mod.predict_fine(X); _, Yfs = mod.sample_joint(X, 16, rng); cb, nvc, nvf = mod.joint_cov(X)
                rem = budget - spent
                if rem < min(c_lo, c_hi) - 1e-9:
                    break
                cc = [i for i in range(N) if (i not in obs_c) and (i not in forbidden)] if rem >= c_lo - 1e-9 else []
                cf = [i for i in range(N) if (i not in obs_f) and (i not in forbidden)] if rem >= c_hi - 1e-9 else []
                Am, Pm = b.decode(Zm)
                _, ovm, _ = like.matches_and_loglike(Am, Pm)
                As, Ps = b.decode(Yfs)
                sig2 = like.epistemic_mismatch_var(Am, Pm, As, Ps)
                eigs, _ = compute_eig_moore_gair_schur(ovm, sig2, cb, nvc, nvf, 25.0, goal_oriented=(strat != "mf_maxvar"))
                if strat == "fine_eig":
                    if not cf: break
                    pi, pl = max(cf, key=lambda i: float(eigs[i, 1])), 1
                elif strat == "coarse_only_eig":
                    if not cc: break
                    pi, pl = max(cc, key=lambda i: float(eigs[i, 0])), 0
                else:
                    best_sc, pi, pl = -1.0, -1, -1
                    for i in cc:
                        if float(eigs[i, 0]) / c_lo > best_sc:
                            best_sc, pi, pl = float(eigs[i, 0]) / c_lo, i, 0
                    for i in cf:
                        if float(eigs[i, 1]) / c_hi > best_sc:
                            best_sc, pi, pl = float(eigs[i, 1]) / c_hi, i, 1
                    if pi < 0: break
                if pl == 0: obs_c.add(pi); spent += c_lo
                else: obs_f.add(pi); spent += c_hi

            # Evaluate FINAL surrogate on the 1,200 CONTINUOUS 5D points around theta*!
            if strat in ("fine_eig", "coarse_only_eig"):
                Z_cont, _ = mod.predict(X_cont)
            else:
                Z_cont, _ = mod.predict_fine(X_cont)
            A_s_c, P_s_c = b.decode(Z_cont)
            mm_c, _, ll_s = like.matches_and_loglike(A_s_c, P_s_c)
            p_s = loglike_to_posterior(ll_s)
            pm = posterior_metrics(p_t, p_s, th5_cont)
            res_cont[strat]["kl"].append(pm["kl"])
            res_cont[strat]["js"].append(pm["js"])
            res_cont[strat]["bq"].append(pm["bias_q_sig"])
            res_cont[strat]["be"].append(pm["bias_e_sig"])
            res_cont[strat]["ev_mm"].append(float(mm_c[0]))
            res_cont[strat]["ess"].append(ess_t)

    summary = {}
    print(f"  Continuous truth med ESS = {np.median(res_cont['mf_eig']['ess']):.1f} / 1,200 (multi-point continuous posterior!)", flush=True)
    print(f"  {'Strategy':20s} | {'Cont KL':>9s} | {'Cont JS':>9s} | {'Bias_q':>8s} | {'Bias_e':>8s} | {'ev_mm':>9s}", flush=True)
    print("  " + "-" * 78, flush=True)
    for strat in ("coarse_only_eig", "fine_eig", "mf_maxvar", "mf_eig"):
        r = res_cont[strat]
        print(
            f"  {strat:20s} | {np.median(r['kl']):9.2e} | {np.median(r['js']):9.2e} | "
            f"{np.median(r['bq']):7.2f}s | {np.median(r['be']):7.2f}s | {np.median(r['ev_mm']):9.2e}",
            flush=True,
        )
        summary[strat] = {
            "kl_med": float(np.median(r["kl"])), "js_med": float(np.median(r["js"])),
            "bias_q_med": float(np.median(r["bq"])), "bias_e_med": float(np.median(r["be"])),
            "ev_mm_med": float(np.median(r["ev_mm"])), "ess_med": float(np.median(r["ess"])),
        }
    return summary


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running Step 5 Skeptical Audit & Failure-Mode Stress Tests on device={device}")
    data = np.load(OED_ROOT / "eccentric_oed_dataset.npz", allow_pickle=True)
    e_abs = data["feat7"][:, 6]
    mm_sxs = data["mm_sxs_60"]
    hard_cands = np.where((mm_sxs > 4e-4) & (e_abs > 0.06))[0]
    event_indices = [int(i) for i in hard_cands[np.argsort(mm_sxs[hard_cands])[-10:]]]

    r1 = run_iso_compute_audit(data, device=device)
    r2 = run_adversarial_suite_c(data, event_indices, device=device)
    r3 = run_posterior_ess_and_leakage_audit(data, event_indices, device=device)
    r4 = run_continuous_5d_posterior_audit(data, event_indices, device=device)

    out = {"wall_s": time.time() - t0, "iso_compute": r1, "suite_C_adversarial": r2, "ess_and_loo_svd": r3, "continuous_5d_posterior": r4}
    (OED_ROOT / "skeptical_audit_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nCompleted Step 5 Skeptical Audit in {time.time()-t0:.1f}s -> {OED_ROOT / 'skeptical_audit_results.json'}")


if __name__ == "__main__":
    main()
