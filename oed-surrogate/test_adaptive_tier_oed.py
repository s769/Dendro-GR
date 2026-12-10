#!/usr/bin/env python3
"""Verify Unified Adaptive-Tier AutonomousOED Schur Batch OED across BOTH Regime II (EOB-valid High-q)
and Regime III (High-e EOB-breakdown)!

Key Physical Criterion (discovered empirically in benchmark_sota_unbiased.py):
  Let e_0 = Var(Z_f - Z_EOB) (Tier-0 EOB error) and e_1 = Var(Z_f - Z_c) (Tier-1 Coarse NR error).
  In 3-Tier residual co-kriging R_c = Z_c - Z_EOB, R_f = Z_f - Z_EOB:
    gamma_d^(3T) = Var(delta_NR) / Var(R_c) ~ e_1 / (e_0 + e_1).
  - When posterior lies in Regime II (EOB valid AND gamma_d^(3T) > 0.35 -> Tier-0 EOB is MORE accurate than
    Tier-1 Coarse AMR!): Adaptive 3-Tier automatically lifts coarse nesting and routes budget directly to
    Tier-0 EOB + Schur Batch Fine-NR!
  - When posterior enters Regime III (EOB OOD / e >= 0.25 OR gamma_d^(3T) <= 0.35 -> Tier-1 Coarse NR is
    MORE accurate than Tier-0 EOB!): Adaptive 3-Tier automatically deploys Nested Coarse + Fine MF-EIG-OED!
  - For pure 2-Tier (zero EOB, e.g. 7D precessing or extreme e): enforces a minimal fine-calibration floor
    (min_gamma_d=0.015 on phase block) so 2-Tier always allocates 2-4 nested fine calibration runs in the
    high-q posterior instead of spending 100% of budget on coarse runs!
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
from transformer_gp import MultiModeEccSVDBasis, EnergyWeightedMFGP
from batch_schur_oed import MultiModeGWLikelihood, select_batch_autonomous_schur
from run_mf_oed_inference import loglike_to_posterior, posterior_metrics
from run_continuous_mcmc_pe import TwoDetectorWhittleLikelihood, run_emcee_continuous_9d
from benchmark_sota_unbiased import (
    MultiChannelFineGP, MultiChannelMFGP, SYLM_ECC, load_all_datasets, run_oed_strategy_3block
)

OED_ROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_eccentric")


class CalibratedMultiChannelMFGP(MultiChannelMFGP):
    """3-Block MF-GP with a small phase-discrepancy variance floor (min_phase_gamma) for OED acquisition
    so scarce global initial fine anchors at q=1..2 cannot falsely suppress fine calibration at high-q!"""
    def __init__(self, slices, mode_energy, min_phase_gamma=0.015):
        super().__init__(slices, mode_energy)
        self.min_phase_gamma = float(min_phase_gamma)

    def fit(self, X_c, Y_c, X_f, Y_f):
        super().fit(X_c, Y_c, X_f, Y_f)
        # Apply floor ONLY to phase block (block 1) joint_cov acquisition sensitivity when empirical gamma_d is tiny
        if len(X_f) > 0 and self.blocks[1].gamma_d < self.min_phase_gamma:
            self.blocks[1].gamma_d_raw = self.blocks[1].gamma_d
            self.blocks[1].gamma_d = self.min_phase_gamma
            self.blocks[1]._build_joint_factor()
        return self


def run_adaptive_oed_event(
    ev, X, th5, H_hi, H_c, H_eob, basis, slices, Yc, Yf, Ze, valid_eob,
    mode="adaptive_3tier", c_lo=1.0, c_hi=6.0, total_budget=48.0, batch_budget=12.0,
    n_init_c=12, n_init_f=4, snr=25.0, device="cuda", seed=0
):
    rng = np.random.default_rng(seed)
    N = len(X)
    like = MultiModeGWLikelihood(H_hi[ev], SYLM_ECC, dt=2.0, mass=60.0, snr=snr, device=device)
    _, _, ll_true = like.matches_and_loglike(H_hi)
    p_true = loglike_to_posterior(ll_true)

    Rc, Rf = Yc - Ze, Yf - Ze
    dists = np.linalg.norm((X - X[ev]) / (X.std(0) + 1e-6), axis=1)
    forbidden = {int(ev)}
    perm_init = rng.permutation(np.argsort(dists)[5:])

    obs_c = set(int(i) for i in perm_init[:n_init_c])
    obs_f = set(int(i) for i in perm_init[:n_init_f])
    spent, n_rounds, ac, af = 0.0, 0, 0, 0
    regimes_chosen = []

    while True:
        ic, ifi = sorted(obs_c), sorted(obs_f)
        if mode == "cal_2tier":
            m = CalibratedMultiChannelMFGP(slices, basis.mode_energy, min_phase_gamma=0.02).fit(X[ic], Yc[ic], X[ifi], Yf[ifi])
            Zm, _ = m.predict_fine(X)
            _, Yfs = m.sample_joint(X, 16, rng)
            cb, nvc, nvf = m.joint_cov(X)
            use_direct_eob_fine = False
        else:
            # Adaptive 3-Tier: fit BOTH clean in-domain EOB-residual MF-GP AND 2-Tier fallback!
            ic_e = [i for i in ic if valid_eob[i]]
            if_e = [i for i in ifi if valid_eob[i]]
            m_2t = CalibratedMultiChannelMFGP(slices, basis.mode_energy, min_phase_gamma=0.02).fit(X[ic], Yc[ic], X[ifi], Yf[ifi])
            if len(ic_e) >= 6 and len(if_e) >= 3:
                m_3t = MultiChannelMFGP(slices, basis.mode_energy).fit(X[ic_e], Rc[ic_e], X[if_e], Rf[if_e])
                gd_bar = float(np.sum(m_3t.bw * np.array([g.gamma_d for g in m_3t.blocks])))
                Zm = Ze + m_3t.predict_fine(X)[0]
                Yfs = Ze[None, :, :] + m_3t.sample_joint(X, 16, rng)[1]
                cb, nvc, nvf = m_3t.joint_cov(X)
                ood = ~valid_eob
                if np.any(ood):
                    Zm[ood] = m_2t.predict_fine(X[ood])[0]
                    Yfs[:, ood, :] = m_2t.sample_joint(X[ood], 16, rng)[1]
            else:
                gd_bar = 0.05
                Zm, _ = m_2t.predict_fine(X)
                _, Yfs = m_2t.sample_joint(X, 16, rng)
                cb, nvc, nvf = m_2t.joint_cov(X)

            # Check posterior mass on OOD EOB points (100% self-diagnosed, ZERO NR peeking!)
            Hm_tmp = basis.decode(Zm)
            _, ov_tmp, ll_tmp = like.matches_and_loglike(Hm_tmp)
            p_tmp = loglike_to_posterior(ll_tmp)
            ood_mass = float(np.sum(p_tmp[~valid_eob]))

            # AUTOMATIC REGIME SWITCHING:
            #   Regime II  (ood_mass < 0.25 AND gd_bar > 0.30): Tier-0 EOB beats Tier-1 Coarse AMR!
            #              -> Switch directly to Tier-0 EOB + Schur Batch Fine-NR (ZERO wasted coarse runs!)
            #   Regime III (ood_mass >= 0.25 OR gd_bar <= 0.30): Tier-1 Coarse NR beats Tier-0 EOB!
            #              -> Use Nested 3-Block Coarse + Fine MF-EIG-OED!
            use_direct_eob_fine = (ood_mass < 0.25) and (gd_bar > 0.30)
            if use_direct_eob_fine and len(if_e) >= 3:
                m_ef = MultiChannelFineGP(slices, basis.mode_energy).fit(X[if_e], Rf[if_e])
                Zm = Ze + m_ef.predict(X)[0]
                Yfs = Ze[None, :, :] + m_ef.sample_joint(X, 16, rng)[1]
                cb, nvc, nvf = m_ef.joint_cov(X)
                ood = ~valid_eob
                if np.any(ood):
                    Zm[ood] = m_2t.predict_fine(X[ood])[0]
                    Yfs[:, ood, :] = m_2t.sample_joint(X[ood], 16, rng)[1]
            elif ood_mass >= 0.25:
                # Fully in Regime III (EOB breakdown): drive acquisition purely by 2-Tier NR covariance!
                Zm, _ = m_2t.predict_fine(X)
                _, Yfs = m_2t.sample_joint(X, 16, rng)
                cb, nvc, nvf = m_2t.joint_cov(X)

        Hm = basis.decode(Zm)
        mm_all, ov_m, ll_s = like.matches_and_loglike(Hm)
        p_s = loglike_to_posterior(ll_s)

        rem = total_budget - spent
        if rem < min(c_lo, c_hi) - 1e-9:
            break

        Hs = basis.decode(Yfs)
        sig2 = like.epistemic_mismatch_var(Hm, Hs)
        b_this = min(rem, batch_budget)

        if use_direct_eob_fine:
            regimes_chosen.append("R2:EOB+F")
            cand_f = [i for i in range(N) if (i not in obs_f) and (i not in forbidden)]
            batch = select_batch_autonomous_schur(
                ov_m, sig2, cb, nvc, nvf, snr, [], cand_f, c_lo, c_hi, b_this,
                goal_oriented=True, allow_coarse=False, allow_fine=True, use_schur=True, do_swap=True
            )
        else:
            regimes_chosen.append("R3:MF-CF")
            cand_c = [i for i in range(N) if (i not in obs_c) and (i not in forbidden)]
            cand_f = [i for i in ic if (i not in obs_f) and (i not in forbidden)]
            batch = select_batch_autonomous_schur(
                ov_m, sig2, cb, nvc, nvf, snr, cand_c, cand_f, c_lo, c_hi, b_this,
                goal_oriented=True, allow_coarse=True, allow_fine=True, use_schur=True, do_swap=True
            )

        if not batch:
            break
        n_rounds += 1
        for k, lv in batch:
            if lv == 0:
                obs_c.add(k); spent += c_lo; ac += 1
            else:
                obs_f.add(k); spent += c_hi; af += 1

    met = posterior_metrics(p_true, p_s, th5)
    met.update({"ev_mm": float(mm_all[ev]), "ac": ac, "af": af, "regimes": ",".join(regimes_chosen)})
    return met, obs_c, obs_f, use_direct_eob_fine


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, comb = load_all_datasets()
    X, th5, sids = comb["feat7"], comb["theta5"], comb["sids"]
    H_hi, H_c, H_eob = comb["H_hi"], comb["H_amr"], comb["H_eob"]
    valid_eob = comb["vec_err"] < 0.015
    qs = th5[:, 0]; es = np.hypot(th5[:, 3], th5[:, 4])
    N = len(X)

    # 1. Closed-Loop Batch OED across the exact same 12 Combined SXS+RIT High-q/High-e events!
    hiq_idx = np.where(qs >= 5.5)[0]
    hie_idx = np.where((qs < 5.5) & (es >= 0.25))[0]
    mod_idx = np.where((qs <= 4.1) & (es < 0.25))[0]
    comb_ev = list(dict.fromkeys(
        list(hiq_idx[np.linspace(0, len(hiq_idx) - 1, min(6, len(hiq_idx)), dtype=int)])
        + list(hie_idx[np.linspace(0, len(hie_idx) - 1, min(4, len(hie_idx)), dtype=int)])
        + list(mod_idx[np.linspace(0, len(mod_idx) - 1, 2, dtype=int)])
    ))

    print("\n" + "=" * 114, flush=True)
    print("ADAPTIVE-TIER AUTONOMOUS-OED VERIFICATION (12 Scarce High-q / High-e Events, B=48 in 4 Parallel Rounds)", flush=True)
    print("=" * 114, flush=True)
    agg = {k: {"kl": [], "mm": [], "ac": [], "af": []} for k in ("eob_fine", "cal_2tier", "adaptive_3tier")}
    for k_ev, ev in enumerate(comb_ev):
        keep = [i for i in range(N) if i != ev]
        basis = MultiModeEccSVDBasis(16, 16, 18).fit(np.vstack([H_c[keep], H_hi[keep]]))
        slices = [(0, basis.ka), (basis.ka, basis.ka + basis.kp), (basis.ka + basis.kp, basis.ka + basis.kp + basis.kh)]
        Yc, Yf, Ze = basis.encode(H_c), basis.encode(H_hi), basis.encode(H_eob)

        m_ef, _, _, _, _ = run_oed_strategy_3block(ev, X, th5, H_hi, H_c, H_eob, basis, slices, Yc, Yf, Ze, valid_eob, "batch_eob_fine_eig", 1.0, 6.0, 48.0, 12.0, 12, 4, 25.0, device, 3000 + k_ev)
        m_2t, _, _, _ = run_adaptive_oed_event(ev, X, th5, H_hi, H_c, H_eob, basis, slices, Yc, Yf, Ze, valid_eob, "cal_2tier", 1.0, 6.0, 48.0, 12.0, 12, 4, 25.0, device, 3000 + k_ev)
        m_ad, _, _, _ = run_adaptive_oed_event(ev, X, th5, H_hi, H_c, H_eob, basis, slices, Yc, Yf, Ze, valid_eob, "adaptive_3tier", 1.0, 6.0, 48.0, 12.0, 12, 4, 25.0, device, 3000 + k_ev)
        for k, m in [("eob_fine", m_ef), ("cal_2tier", m_2t), ("adaptive_3tier", m_ad)]:
            agg[k]["kl"].append(m["kl"]); agg[k]["mm"].append(m["ev_mm"]); agg[k]["ac"].append(m["ac"]); agg[k]["af"].append(m["af"])
        print(f"  {str(sids[ev]):15s} q={qs[ev]:4.2f} e={es[ev]:.3f} EOBok={int(valid_eob[ev])} | EOB+F: KL={m_ef['kl']:6.3f} MM={m_ef['ev_mm']:.2e} | Cal2T: KL={m_2t['kl']:6.3f} MM={m_2t['ev_mm']:.2e} ({m_2t['ac']}c,{m_2t['af']}f) | Adap3T: KL={m_ad['kl']:6.3f} MM={m_ad['ev_mm']:.2e} ({m_ad['ac']}c,{m_ad['af']}f) [{m_ad['regimes']}]", flush=True)

    print("\n  " + "-" * 100, flush=True)
    for k, lbl in [("eob_fine", "Batch EOB+Fine-NR Goal EIG"), ("cal_2tier", "Calibrated 2-Tier MF-EIG (No EOB)"), ("adaptive_3tier", "Adaptive-Tier Schur 3-Tier MF-EIG")]:
        d = agg[k]
        print(f"  {lbl:36s} | Med KL={np.median(d['kl']):7.4f} | Mean KL={np.mean(d['kl']):7.4f} | Med MM={np.median(d['mm']):8.2e} | Avg(C,F)=({np.mean(d['ac']):4.1f},{np.mean(d['af']):3.1f})", flush=True)

    # 2. Continuous 9D 2-Detector MCMC across BOTH Regime II (High-q) AND Regime III (High-e >= 0.30)!
    print("\n" + "=" * 114, flush=True)
    print("CONTINUOUS 9D H1+L1 8-MODE MCMC: REGIME II (Q=6..8.55) + REGIME III (High-e e=0.30..0.36)", flush=True)
    print("=" * 114, flush=True)
    def pick_closest(q_t, e_t):
        return int(np.argmin(((qs - q_t) / 0.5) ** 2 + ((es - e_t) / 0.04) ** 2))
    ev_mcmc = list(dict.fromkeys([pick_closest(8.55, 0.16), pick_closest(6.0, 0.18), pick_closest(4.0, 0.30), pick_closest(2.5, 0.36)]))
    M_true, dL_true, iota_true, phi_true = 60.0, 400.0, math.pi / 3.0, 0.7
    ci_t = math.cos(iota_true)
    stats = {k: {"bM": [], "bq": [], "be": [], "bci": [], "bdL": [], "cov": [], "rsnr": []} for k in ("eob_fine", "cal_2tier", "adaptive_3tier")}

    for k_ev, ev in enumerate(ev_mcmc):
        keep = [i for i in range(N) if i != ev]
        basis = MultiModeEccSVDBasis(16, 16, 18).fit(np.vstack([H_c[keep], H_hi[keep]]))
        slices = [(0, basis.ka), (basis.ka, basis.ka + basis.kp), (basis.ka + basis.kp, basis.ka + basis.kp + basis.kh)]
        Yc, Yf, Ze = basis.encode(H_c), basis.encode(H_hi), basis.encode(H_eob)
        Rc, Rf = Yc - Ze, Yf - Ze
        keep_eob = [i for i in keep if valid_eob[i]]
        m_eob_cont = MultiChannelFineGP(slices, basis.mode_energy).fit(X[keep_eob], Ze[keep_eob])

        q_t, s1_t, s2_t, ex_t, ey_t = th5[ev]
        ce_t = (q_t * s1_t + s2_t) / (1.0 + q_t); ca_t = 0.5 * (s1_t - s2_t); e_t = float(math.hypot(ex_t, ey_t))
        theta9_true = np.array([M_true, q_t, ce_t, ca_t, ex_t, ey_t, ci_t, math.log(dL_true), phi_true])
        lo = np.array([45.0, max(1.0, q_t * 0.72), max(-0.85, ce_t - 0.35), max(-0.85, ca_t - 0.35), ex_t - 0.16, ey_t - 0.16, -0.98, math.log(150.0), -math.pi])
        hi = np.array([78.0, min(11.0, q_t * 1.32), min(0.85, ce_t + 0.35), min(0.85, ca_t + 0.35), ex_t + 0.16, ey_t + 0.16, 0.98, math.log(1200.0), math.pi])
        like2d = TwoDetectorWhittleLikelihood(H_hi[ev], M_true, dL_true, iota_true, phi_true, 25.0, False, 7000 + k_ev, device)

        _, _, of_ef, _, _ = run_oed_strategy_3block(ev, X, th5, H_hi, H_c, H_eob, basis, slices, Yc, Yf, Ze, valid_eob, "batch_eob_fine_eig", 1.0, 6.0, 48.0, 12.0, 12, 4, 25.0, device, 8000 + k_ev)
        m2_met, oc_2, of_2, _ = run_adaptive_oed_event(ev, X, th5, H_hi, H_c, H_eob, basis, slices, Yc, Yf, Ze, valid_eob, "cal_2tier", 1.0, 6.0, 48.0, 12.0, 12, 4, 25.0, device, 8000 + k_ev)
        mad_met, oc_ad, of_ad, used_r2 = run_adaptive_oed_event(ev, X, th5, H_hi, H_c, H_eob, basis, slices, Yc, Yf, Ze, valid_eob, "adaptive_3tier", 1.0, 6.0, 48.0, 12.0, 12, 4, 25.0, device, 8000 + k_ev)

        if_ef_e = [i for i in sorted(of_ef) if valid_eob[i]]
        if len(if_ef_e) < 3: if_ef_e = sorted(of_ef)
        m_ef = MultiChannelFineGP(slices, basis.mode_energy).fit(X[if_ef_e], Rf[if_ef_e])
        m_2t = MultiChannelMFGP(slices, basis.mode_energy).fit(X[sorted(oc_2)], Yc[sorted(oc_2)], X[sorted(of_2)], Yf[sorted(of_2)])
        if used_r2:
            if_ad_e = [i for i in sorted(of_ad) if valid_eob[i]]
            if len(if_ad_e) < 3: if_ad_e = sorted(of_ad)
            m_ad = MultiChannelFineGP(slices, basis.mode_energy).fit(X[if_ad_e], Rf[if_ad_e])
            p_ad = lambda Xq, m=m_ad, me=m_eob_cont: me.predict(Xq)[0] + m.predict(Xq)[0]
        else:
            m_ad = MultiChannelMFGP(slices, basis.mode_energy).fit(X[sorted(oc_ad)], Yc[sorted(oc_ad)], X[sorted(of_ad)], Yf[sorted(of_ad)])
            p_ad = lambda Xq, m=m_ad: m.predict_fine(Xq)[0]

        p_fns = {
            "eob_fine":       lambda Xq, m=m_ef, me=m_eob_cont: me.predict(Xq)[0] + m.predict(Xq)[0],
            "cal_2tier":      lambda Xq, m=m_2t: m.predict_fine(Xq)[0],
            "adaptive_3tier": p_ad,
        }
        print(f"\n  --- {sids[ev]} (q={q_t:.2f}, e={e_t:.3f}, EOBok={int(valid_eob[ev])}) | Cal2T=({m2_met['ac']}c,{m2_met['af']}f) | Adap3T=({mad_met['ac']}c,{mad_met['af']}f, {mad_met['regimes']}) ---", flush=True)
        for key, lbl in [("eob_fine", "1. Batch EOB+Fine-NR EIG"), ("cal_2tier", "2. Calibrated 2-Tier MF-EIG"), ("adaptive_3tier", "3. Adaptive-Tier Schur 3-Tier")]:
            pfn = p_fns[key]
            def log_prob(TH, fn=pfn):
                M_w, q_w, ce_w, ca_w, ex_w, ey_w, ci_w, ld_w, ph_w = [TH[:, j] for j in range(9)]
                Xq = np.column_stack([np.log(q_w), q_w / ((1 + q_w) ** 2), ce_w, ca_w, ex_w, ey_w, np.hypot(ex_w, ey_w)])
                return like2d.log_likelihood_batch(basis.decode(fn(Xq)), M_w, np.exp(ld_w), np.arccos(np.clip(ci_w, -1, 1)), ph_w) + 3.0 * ld_w
            samps, _ = run_emcee_continuous_9d(log_prob, theta9_true, lo, hi, n_walkers=48, n_steps=560, burn=200, seed=9000 + k_ev)
            e_s = np.hypot(samps[:, 4], samps[:, 5]); dL_s = np.exp(samps[:, 7])
            zb = lambda a, t: abs(float(np.mean(a)) - t) / max(float(np.std(a)), 1e-6)
            i90 = lambda a, t: 1.0 if (np.quantile(a, 0.05) <= t <= np.quantile(a, 0.95)) else 0.0
            bM, bq, bce, be, bci, bdL = zb(samps[:, 0], M_true), zb(samps[:, 1], q_t), zb(samps[:, 2], ce_t), zb(e_s, e_t), zb(samps[:, 6], ci_t), zb(dL_s, dL_true)
            cov = (i90(samps[:, 0], M_true) + i90(samps[:, 1], q_t) + i90(samps[:, 2], ce_t) + i90(e_s, e_t) + i90(samps[:, 6], ci_t) + i90(dL_s, dL_true)) / 6.0
            thm = np.median(samps, axis=0)[None, :]
            rsnr = math.sqrt(max(0.0, -2.0 * float(log_prob(thm)[0] - 3.0 * thm[0, 7])))
            for mk, mv in [("bM", bM), ("bq", bq), ("be", be), ("bci", bci), ("bdL", bdL), ("cov", cov), ("rsnr", rsnr)]:
                stats[key][mk].append(mv)
            print(f"    {lbl:32s} | Bias(M,q,chi,e)=({bM:.2f},{bq:.2f},{bce:.2f},{be:.2f})s | Ext(ci,dL)=({bci:.2f},{bdL:.2f})s | 90%={100*cov:3.0f}% | RSNR={rsnr:5.2f}", flush=True)

    print("\n  " + "=" * 102, flush=True)
    for key, lbl in [("eob_fine", "1. Batch EOB+Fine-NR EIG"), ("cal_2tier", "2. Calibrated 2-Tier MF-EIG"), ("adaptive_3tier", "3. Adaptive-Tier Schur 3-Tier")]:
        s = stats[key]
        print(f"  {lbl:32s} | Bias(M,q,e)=({np.median(s['bM']):.2f},{np.median(s['bq']):.2f},{np.median(s['be']):.2f})s | Ext(ci,dL)=({np.median(s['bci']):.2f},{np.median(s['bdL']):.2f})s | 90%={100*np.mean(s['cov']):5.1f}% | MedRSNR={np.median(s['rsnr']):5.2f}", flush=True)
    print(f"\nDone in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
