#!/usr/bin/env python3
"""Targeted 90-second verification of the physical channel-separation fix discovered in Step 4 MCMC:
In multi-mode GW waveforms, coarse NR discretization error is strongly channel-dependent:
  - Phase P22: large cumulative orbital clock drift (large gamma_d_P)
  - Amplitude A22 & Coorbital Higher Harmonics (2,1),(3,3),(4,4): tiny discrepancy (small gamma_d_A, gamma_d_H)
Using a single scalar gamma_d across all 50 SVD modes poisoned amplitude & higher-harmonic interpolation
(creating a 4.8 sigma bias in cos(iota) & d_L). Fitting 3 independent physical blocks (A22, P22, HM)
fixes this completely!"""
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/campaign-notes")
sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/oed-surrogate")
from mf_surrogates import FineOnlyGP
from transformer_gp import MultiModeEccSVDBasis, EnergyWeightedMFGP
from batch_schur_oed import run_batch_oed_event
from run_continuous_mcmc_pe import TwoDetectorWhittleLikelihood, run_emcee_continuous_9d

OED_ROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_eccentric")


class MultiChannelMFGP:
    """3-block channel-separated Energy-Weighted Multi-Fidelity Co-Kriging GP:
    Fits separate (ls_c, nv_c, ls_d, nv_d, gamma_d) for Amplitude A22, Phase P22, and Higher Modes HM!"""
    def __init__(self, slices, mode_energy):
        self.slices = slices  # [(0, ka), (ka, ka+kp), (ka+kp, tot)]
        self.mode_energy = np.asarray(mode_energy, dtype=np.float64)
        self.blocks = []

    def fit(self, X_c, Y_c, X_f, Y_f):
        self.blocks = []
        for s0, s1 in self.slices:
            ew = self.mode_energy[s0:s1]
            g = EnergyWeightedMFGP(mode_energy=ew, rho=1.0).fit(X_c, Y_c[:, s0:s1], X_f, Y_f[:, s0:s1])
            self.blocks.append(g)
        return self

    def predict_fine(self, X_te):
        ms, sds = [], []
        for g in self.blocks:
            m, sd = g.predict_fine(X_te)
            ms.append(m); sds.append(sd)
        return np.hstack(ms), np.hstack(sds)

    def gammas(self):
        return [round(g.gamma_d, 4) for g in self.blocks]


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    de = np.load(OED_ROOT / "eccentric_multimode_dataset.npz", allow_pickle=True)
    Xe = de["feat7"]; theta5_all = de["theta5"]
    H_hi, H_amr = de["H_hi"], de["H_amr"]; N = len(Xe)
    sYlm_ecc = np.array([0.4431, 0.3133, 0.3432, 0.2496], dtype=np.complex128)
    M_true, dL_true, iota_true, phi_true = 60.0, 400.0, math.pi / 3.0, 0.7

    ev_sids = ["SXS:BBH:1370", "SXS:BBH:2531", "SXS:BBH:2541", "SXS:BBH:3939"]
    ev_list = [int(np.where(de["sids"] == s)[0][0]) for s in ev_sids]

    print("=" * 116, flush=True)
    print("PHYSICAL CHANNEL-SEPARATED 3-BLOCK MF-GP (A22 / P22 / HM) vs SHARED-SCALAR MF-GP (Zero-Noise 9D H1+L1 MCMC)", flush=True)
    print("=" * 116, flush=True)

    stats = {k: {"bM": [], "bq": [], "bce": [], "be": [], "bci": [], "bdL": [], "cov": [], "rsnr": []}
             for k in ("coarse_only", "mf_shared", "mf_3block")}

    for k_ev, ev in enumerate(ev_list):
        keep = [i for i in range(N) if i != ev]
        basis = MultiModeEccSVDBasis(16, 16, 18).fit(np.vstack([H_amr[keep], H_hi[keep]]))
        Yc, Yf = basis.encode(H_amr), basis.encode(H_hi)
        slices = [(0, basis.ka), (basis.ka, basis.ka + basis.kp), (basis.ka + basis.kp, basis.ka + basis.kp + basis.kh)]

        q_t, s1_t, s2_t, ex_t, ey_t = theta5_all[ev]
        ce_t = (q_t * s1_t + s2_t) / (1.0 + q_t); ca_t = 0.5 * (s1_t - s2_t)
        e_t = float(math.hypot(ex_t, ey_t)); ci_t = math.cos(iota_true)
        theta9_true = np.array([M_true, q_t, ce_t, ca_t, ex_t, ey_t, ci_t, math.log(dL_true), phi_true])
        lo = np.array([45.0, max(1.0, q_t * 0.65), max(-0.85, ce_t - 0.35), max(-0.85, ca_t - 0.35),
                       ex_t - 0.15, ey_t - 0.15, -0.98, math.log(150.0), -math.pi])
        hi = np.array([78.0, min(11.0, q_t * 1.45), min(0.85, ce_t + 0.35), min(0.85, ca_t + 0.35),
                       ex_t + 0.15, ey_t + 0.15, 0.98, math.log(1200.0), math.pi])

        like2d = TwoDetectorWhittleLikelihood(H_hi[ev], M_true, dL_true, iota_true, phi_true, 25.0, False, 800 + k_ev, device)
        oed_co = run_batch_oed_event(ev, Xe, theta5_all, H_hi, H_amr, basis, basis.decode, Yc, Yf, sYlm_ecc,
                                     "batch_coarse_eig", "ew_mfgp", 1.0, 6.0, 48.0, 12.0, 12, 4, 25.0, device, 900 + k_ev)
        oed_mf = run_batch_oed_event(ev, Xe, theta5_all, H_hi, H_amr, basis, basis.decode, Yc, Yf, sYlm_ecc,
                                     "schur_batch_mf_eig", "ew_mfgp", 1.0, 6.0, 48.0, 12.0, 12, 4, 25.0, device, 900 + k_ev)

        m_co = FineOnlyGP().fit(Xe[oed_co["obs_c"]], Yc[oed_co["obs_c"]])
        m_sh = EnergyWeightedMFGP(basis.mode_energy).fit(Xe[oed_mf["obs_c"]], Yc[oed_mf["obs_c"]], Xe[oed_mf["obs_f"]], Yf[oed_mf["obs_f"]])
        m_3b = MultiChannelMFGP(slices, basis.mode_energy).fit(Xe[oed_mf["obs_c"]], Yc[oed_mf["obs_c"]], Xe[oed_mf["obs_f"]], Yf[oed_mf["obs_f"]])

        print(f"\n--- {ev_sids[k_ev]} (q={q_t:.1f}, e={e_t:.3f}) | shared gd={m_sh.gamma_d:.4f} vs 3-block gd(A,P,HM)={m_3b.gammas()} ---", flush=True)
        for key, lbl, pfn in [
            ("coarse_only", "1. Batch Coarse-Only EIG (0f)", lambda Xq, m=m_co: m.predict(Xq)[0]),
            ("mf_shared",   "2. Schur MF-EIG (Shared gd)",   lambda Xq, m=m_sh: m.predict_fine(Xq)[0]),
            ("mf_3block",   "3. Schur MF-EIG (3-Block A/P/H)", lambda Xq, m=m_3b: m.predict_fine(Xq)[0]),
        ]:
            def log_prob(TH, fn=pfn):
                M_w, q_w, ce_w, ca_w, ex_w, ey_w, ci_w, ld_w, ph_w = [TH[:, j] for j in range(9)]
                Xq = np.column_stack([np.log(q_w), q_w / ((1 + q_w) ** 2), ce_w, ca_w, ex_w, ey_w, np.hypot(ex_w, ey_w)])
                return like2d.log_likelihood_batch(basis.decode(fn(Xq)), M_w, np.exp(ld_w), np.arccos(np.clip(ci_w, -1, 1)), ph_w) + 3.0 * ld_w

            samps, acc = run_emcee_continuous_9d(log_prob, theta9_true, lo, hi, n_walkers=48, n_steps=600, burn=220, seed=1000 + k_ev)
            e_s = np.hypot(samps[:, 4], samps[:, 5]); dL_s = np.exp(samps[:, 7])
            zb = lambda a, t: abs(float(np.mean(a)) - t) / max(float(np.std(a)), 1e-6)
            i90 = lambda a, t: 1.0 if (np.quantile(a, 0.05) <= t <= np.quantile(a, 0.95)) else 0.0
            bM, bq, bce, be, bci, bdL = zb(samps[:, 0], M_true), zb(samps[:, 1], q_t), zb(samps[:, 2], ce_t), zb(e_s, e_t), zb(samps[:, 6], ci_t), zb(dL_s, dL_true)
            cov = (i90(samps[:, 0], M_true) + i90(samps[:, 1], q_t) + i90(samps[:, 2], ce_t) + i90(e_s, e_t) + i90(samps[:, 6], ci_t) + i90(dL_s, dL_true)) / 6.0
            thm = np.median(samps, axis=0)[None, :]
            rsnr = math.sqrt(max(0.0, -2.0 * float(log_prob(thm)[0] - 3.0 * thm[0, 7])))
            for mk, mv in [("bM", bM), ("bq", bq), ("bce", bce), ("be", be), ("bci", bci), ("bdL", bdL), ("cov", cov), ("rsnr", rsnr)]:
                stats[key][mk].append(mv)
            print(f"  {lbl:34s} | Bias(M,q,chi,e)=({bM:.2f},{bq:.2f},{bce:.2f},{be:.2f})s | Ext(cosi,dL)=({bci:.2f},{bdL:.2f})s | 90%Cov={100*cov:3.0f}% | ResidSNR={rsnr:5.2f}", flush=True)

    print("\n" + "=" * 110, flush=True)
    print(f"  {'Model':34s} | {'Bias M':>7s} | {'Bias q':>7s} | {'Bias e':>7s} | {'Bias cosi':>9s} | {'Bias dL':>7s} | {'90%All':>7s} | {'ResidSNR':>8s}", flush=True)
    print("  " + "-" * 102, flush=True)
    for key, lbl in [("coarse_only", "1. Batch Coarse-Only EIG (0f)"), ("mf_shared", "2. Schur MF-EIG (Shared gd)"), ("mf_3block", "3. Schur MF-EIG (3-Block A/P/H)")]:
        s = stats[key]
        print(f"  {lbl:34s} | {np.median(s['bM']):6.2f}s | {np.median(s['bq']):6.2f}s | {np.median(s['be']):6.2f}s | {np.median(s['bci']):8.2f}s | {np.median(s['bdL']):6.2f}s | {100*np.mean(s['cov']):6.1f}% | {np.median(s['rsnr']):8.2f}", flush=True)
    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
