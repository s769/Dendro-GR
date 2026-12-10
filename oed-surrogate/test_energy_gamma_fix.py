#!/usr/bin/env python3
"""Targeted 30-second ablation testing the exact bug diagnosed in Audit 2 & Audit 4:
Replacing unweighted median(s2_d / s2_c) across 44 unit-scaled SVD modes with
physical waveform-energy-weighted gamma_d = sum(e_m * s2_d_m) / sum(e_m * s2_c_m),
where e_m = [sd_A^2, sd_P^2] is the true physical energy of each SVD mode!
"""
import sys
import time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/campaign-notes")
sys.path.insert(0, "/ccs/home/srvenkat/Dendro-GR/oed-surrogate")
from mf_surrogates import WaveformSVDBasis, FineOnlyGP, MFCoKrigingGP, matern52
from run_mf_oed_inference import FastGWLikelihood, loglike_to_posterior, posterior_metrics, compute_eig_moore_gair_schur
from audit_oed_failure_modes import make_adversarial_nonsmooth_amr

OED_ROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_eccentric")


class EnergyWeightedMFGP(MFCoKrigingGP):
    """Same exact Kennedy & O'Hagan Co-Kriging GP, but estimates gamma_d weighted by true
    physical waveform SVD energy (sd_A^2, sd_P^2) instead of unweighted median over noise modes."""
    def __init__(self, mode_energy, rho=1.0):
        super().__init__(rho=rho)
        self.mode_energy = np.asarray(mode_energy, dtype=np.float64)
        self.mode_energy = self.mode_energy / (np.sum(self.mode_energy) + 1e-30)

    def fit(self, X_c, Y_c, X_f, Y_f):
        super().fit(X_c, Y_c, X_f, Y_f)
        if len(X_f) > 0:
            # Energy-weighted discrepancy variance ratio (tracks physical phase/amp discrepancy!)
            g_raw = float(np.sum(self.mode_energy * self.s2_d) / max(np.sum(self.mode_energy * self.s2_c), 1e-12))
            self.gamma_d = float(np.clip(g_raw, 5e-4, 2.0))
            self._build_joint_factor()
        return self


def run_cont5d_check(data, A_coarse, P_coarse, label, event_indices, device="cuda"):
    X = data["feat7"]; theta5 = data["theta5"]
    A_hi, P_hi = data["A_hi"], data["P_hi"]; N = len(X)
    basis_or = WaveformSVDBasis(22, 22).fit(A_hi, P_hi)
    oracle_gp = FineOnlyGP().fit(X, basis_or.encode(A_hi, P_hi))

    rng_g = np.random.default_rng(2026)
    print(f"\n--- {label} (Continuous 5D Posterior, 1,200 pts, SNR=25, B=48, c_hi=6) ---", flush=True)
    for mode_lbl, use_ew in [("Original MFGP (median gamma_d)", False), ("Energy-Weighted MFGP (physical gamma_d)", True)]:
        kls, jss, bqs, bes, evs, acs, afs, seq0 = [], [], [], [], [], [], [], ""
        for k, ev in enumerate(event_indices[:6]):
            t0 = theta5[ev].copy(); q0, s10, s20, ex0, ey0 = t0
            M_cont = 1200
            dq = rng_g.normal(0.0, 0.08 * q0, size=M_cont); dq[0] = 0.0
            ds1 = rng_g.normal(0.0, 0.05, size=M_cont); ds1[0] = 0.0
            ds2 = rng_g.normal(0.0, 0.05, size=M_cont); ds2[0] = 0.0
            dex = rng_g.normal(0.0, 0.025, size=M_cont); dex[0] = 0.0
            dey = rng_g.normal(0.0, 0.025, size=M_cont); dey[0] = 0.0
            q_g = np.clip(q0 + dq, 1.0, 12.0); s1_g = np.clip(s10 + ds1, -0.95, 0.95); s2_g = np.clip(s20 + ds2, -0.95, 0.95)
            ex_g = ex0 + dex; ey_g = ey0 + dey; ea_g = np.hypot(ex_g, ey_g)
            X_cont = np.column_stack([np.log(q_g), q_g / ((1 + q_g) ** 2), (q_g * s1_g + s2_g) / (1 + q_g), 0.5 * (s1_g - s2_g), ex_g, ey_g, ea_g])
            th5_cont = np.column_stack([q_g, s1_g, s2_g, ex_g, ey_g])
            A_t_c, P_t_c = basis_or.decode(oracle_gp.predict(X_cont)[0])
            A_t_c[0], P_t_c[0] = A_hi[ev], P_hi[ev]

            like = FastGWLikelihood(A_hi[ev] * np.exp(1j * P_hi[ev]), dt=2.0, mass=60.0, snr=25.0, device=device)
            p_t = loglike_to_posterior(like.matches_and_loglike(A_t_c, P_t_c)[2])

            keep = [i for i in range(N) if i != ev]
            b = WaveformSVDBasis(22, 22).fit(np.vstack([A_coarse[keep], A_hi[keep]]), np.vstack([P_coarse[keep], P_hi[keep]]))
            Yc, Yf = b.encode(A_coarse, P_coarse), b.encode(A_hi, P_hi)
            # Physical mode energy: amplitude & phase energy normalized per channel
            eA = (b.sd_A.ravel() ** 2); eA /= np.sum(eA)
            eP = (b.sd_P.ravel() ** 2); eP /= np.sum(eP)
            mode_e = np.concatenate([0.2 * eA, 0.8 * eP])

            rng = np.random.default_rng(500 + k)
            dists = np.linalg.norm((X - X[ev]) / (X.std(0) + 1e-6), axis=1)
            forbidden = {int(ev)}
            perm_init = rng.permutation(np.argsort(dists)[5:])
            obs_c, obs_f = set(int(i) for i in perm_init[:12]), set(int(i) for i in perm_init[:4])
            spent, ac, af, seq = 0.0, 0, 0, []
            c_lo, c_hi, budget = 1.0, 6.0, 48.0

            while True:
                ic, ifi = sorted(obs_c), sorted(obs_f)
                if use_ew:
                    mod = EnergyWeightedMFGP(mode_e, rho=1.0).fit(X[ic], Yc[ic], X[ifi], Yf[ifi])
                else:
                    mod = MFCoKrigingGP(rho=1.0).fit(X[ic], Yc[ic], X[ifi], Yf[ifi])
                Zm, _ = mod.predict_fine(X); _, Yfs = mod.sample_joint(X, 16, rng); cb, nvc, nvf = mod.joint_cov(X)
                rem = budget - spent
                if rem < c_lo - 1e-9:
                    break
                cc = [i for i in range(N) if (i not in obs_c) and (i not in forbidden)] if rem >= c_lo - 1e-9 else []
                cf = [i for i in range(N) if (i not in obs_f) and (i not in forbidden)] if rem >= c_hi - 1e-9 else []
                Am, Pm = b.decode(Zm)
                _, ovm, _ = like.matches_and_loglike(Am, Pm)
                sig2 = like.epistemic_mismatch_var(Am, Pm, *b.decode(Yfs))
                eigs, _ = compute_eig_moore_gair_schur(ovm, sig2, cb, nvc, nvf, 25.0, goal_oriented=True)
                best_sc, pi, pl = -1.0, -1, -1
                for i in cc:
                    if float(eigs[i, 0]) / c_lo > best_sc:
                        best_sc, pi, pl = float(eigs[i, 0]) / c_lo, i, 0
                for i in cf:
                    if float(eigs[i, 1]) / c_hi > best_sc:
                        best_sc, pi, pl = float(eigs[i, 1]) / c_hi, i, 1
                if pi < 0:
                    break
                if pl == 0: obs_c.add(pi); spent += c_lo; ac += 1; seq.append("C")
                else: obs_f.add(pi); spent += c_hi; af += 1; seq.append("F")

            A_s_c, P_s_c = b.decode(mod.predict_fine(X_cont)[0])
            mm_c, _, ll_s = like.matches_and_loglike(A_s_c, P_s_c)
            pm = posterior_metrics(p_t, loglike_to_posterior(ll_s), th5_cont)
            kls.append(pm["kl"]); jss.append(pm["js"]); bqs.append(pm["bias_q_sig"]); bes.append(pm["bias_e_sig"])
            evs.append(float(mm_c[0])); acs.append(ac); afs.append(af)
            if k == 0:
                seq0 = "".join(seq)
        print(
            f"  {mode_lbl:40s} | Cont KL={np.median(kls):.2e} | JS={np.median(jss):.2e} | "
            f"Bias_q={np.median(bqs):.2f}s | Bias_e={np.median(bes):.2f}s | ev_mm={np.median(evs):.2e} | "
            f"avg(+c,+f)=({np.mean(acs):.1f},{np.mean(afs):.1f}) | seq0={seq0}",
            flush=True,
        )


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = np.load(OED_ROOT / "eccentric_oed_dataset.npz", allow_pickle=True)
    e_abs = data["feat7"][:, 6]; mm_sxs = data["mm_sxs_60"]
    hard_cands = np.where((mm_sxs > 4e-4) & (e_abs > 0.06))[0]
    event_indices = [int(i) for i in hard_cands[np.argsort(mm_sxs[hard_cands])[-10:]]]
    run_cont5d_check(data, data["A_amr"], data["P_amr"], "Suite B (Smooth AMR)", event_indices, device)
    A_c, P_c, _ = make_adversarial_nonsmooth_amr(data)
    run_cont5d_check(data, A_c, P_c, "Suite C (Adversarial Non-Smooth AMR)", event_indices, device)
    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
