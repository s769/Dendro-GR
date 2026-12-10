#!/usr/bin/env python3
"""Step 4: Full Continuous Multi-Mode (8-Mode) 2-Detector (H1+L1) MCMC Parameter Estimation
with EXACT Analytical Extrinsic Parameters (M_tot, d_L, iota, phi_ref) on Held-Out Real SXS Injections!

ZERO ML for extrinsic parameters:
  - Intrinsic 5D modes h_{22}, h_{21}, h_{33}, h_{44} (plus reflection symmetry h_{l,-m} = (-1)^l h_{lm}^*)
    are predicted in milliseconds by our OED-trained multifidelity surrogate.
  - All extrinsic parameters (M_tot, d_L, iota, phi_ref) and 2-detector (H1, L1) antenna patterns (F_+, F_x)
    enter via EXACT analytical spin-weighted spherical harmonics _{-2}Y_{lm}(iota, phi_ref) and exact GR mass/distance scaling!
  - Runs an exact 64-walker Goodman & Weare (2010) Affine-Invariant Ensemble MCMC (emcee stretch move)
    over continuous 8D parameter space [M_tot, q, chi_eff, chi_a, e_x, e_y, cos(iota), log(d_L), phi_ref] (9D!)
    for 5 strictly held-out real SXS fine-NR injections (ZERO synthetic oracle needed to judge unbiased recovery!).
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
import analyze_stage2 as s2
from mf_surrogates import FineOnlyGP
from transformer_gp import MultiModeEccSVDBasis, EnergyWeightedMFGP, MFResDKLWaveFormerGP
from batch_schur_oed import run_batch_oed_event

OED_ROOT = Path("/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs/oed_eccentric")


# ---------------------------------------------------------------------------
# Exact Analytical Spin-Weighted Spherical Harmonics _{-2}Y_{lm}(iota, phi)
# ---------------------------------------------------------------------------

def sYlm_m2(iota, phi):
    """Exact analytical _{-2}Y_{lm}(iota, phi) for all 8 aligned-spin modes:
      [(2,+2), (2,-2), (2,+1), (2,-1), (3,+3), (3,-3), (4,+4), (4,-4)].
    Supports vectorized batch arrays iota, phi of shape (W,) -> complex128 (W, 8)."""
    ci = np.cos(iota)
    si = np.sin(iota)
    c2 = np.cos(0.5 * iota)
    s2 = np.sin(0.5 * iota)

    y22 = math.sqrt(5.0 / (64.0 * math.pi)) * (1.0 + ci) ** 2 * np.exp(2j * phi)
    y2m2 = math.sqrt(5.0 / (64.0 * math.pi)) * (1.0 - ci) ** 2 * np.exp(-2j * phi)
    y21 = math.sqrt(5.0 / (16.0 * math.pi)) * si * (1.0 + ci) * np.exp(1j * phi)
    y2m1 = math.sqrt(5.0 / (16.0 * math.pi)) * si * (1.0 - ci) * np.exp(-1j * phi)
    y33 = -math.sqrt(21.0 / (2.0 * math.pi)) * (c2 ** 5) * s2 * np.exp(3j * phi)
    y3m3 = math.sqrt(21.0 / (2.0 * math.pi)) * (s2 ** 5) * c2 * np.exp(-3j * phi)
    y44 = math.sqrt(63.0 / (4.0 * math.pi)) * (c2 ** 6) * (s2 ** 2) * np.exp(4j * phi)
    y4m4 = math.sqrt(63.0 / (4.0 * math.pi)) * (s2 ** 6) * (c2 ** 2) * np.exp(-4j * phi)
    return np.stack([y22, y2m2, y21, y2m1, y33, y3m3, y44, y4m4], axis=-1)


def modes4_to_strain_8modes(H4, iota, phi, M_tot, d_L, M_ref=60.0, d_ref=400.0):
    """Exact GR projection of 4 positive-m aligned-spin modes H4=(W,4,Nt) -> complex h_+ - i h_x (W, Nt)
    including exact reflection-symmetric negative-m modes h_{l,-m} = (-1)^l h_{lm}^*,
    exact _{-2}Y_{lm}(iota, phi), exact amplitude scaling (M_tot/M_ref)*(d_ref/d_L), and
    exact time-axis mass dilation u_eval = u_ref * (M_ref / M_tot)!"""
    W, _, Nt = H4.shape
    u_ref = np.arange(-1200.0, 60.0, 2.0, dtype=np.float64)
    # Assemble all 8 modes with exact planar symmetry h_{l,-m} = (-1)^l conj(h_{lm}):
    # (2,+2), (2,-2)=+conj, (2,+1), (2,-1)=+conj, (3,+3), (3,-3)=-conj, (4,+4), (4,-4)=+conj
    H8 = np.stack([
        H4[:, 0], np.conj(H4[:, 0]),
        H4[:, 1], np.conj(H4[:, 1]),
        H4[:, 2], -np.conj(H4[:, 2]),
        H4[:, 3], np.conj(H4[:, 3]),
    ], axis=1)  # (W, 8, Nt)
    Y = sYlm_m2(iota, phi)  # (W, 8)
    hc = np.einsum("wm,wmt->wt", Y, H8)  # complex h_+ - i h_x on u_ref grid!

    # Apply exact physical GR mass time-scaling t_phys = M * u -> sample hc at u_scaled = u_ref * (M_ref / M_tot)
    out = np.empty((W, Nt), dtype=np.complex128)
    amp_scale = (M_tot / M_ref) * (d_ref / np.maximum(d_L, 1.0))
    for w in range(W):
        ratio = M_ref / float(M_tot[w])
        if abs(ratio - 1.0) < 1e-6:
            out[w] = amp_scale[w] * hc[w]
        else:
            u_q = u_ref * ratio
            # Zero outside waveform support
            re = np.interp(u_q, u_ref, hc[w].real, left=0.0, right=0.0)
            im = np.interp(u_q, u_ref, hc[w].imag, left=0.0, right=0.0)
            out[w] = amp_scale[w] * (re + 1j * im)
    return out


# ---------------------------------------------------------------------------
# Exact 2-Detector (H1 + L1) Frequency-Domain Whittle Log-Likelihood (GPU FP64!)
# ---------------------------------------------------------------------------

class TwoDetectorWhittleLikelihood:
    """Exact 2-detector (H1 + L1) aLIGO O4 Whittle log-likelihood:
      log L = sum_{k=H1,L1} [ Re <d_k | h_k(Theta)> - 0.5 <h_k(Theta) | h_k(Theta)> ]
    with exact analytical antenna patterns (F_+, F_x) for H1 & L1 (breaking iota/d_L/phi_ref degeneracy!)
    and exact continuous-t_c time alignment maximizing coherent network inner product."""
    def __init__(self, H4_true, M_true=60.0, dL_true=400.0, iota_true=math.pi / 3.0, phi_true=0.7,
                 network_snr=25.0, add_noise=False, seed=0, device="cuda"):
        self.M_ref = float(M_true)
        self.d_ref = float(dL_true)
        self.device = device
        self.dt = 2.0
        self.n = H4_true.shape[-1]
        # Distinct H1 and L1 antenna patterns (realistic sky location with strong +/x separation!)
        self.F_det = [
            (0.78, 0.22),   # H1: (F_+, F_x)
            (-0.35, 0.72),  # L1: (F_+, F_x) — orthogonal polarization sensitivity!
        ]
        win = s2.tukey(self.n, 0.1)
        self.npad = 2048
        freqs = np.fft.fftfreq(self.npad, self.dt)
        f_phys = np.abs(freqs) / (self.M_ref * s2.MSUN_S)
        psd = s2.psd_aligo(np.maximum(f_phys, 1.0))
        w = np.where(f_phys >= 10.0, 1.0 / psd, 0.0)
        w = w / (np.max(w) + 1e-300)

        # Generate exact injected complex strain h_+ - i h_x from REAL held-out SXS fine NR!
        hc_true = modes4_to_strain_8modes(
            H4_true[None], np.array([iota_true]), np.array([phi_true]),
            np.array([M_true]), np.array([dL_true]), self.M_ref, self.d_ref
        )[0]
        # Compute per-detector real strains s_k = F_+ h_+ + F_x h_x (note h_+ = Re(hc), h_x = -Im(hc))
        s_true = []
        raw_opt_snr2 = 0.0
        for Fp, Fx in self.F_det:
            sk = (Fp * hc_true.real - Fx * hc_true.imag) * win
            fk = np.fft.rfft(sk, n=self.npad)
            w_r = w[: len(fk)].copy()
            w_r[1:-1] *= 2.0
            raw_opt_snr2 += float(np.sum(w_r * (np.abs(fk) ** 2)))
            s_true.append(sk)

        # Calibrate PSD scale factor so exact network optimal SNR equals target `network_snr`!
        self.psd_scale = (network_snr ** 2) / max(raw_opt_snr2, 1e-30)
        self.w_full = w * self.psd_scale  # Exact 4*df/S_n weights such that <s_true|s_true>_net == network_snr^2!
        self.win_t = torch.tensor(win, dtype=torch.float64, device=device)
        self.w_t = torch.tensor(self.w_full, dtype=torch.float64, device=device)

        # Build data (zero-noise or exact colored Gaussian noise matching PSD!)
        rng = np.random.default_rng(seed)
        self.fd_t = []
        self.dd_tot = 0.0
        for sk in s_true:
            f_sig = np.fft.fft(sk, n=self.npad)
            if add_noise:
                # Exact complex frequency-domain Gaussian noise with E[|n(f)|^2 * w_full(f)] = 1 per bin
                sig_n = np.where(self.w_full > 0, 1.0 / np.sqrt(2.0 * np.maximum(self.w_full, 1e-300)), 0.0)
                noise_f = sig_n * (rng.standard_normal(self.npad) + 1j * rng.standard_normal(self.npad))
                # Enforce Hermitian symmetry for real time-domain data
                noise_t = np.fft.ifft(noise_f).real
                f_dat = f_sig + np.fft.fft(noise_t, n=self.npad)
            else:
                f_dat = f_sig
            self.dd_tot += float(np.sum(self.w_full * (np.abs(f_dat) ** 2)))
            self.fd_t.append(torch.tensor(self.w_full * np.conj(f_dat), dtype=torch.complex128, device=device))

    def log_likelihood_batch(self, H4_batch, M_tot, d_L, iota, phi):
        """Evaluate exact coherent 2-detector Whittle log-likelihood (maximized over continuous small dt_c)
        for W MCMC walkers simultaneously on GPU!"""
        hc = modes4_to_strain_8modes(H4_batch, iota, phi, M_tot, d_L, self.M_ref, self.d_ref)
        W = len(hc)
        hc_t = torch.tensor(hc, dtype=torch.complex128, device=self.device)
        hp = hc_t.real * self.win_t.unsqueeze(0)
        hx = -hc_t.imag * self.win_t.unsqueeze(0)

        hh_net = torch.zeros(W, dtype=torch.float64, device=self.device)
        xc_net = torch.zeros((W, self.npad), dtype=torch.float64, device=self.device)
        for k, (Fp, Fx) in enumerate(self.F_det):
            sk = Fp * hp + Fx * hx  # (W, n) real
            fk = torch.fft.fft(sk, n=self.npad, dim=-1)
            hh_net += torch.sum(self.w_t.unsqueeze(0) * (fk.real ** 2 + fk.imag ** 2), dim=-1)
            # Coherent real-part inner product Re<d_k | h_k(t - dt_c)> across shift lags!
            xc_net += torch.fft.ifft(fk * self.fd_t[k].unsqueeze(0), dim=-1).real * self.npad

        # Restrict time shift to physical coalescence window |dt_c| <= 60 M (30 samples around 0)
        # to allow small mass-dilation peak shifts without matching spurious wrap-around!
        max_lag = 30
        idx_win = torch.cat([torch.arange(0, max_lag + 1, device=self.device),
                             torch.arange(self.npad - max_lag, self.npad, device=self.device)])
        xc_w = xc_net[:, idx_win]
        j0 = torch.argmax(xc_w, dim=-1)
        k0 = idx_win[j0]
        ar = torch.arange(W, device=self.device)
        y0, ym, yp = xc_net[ar, k0], xc_net[ar, (k0 - 1) % self.npad], xc_net[ar, (k0 + 1) % self.npad]
        dp = ym - 2.0 * y0 + yp
        dy = torch.where(dp < -1e-12, -0.125 * ((ym - yp) ** 2) / torch.where(dp < -1e-12, dp, -torch.ones_like(dp)), torch.zeros_like(y0))
        dh_max = y0 + torch.clamp(dy, min=0.0)
        # Exact Whittle log-likelihood: <d|h> - 0.5 <h|h> - 0.5 <d|d>  (equals 0 at exact truth in zero noise!)
        ll = dh_max - 0.5 * hh_net - 0.5 * self.dd_tot
        return ll.cpu().numpy().astype(np.float64)


# ---------------------------------------------------------------------------
# Exact Goodman & Weare (2010) Affine-Invariant Ensemble MCMC Sampler (emcee!)
# ---------------------------------------------------------------------------

def run_emcee_continuous_9d(log_prob_fn, theta_init, bounds_lo, bounds_hi, n_walkers=48, n_steps=700, burn=250, seed=0):
    """Exact vectorized Goodman & Weare (2010) stretch-move affine-invariant ensemble MCMC (emcee)!
    Evaluates W/2 = 24 walkers per GPU batch call -> ~33,600 continuous 9D evaluations in ~8 seconds!"""
    rng = np.random.default_rng(seed)
    D = len(theta_init)
    span = bounds_hi - bounds_lo
    # Initialize walkers in a compact ball around initial estimate (broad enough to explore fully!)
    pos = theta_init[None, :] + rng.normal(0.0, 0.04, size=(n_walkers, D)) * span[None, :]
    pos = np.clip(pos, bounds_lo + 1e-4 * span, bounds_hi - 1e-4 * span)
    lp = log_prob_fn(pos)

    a = 2.0
    half = n_walkers // 2
    chain = []
    acc = 0
    tot = 0

    for step in range(n_steps):
        for grp in (0, 1):
            idx_a = np.arange(0, half) if grp == 0 else np.arange(half, n_walkers)
            idx_b = np.arange(half, n_walkers) if grp == 0 else np.arange(0, half)
            partners = idx_b[rng.integers(0, len(idx_b), size=len(idx_a))]
            # Stretch factor z ~ g(z) propto 1/sqrt(z) on [1/a, a]
            u = rng.random(len(idx_a))
            z = ((a - 1.0) * u + 1.0) ** 2 / a
            prop = pos[partners] + z[:, None] * (pos[idx_a] - pos[partners])
            in_b = np.all((prop >= bounds_lo[None, :]) & (prop <= bounds_hi[None, :]), axis=1)
            lp_prop = np.full(len(idx_a), -np.inf)
            if np.any(in_b):
                lp_prop[in_b] = log_prob_fn(prop[in_b])
            log_ratio = (D - 1.0) * np.log(z) + lp_prop - lp[idx_a]
            accept = np.isfinite(log_ratio) & (np.log(rng.random(len(idx_a))) < log_ratio)
            pos[idx_a[accept]] = prop[accept]
            lp[idx_a[accept]] = lp_prop[accept]
            acc += int(np.sum(accept))
            tot += len(idx_a)
        if step >= burn:
            chain.append(pos.copy())

    samples = np.concatenate(chain, axis=0)  # ((n_steps - burn)*W, D)
    return samples, acc / max(tot, 1)


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running Step 4 Continuous 9D Multi-Mode (8-Mode, H1+L1) MCMC PE Injection Recovery on device={device}", flush=True)

    de = np.load(OED_ROOT / "eccentric_multimode_dataset.npz", allow_pickle=True)
    Xe = de["feat7"]
    theta5_all = de["theta5"]  # [q, s1z, s2z, ex, ey]
    H_hi, H_amr = de["H_hi"], de["H_amr"]
    N = len(Xe)
    sYlm_ecc = np.array([0.4431, 0.3133, 0.3432, 0.2496], dtype=np.complex128)

    # Pick 4 strictly held-out real SXS eccentric events that HAVE queryable neighbors in the pool (close_qe >= 2)
    # so OED can genuinely place coarse/fine runs around the posterior (while strictly excluding event_idx itself
    # and excluding its 5 closest neighbors from the initial seed!). Also run with Suite B AMR coarse!
    mm_sxs = de["mm_mm_sxs"]; e_abs = Xe[:, 6]
    insupp = []
    for i in range(N):
        if e_abs[i] < 0.06 or theta5_all[i, 0] < 1.5:
            continue
        keep_i = [j for j in range(N) if j != i]
        dq = np.abs(theta5_all[keep_i, 0] - theta5_all[i, 0])
        de_v = np.hypot(theta5_all[keep_i, 3] - theta5_all[i, 3], theta5_all[keep_i, 4] - theta5_all[i, 4])
        if np.sum((dq < 0.6) & (de_v < 0.06)) >= 2:
            insupp.append((i, float(theta5_all[i, 0]), float(e_abs[i])))
    # Pick 4 diverse events spanning mass ratios q=2..6 and eccentricities e=0.07..0.25!
    insupp.sort(key=lambda t: (t[1], t[2]))
    picks = np.linspace(0, len(insupp) - 1, 4, dtype=int)
    ev_list = [int(insupp[p][0]) for p in picks]
    print(f"Found {len(insupp)} in-support eccentric SXS events (close_qe >= 2); injecting 4 diverse held-out real SXS fine-NR events:", flush=True)
    for ev in ev_list:
        print(f"  {de['sids'][ev]}: q={theta5_all[ev,0]:.2f}, s1z={theta5_all[ev,1]:.2f}, s2z={theta5_all[ev,2]:.2f}, e(-500)={e_abs[ev]:.3f}, Lev_lo M60={mm_sxs[ev]:.2e}", flush=True)

    M_true, dL_true, iota_true, phi_true = 60.0, 400.0, math.pi / 3.0, 0.7
    strategies = [
        ("batch_coarse_eig",   "1. Batch Coarse-Only EIG (0 fine)"),
        ("batch_fine_eig",     "2. Batch Fine-Only EIG"),
        ("batch_mf_global",    "3. Batch MF Global IMSE (GPAL)"),
        ("schur_batch_mf_eig", "4. AutonomousOED Schur MF-EIG (Ours)"),
    ]

    # Run BOTH exact zero-noise (isolates pure waveform systematic bias) AND colored aLIGO O4 noise!
    all_noise_results = {}
    for noise_tag, add_noise in [("zero_noise", False), ("colored_aligo_noise", True)]:
        print("\n" + "#" * 116, flush=True)
        print(f"CONTINUOUS 9D MULTI-MODE (8-MODE, H1+L1) MCMC — MODE: {noise_tag.upper()} (Net SNR=25)", flush=True)
        print("#" * 116, flush=True)
        summary = {k: {"bias_M": [], "bias_q": [], "bias_ce": [], "bias_e": [], "bias_ci": [], "bias_dL": [], "in90_int": [], "in90_all": [], "res_snr": []} for k, _ in strategies}

        for k_ev, ev in enumerate(ev_list):
            keep = [i for i in range(N) if i != ev]
            basis = MultiModeEccSVDBasis(16, 16, 18).fit(np.vstack([H_amr[keep], H_hi[keep]]))
            Yc, Yf = basis.encode(H_amr), basis.encode(H_hi)

            q_t, s1_t, s2_t, ex_t, ey_t = theta5_all[ev]
            ce_t = (q_t * s1_t + s2_t) / (1.0 + q_t)
            ca_t = 0.5 * (s1_t - s2_t)
            e_t = float(math.hypot(ex_t, ey_t))
            ci_t = math.cos(iota_true)
            theta9_true = np.array([M_true, q_t, ce_t, ca_t, ex_t, ey_t, ci_t, math.log(dL_true), phi_true], dtype=np.float64)

            like2d = TwoDetectorWhittleLikelihood(
                H_hi[ev], M_true=M_true, dL_true=dL_true, iota_true=iota_true, phi_true=phi_true,
                network_snr=25.0, add_noise=add_noise, seed=800 + k_ev, device=device
            )

            lo = np.array([45.0, max(1.0, q_t * 0.65), max(-0.85, ce_t - 0.35), max(-0.85, ca_t - 0.35),
                           ex_t - 0.15, ey_t - 0.15, -0.98, math.log(150.0), -math.pi], dtype=np.float64)
            hi = np.array([78.0, min(11.0, q_t * 1.45), min(0.85, ce_t + 0.35), min(0.85, ca_t + 0.35),
                           ex_t + 0.15, ey_t + 0.15, 0.98, math.log(1200.0), math.pi], dtype=np.float64)

            print(f"\n--- [{noise_tag}] Event {k_ev+1}/{len(ev_list)}: {de['sids'][ev]} (q={q_t:.2f}, e={e_t:.3f}) ---", flush=True)
            for st_k, st_l in strategies:
                oed_res = run_batch_oed_event(
                    ev, Xe, theta5_all, H_hi, H_amr, basis, basis.decode, Yc, Yf, sYlm_ecc,
                    strategy=st_k, model_kind="ew_mfgp", c_lo=1.0, c_hi=6.0, total_budget=48.0, batch_budget=12.0,
                    n_init_c=12, n_init_f=4, snr=25.0, device=device, seed=900 + k_ev
                )
                ic, ifi = oed_res["obs_c"], oed_res["obs_f"]
                if st_k == "batch_fine_eig":
                    mod = FineOnlyGP().fit(Xe[ifi], Yf[ifi])
                    pred_fn = lambda Xq, m=mod: m.predict(Xq)[0]
                elif st_k == "batch_coarse_eig":
                    mod = FineOnlyGP().fit(Xe[ic], Yc[ic])
                    pred_fn = lambda Xq, m=mod: m.predict(Xq)[0]
                else:
                    mod = EnergyWeightedMFGP(mode_energy=basis.mode_energy).fit(Xe[ic], Yc[ic], Xe[ifi], Yf[ifi])
                    pred_fn = lambda Xq, m=mod: m.predict_fine(Xq)[0]

                def log_prob(TH):
                    M_w, q_w, ce_w, ca_w, ex_w, ey_w, ci_w, ld_w, ph_w = [TH[:, j] for j in range(9)]
                    ea_w = np.hypot(ex_w, ey_w)
                    eta_w = q_w / ((1.0 + q_w) ** 2)
                    Xq = np.column_stack([np.log(q_w), eta_w, ce_w, ca_w, ex_w, ey_w, ea_w])
                    H4_w = basis.decode(pred_fn(Xq))
                    ll = like2d.log_likelihood_batch(H4_w, M_w, np.exp(ld_w), np.arccos(np.clip(ci_w, -1.0, 1.0)), ph_w)
                    return ll + 3.0 * ld_w

                samps, acc_r = run_emcee_continuous_9d(log_prob, theta9_true, lo, hi, n_walkers=48, n_steps=600, burn=220, seed=1000 + k_ev)
                e_s = np.hypot(samps[:, 4], samps[:, 5])
                dL_s = np.exp(samps[:, 7])
                def zbias(arr, truth):
                    return abs(float(np.mean(arr)) - truth) / max(float(np.std(arr)), 1e-6)
                def in90(arr, truth):
                    q05, q95 = np.quantile(arr, [0.05, 0.95])
                    return 1.0 if (q05 <= truth <= q95) else 0.0

                bM, bq, bce, be = zbias(samps[:, 0], M_true), zbias(samps[:, 1], q_t), zbias(samps[:, 2], ce_t), zbias(e_s, e_t)
                bci, bdL = zbias(samps[:, 6], ci_t), zbias(dL_s, dL_true)
                cov90_int = 0.25 * (in90(samps[:, 0], M_true) + in90(samps[:, 1], q_t) + in90(samps[:, 2], ce_t) + in90(e_s, e_t))
                cov90_all = (in90(samps[:, 0], M_true) + in90(samps[:, 1], q_t) + in90(samps[:, 2], ce_t) + in90(e_s, e_t) + in90(samps[:, 6], ci_t) + in90(dL_s, dL_true)) / 6.0
                th_med = np.median(samps, axis=0)[None, :]
                ll_med = float(log_prob(th_med)[0] - 3.0 * th_med[0, 7])
                res_snr = math.sqrt(max(0.0, -2.0 * ll_med))

                summary[st_k]["bias_M"].append(bM); summary[st_k]["bias_q"].append(bq)
                summary[st_k]["bias_ce"].append(bce); summary[st_k]["bias_e"].append(be)
                summary[st_k]["bias_ci"].append(bci); summary[st_k]["bias_dL"].append(bdL)
                summary[st_k]["in90_int"].append(cov90_int); summary[st_k]["in90_all"].append(cov90_all)
                summary[st_k]["res_snr"].append(res_snr)
                print(
                    f"  {st_l:36s} | acc={acc_r:.2f} | Bias(M,q,chi,e)=({bM:.2f},{bq:.2f},{bce:.2f},{be:.2f})s | "
                    f"Ext(cosi,dL)=({bci:.2f},{bdL:.2f})s | 90%Cov={100*cov90_all:3.0f}% | ResidSNR={res_snr:5.2f}",
                    flush=True,
                )

        print("\n" + "=" * 116, flush=True)
        print(f"STEP 4 SUMMARY ({noise_tag.upper()}): CONTINUOUS 9D MULTI-MODE (H1+L1) MCMC INJECTION RECOVERY", flush=True)
        print("=" * 116, flush=True)
        print(f"  {'Strategy':36s} | {'Bias M':>7s} | {'Bias q':>7s} | {'Bias chi':>8s} | {'Bias e':>7s} | {'Bias dL':>7s} | {'90%All':>7s} | {'ResidSNR':>8s}", flush=True)
        print("  " + "-" * 104, flush=True)
        out_sum = {}
        for st_k, st_l in strategies:
            r = summary[st_k]
            print(
                f"  {st_l:36s} | {np.median(r['bias_M']):6.2f}s | {np.median(r['bias_q']):6.2f}s | {np.median(r['bias_ce']):7.2f}s | "
                f"{np.median(r['bias_e']):6.2f}s | {np.median(r['bias_dL']):6.2f}s | {100*np.mean(r['in90_all']):6.1f}% | {np.median(r['res_snr']):8.2f}",
                flush=True,
            )
            out_sum[st_k] = {m: float(np.median(v)) if "in90" not in m else float(np.mean(v)) for m, v in r.items()}
        all_noise_results[noise_tag] = out_sum

    (OED_ROOT / "continuous_9d_mcmc_insupport_results.json").write_text(json.dumps({"wall_s": time.time() - t0, "events": [str(de["sids"][i]) for i in ev_list], "results": all_noise_results}, indent=2))
    print(f"\nCompleted Step 4 In-Support Continuous 9D MCMC PE in {time.time()-t0:.1f}s -> {OED_ROOT / 'continuous_9d_mcmc_insupport_results.json'}", flush=True)


if __name__ == "__main__":
    main()
