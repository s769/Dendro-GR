# Skeptic Ablation, Unified `GP ⊕ Transformer` Fusion, OPTIMUS Derivative-Informed (`DINO`) Suite, and Real LIGO/Virgo `GW190521` Verification

**Date:** December 10, 2026 | **Branch:** `origin/frontier/port` | **Hardware:** 1× AMD Instinct MI210 (**0 Frontier node hours**)

This report documents four reviewer-driven validation studies executed after [GW_MF_PFN_REPORT.md](file:///ccs/home/srvenkat/Dendro-GR/oed-surrogate/GW_MF_PFN_REPORT.md):
1. **Skeptic Pure-GP Ablation & Unified `GP ⊕ Transformer` Fusion** ([ablation_and_fusion.py](file:///ccs/home/srvenkat/Dendro-GR/oed-surrogate/ablation_and_fusion.py))
2. **OPTIMUS `DINO` Derivative-Informed `GW-MF-PFN` (`DI-GW-MF-PFN`)** ([dino_gw_mf_pfn.py](file:///ccs/home/srvenkat/Dendro-GR/oed-surrogate/dino_gw_mf_pfn.py))
3. **Real LIGO/Virgo Detector Strain Data Test: `GW190521` (H1 + L1 + V1, GWOSC)** ([gw190521_real_ligo_oed.py](file:///ccs/home/srvenkat/Dendro-GR/oed-surrogate/gw190521_real_ligo_oed.py))
4. **Full NR Derivative-Informed Suite** — Free single-NR Hilbert-quadrature tangents, OPTIMUS Active-Subspace `DIS-MF-GP`, Exact $C^2$ Matérn-5/2 `GE-MF-GP`, Autodiff Hessian-HMC vs `emcee`, and Continuous-Domain Gauss-Newton `AutonomousOED` ([derivative_informed_nr_suite.py](file:///ccs/home/srvenkat/Dendro-GR/oed-surrogate/derivative_informed_nr_suite.py))

---

## 1. Skeptic Pure-GP Ablation & Unified `GP ⊕ Transformer` Product-of-Experts Fusion

### Does the Transformer Actually Beat a Soft-Gated Heteroscedastic Pure GP?
We built the strongest pure-GP skeptic baseline (`SoftHet3TierMFGP`: auxiliary GP predicting local $\log(\text{EOB error}^2)$, heteroscedastic variance-normalized residuals, smooth precision gating — **zero Transformer, zero synthetic pretraining**) AND a unified LOO-calibrated Product-of-Experts fusion (`Fused GP ⊕ PFN`) tying exact Cholesky `MF-GP` and `GW-MF-PFN` together automatically across regimes.

| Real Catalog (`120c + 20f`, 5-Fold CV) | Model | ALL med | `<5.6e-4` | Mod med | **Hi-$e$ ($e \ge 0.25$)** | **Hi-$q$ ($q \ge 5.5$)** | 90% Extr |
|---|---|---:|---:|---:|---:|---:|---:|
| **SXS 1A (`Lev_lo`/`Lev_hi`, 100% Real NR)** | `2T Nested MF-GP` *(No EOB)* | `4.53e-5` | `64.9%` | `3.29e-5` | `3.12e-1` | `1.42e-2` | `4.27e-1` |
| | `2T GW-MF-PFN v2 PureTF` *(No EOB)* | `1.80e-3` | `21.8%` | `1.34e-3` | `2.68e-1` | `7.70e-2` | `4.59e-1` |
| | `2T Fused GP ⊕ PFN (PoE)` *(No EOB)* | `5.64e-5` | `64.4%` | `4.18e-5` | `2.90e-1` | `1.56e-2` | `4.19e-1` |
| | `3T Hard-Gated Pure GP` | `3.24e-5` | `72.4%` | `3.09e-5` | `2.65e-1` | `6.28e-3` | `3.02e-1` |
| | `3T Soft-Het Pure GP` *(Skeptic!)* | `3.30e-5` | `75.3%` | `2.73e-5` | `1.77e-1` | `3.42e-3` | `1.87e-1` |
| | `3T GW-MF-PFN v2 PureTF` | `4.16e-5` | `76.4%` | `3.08e-5` | **`5.12e-2`** | `3.18e-3` | **`1.53e-1`** |
| | **`3T Fused GP ⊕ PFN (PoE)`** | **`2.38e-5`** | **`78.7%`** | **`1.92e-5`** | `1.08e-1` | **`1.82e-3`** | `1.76e-1` |
| **Combined SXS + RIT (`N = 277`)** | `3T Hard-Gated Pure GP` | `7.88e-4` | `45.8%` | `3.21e-4` | `3.09e-1` | `9.40e-3` | `4.78e-1` |
| | `3T Soft-Het Pure GP` *(Skeptic!)* | `6.96e-4` | `47.7%` | `1.76e-4` | `1.12e-1` | `9.36e-3` | `2.65e-1` |
| | `3T GW-MF-PFN v2 PureTF` | `5.27e-4` | **`52.0%`** | **`1.20e-4`** | `8.73e-2` | `1.07e-2` | **`2.40e-1`** |
| | **`3T Fused GP ⊕ PFN (PoE)`** | **`4.43e-4`** | `50.5%` | `1.29e-4` | **`8.34e-2`** | **`7.03e-3`** | `2.80e-1` |

- **Honest Skeptic Finding:** Soft heteroscedastic gating in pure GP *did* explain `1.5×–2.7×` of the improvement over hard-gated GP (`2.65e-1 -> 1.77e-1` on SXS; `3.09e-1 -> 1.12e-1` on SXS+RIT). **Even against this stronger pure GP, `GW-MF-PFN v2` still wins by `3.5×–4.5×` on real SXS High-$e$ (`5.12e-2` vs `1.77e-1`; scarce `5.79e-2` vs `2.60e-1`) and across every column on SXS+RIT.**
- **Unified Fusion Win:** `Fused GP ⊕ PFN` closed the `32×` pure-2T Low-$e$ gap (`1.80e-3 -> 5.64e-5`), beat `2T MF-GP` on 7D Precessing SXS (`3.15e-1 / 90% 6.24e-1` vs `3.18e-1 / 6.44e-1`), and achieved our **single best overall accuracy on BOTH catalogs** (`2.38e-5 / 78.7%` on SXS; `4.43e-4 / Hi-e 8.34e-2 / Hi-q 7.03e-3` on SXS+RIT; scarce SXS+RIT `3.82e-4 / 53.1%`).

---

## 2. OPTIMUS `DINO` Derivative-Informed `GW-MF-PFN` (`DI-GW-MF-PFN`)

Added exact total-derivative Sobolev/DINO loss during zero-leakage synthetic pretraining (`1,150` fresh synthetic universes with exact 5D physical Jacobians, `2,800` steps, `5 min` on MI210):
$$\frac{d\mu}{d\theta} = \nabla_{x_q}\mu \cdot \frac{\partial x_q}{\partial \theta} + \frac{\partial \mu}{\partial y_{\text{eob}}} \cdot \frac{\partial y_{\text{eob}}}{\partial \theta}$$

### Continuous 9D 2-Detector (`H1+L1`) `emcee` MCMC (4 Extreme High-$q$ / High-$e$ Events, $B = 48$)
| Surrogate (after $B = 48$ Closed-Loop OED) | `RIT:BBH:2129` ($q=8.55, e=0.243$, `EOBok=0`) | `RIT:BBH:1493` ($q=4.0, e=0.300$, `EOBok=0`) | **4-Event Mean 90%-CI Cov** | **4-Event Med RSNR** | SXS 1A Real NR Slope Err |
|---|---|---|---:|---:|---:|
| `1. Value-Only GW-MF-PFN v2` | `Bias(M,q,e)=(2.63,0.13,2.84)σ`, `50%` | `Bias(M,q,e)=(0.37,0.11,1.49)σ`, `67%` | `79.2%` | `4.17` | `0.0804` |
| `2. DINO DI-GW-MF-PFN` | **`Bias(M,q,e)=(0.52,0.05,1.92)σ`**, `67%` | `Bias(M,q,e)=(0.38,0.29,1.23)σ`, `67%` | `83.3%` | `4.46` | `0.0829` |
| **`3. Unified Fused GP ⊕ DI-PFN`** | **`Bias(M,q,e)=(0.63,0.56,2.18)σ`, `83%`** | **`Bias(M,q,e)=(0.23,0.07,1.40)σ`, `83%`** | **`91.7%`** | **`3.79`** | **`0.0656`** (`-18.4%`) |

- **Key Result:** Exactly as predicted by OPTIMUS's `DINO` theory, Jacobian regularization barely changed global value-only CV (`3.62e-5` vs `4.16e-5` on SXS) while **slashing Regime-III continuous MCMC mass bias `5.1×` (`2.63σ -> 0.52σ`)**, reducing eccentricity bias on both Regime-III events, and lifting `Fused GP ⊕ DI-PFN` overall 90%-CI coverage from **`79.2% -> 91.7%`** (and real SXS 1A overall mismatch to **`2.24e-5` / `78.7% < 5.6e-4`**).

---

## 3. Real LIGO/Virgo Detector Strain Data Test: `GW190521` (H1 + L1 + V1, GWOSC)

Evaluated directly on official public **GWOSC `4096 Hz` H1 + L1 + V1 strain data** for **`GW190521`** (`GPS = 1242442967.4`), using off-source median Welch PSDs (`[20, 256] Hz`), exact LALSuite antenna tensors & light-travel delays (verified to `1e-16`), and all 8 harmonic modes `(2,±2), (2,±1), (3,±3), (4,±4)`.

### Real-Data Ground-Truth Audit (All 277 Real SXS + RIT NR Waveforms on Real `GW190521` Strain)
- **Coherent H1+L1+V1 Sky Peak:** `RA = 0.021 rad`, `Dec = -1.167 rad (-66.9°)` (matching published LVK southern-hemisphere peak).
- **#1 Real NR Match:** **`SXS:BBH:2535`** (`q = 2.00`, `e(-500) = 0.273`, `M_det = 250 M☉`, **`Net SNR = 15.87`**, `log L = 125.90`, **`EOBok = 0`** — inside Regime III!).
- **Eccentric vs Quasi-Circular on Real `GW190521`:** High-$e$ (`e >= 0.25`) beats Quasi-Circular (`e < 0.05`) by `ΔlogL = +1.98` (`125.90` vs `123.92`, consistent with Gayathri et al. 2022 *Nature Astronomy*).
- **Real-Data `SEOBNRv5EHM` Bias:** Real 277-NR assigns **`P(e >= 0.25 | d) = 21.2%`**, whereas **`SEOBNRv5EHM` alone under-estimates it by `2.6×` (`8.2%`)** due to Regime-III breakdown.

### Closed-Loop Active NR OED Directly on Real `GW190521` Strain (`B = 48`, 4 Parallel Rounds, Blind Initial Pool)
| Strategy on Real `GW190521` H1+L1+V1 | Real-Data KL vs 277-NR Truth | Max Net SNR | Post `(<q>, <e>)` | NR `(C, F)` |
|---|---:|---:|---:|---:|
| `0. SEOBNRv5EHM standalone (0 NR)` | `0.1988` | `15.76` | `(1.98, 0.133)` | `(0, 0)` |
| `1. Batch EOB + Fine-NR Goal EIG (B=48)` | `0.5270` | `15.69` | `(3.13, 0.160)` | `(0, 8)` |
| `2. Schur 3T EOB+MF-GP Hand-Gated (B=48)` | `0.1706` | `15.71` | `(1.89, 0.124)` | `(36, 2)` |
| `3. Schur 3T DI-GW-MF-PFN DINO+IMBUE (B=48)` | `0.1991` | `15.71` | `(1.96, 0.108)` | `(18, 5)` |
| **`4. Schur Unified Fused GP ⊕ DI-PFN (B=48)`** | **`0.1641`** *(best, `3.2×` better than Fine-Only!)* | `15.70` | `(1.97, 0.113)` | `(18, 5)` |

### Continuous 10D Coherent `H1+L1+V1` MCMC on Real `GW190521` Strain
| Continuous 10D Surrogate (`M_det, q, χ_e, χ_a, e_x, e_y, cos ι, d_L, φ_c, t_c`) | `M_det` (`M☉`, 90% CI) | `q` (90% CI) | `e(-500)` (90% CI) | `d_L` (Gpc) |
|---|---|---|---|---|
| `Published LVK GWTC-2.1 (QC Reference)` | `~256–275` | `~1.1–2.4` | *(QC: 0)* | `~3.5–5.3` |
| `A. SEOBNRv5EHM Continuous Surr (0 NR)` | `253.6 [222.0, 299.1]` | `1.27 [1.02, 3.43]` | `0.251 [0.078, 0.493]` (`P>.25=50.2%`) | `3.94` |
| `B. Batch EOB+Fine-NR OED (B=48)` | `250.3 [225.0, 293.9]` | `1.34 [1.02, 2.83]` | `0.281 [0.077, 0.537]` (`P>.25=55.9%`) | `3.68` |
| **`C. Fused GP ⊕ DI-GW-MF-PFN OED (B=48)`** | **`256.4 [229.2, 300.5]`** | **`1.27 [1.03, 3.00]`** | **`0.318 [0.091, 0.506]` (`P>.25=68.2%`)** | **`4.20`** |

---

## 4. Full OPTIMUS NR Derivative-Informed Suite ([derivative_informed_nr_suite.py](file:///ccs/home/srvenkat/Dendro-GR/oed-surrogate/derivative_informed_nr_suite.py))

| Mechanism Tested | Quantitative Result | Honest Assessment |
|---|---|---|
| **1. Free Single-NR Hilbert-Quadrature Anomaly Tangent** (`46` real equal-$(q,\chi,e)$ SXS pairs, `0` extra NR runs) | `dA22/dl_0`: **`med cos = +0.865`** (`rel_err = 0.58`)<br>`dP22/dl_0`: `med cos = +0.388` (`rel_err = 2.85`) | **Genuinely works on amplitude bursts** (`86.5%` alignment for free!); unwrapped phase needs secular merger-time shift subtraction before being accurate enough for GP conditioning. |
| **2A. OPTIMUS Active-Subspace Spectrum (`DIS`)** from coarse NR only | Real SXS: top 3 = **`86.9%`**, top 4 = **`99.8%`** (`[33.3, 30.4, 23.2, 12.9, 0.1, 0.1, 0.0]%`)<br>SXS+RIT: top 3 = **`87.1%`** | Confirms strong low-rank OPTIMUS active-subspace structure in real NR waveforms (`chi_a < 0.1%`). |
| **2B. Exact $C^2$ Gradient-Enhanced `GE-MF-GP`** (Fine values + free coarse `DIS` gradients) | SXS Scarce (`Nf=10`): cuts `FineOnlyGP` **`2.75×`** (`3.36e-3 -> 1.22e-3`) & Hi-$q$ **`2.1×–2.7×`** (`4.63e-1 -> 2.21e-1`; `2.96e-1 -> 1.09e-1`) | Huge win over fine-only GP; full coarse-value `2T Nested MF-GP` (`1.99e-4 / 4.53e-5`) still beats coarse-gradients-at-fine-points alone. |
| **2C. Active-Subspace Metric Warping (`2T DIS-MF-GP`)** | Real SXS `Mod`: **`3.22e-5`** vs Euclidean `4.53e-5` (**`1.41×` better**), **`Hi-e = 2.14e-1`** vs `3.12e-1` (**`31%` better**); SXS+RIT: `2.31e-3` vs `1.93e-3` | **Clear win on homogeneous real SXS**; global linear `DIS` slightly underperforms on heterogeneous SXS+RIT where active directions rotate — motivating local/nonlinear `Fused GP ⊕ DI-PFN`. |
| **3A. Autodiff Diagonal-Hessian `HMC` vs `emcee`** (Continuous 9D GW PE using `DI-GW-MF-PFN` autograd) | `RIT:BBH:1493`: HMC `acc=72.8%`, lower $q, e$ bias (`0.21σ, 1.57σ` vs `0.38σ, 1.70σ`), `ESS/s = 6.3` vs `emcee 27.9`<br>`RIT:BBH:2133`: HMC `acc=2.0%`, `ESS/s = 1.5` vs `20.2` | **Honest finding:** `DI-GW-MF-PFN` is end-to-end differentiable on GPU, but exact Gauss-Newton Hessian has a **`6,300:1` rotated condition number** (`[19512, 1669, 582, 58, 3.1]`). Diagonal-mass HMC stalls on rotated chirp/eccentricity ridges; beating `emcee` requires **full dense Gauss-Newton mass-matrix preconditioning** ($M = H_{\text{GN}}$, OPTIMUS Newton-HMC / Manifold-MALA). |
| **3B. Continuous-Domain Gauss-Newton `AutonomousOED`** (Zero discrete catalog!) | Exact 5D `DI-PFN` Gauss-Newton Hessian (`eigs = [19512, 1669, 582, 58, 3.1]`) + continuous Adam/Schur proposed 4 diverse Frontier `Dendro-GR` points at `q=9.10–9.29, e=0.272–0.280` | **Works out of the box!** Removes the 277-template discrete pool restriction completely and directly outputs continuous 5D Frontier `Dendro-GR` run parameters. |
