# Live Frontier Exascale `Dendro-GR` Closed-Loop Campaign Plan (`GEO165`)

**Budget:** `15,926 NH` starting (`~15,400 NH` remaining as of 2026-12-12; expires `2027-01-30`).
**Hardened Frontier MI250X Runner:** [run_live_case.job](file:///ccs/home/srvenkat/Dendro-GR/oed-surrogate/frontier_live_campaign/run_live_case.job) (`FI_MR_CACHE_MONITOR=memhooks`, `MPICH_OFI_NIC_POLICY=GPU`, `MPICH_GPU_IPC_ENABLED=0` for `≥4N`, `CKPT_FREQ=2500`, 30s physics/stability watchdog, automatic post-ringdown `t ≥ t_mrg + 205 M` early-stop `DONE`).

---

## Phase 1: Live Frontier `q = 6..12` Aligned-Spin Eccentric Closed-Loop OED vs. Unbiased Equal-NH Baseline
**Goal:** Head-to-head live exascale validation beyond the `q = 10` SXS/RIT & `SEOBNRv5EHM` ceiling on two held-out real Frontier `L17_15` fine targets:
- `tgt_q10_e26` (`q = 10.0, χ₂ = +0.20, pt = 0.86`, **DONE**, `89.5 NH`, `1/r = 0.9952`)
- `tgt_q12_e16` (`q = 12.0, χ₂ = 0.00, pt = 0.92`, **DONE**, `80.5 NH`, `1/r = 0.9917`)

| Wave | Track A: Ours (`Fused ChannelDIS-GP ⊕ DI-GW-MF-PFN + AutonomousOED`) | Track B: Unbiased Equal-NH Fine-Only Active Baseline | Est. NH | Status |
| :--- | :--- | :--- | :---: | :--- |
| **Wave 1 (Round 0)** | `8` coarse (`c01`–`c08`, `L17_14`, `2N`) + `2` nested fine (`f01, f05`, `L17_15`, `8N`) + `2` held-out fine targets | Shares `f01, f05` (`2` fine); Wave 2 adds equal-NH fine baseline runs | `~580 NH` | **11/12 DONE** (`f01` finishing ~12 PM) |
| **Wave 2 (OED Rd 1)** | `4` coarse + `2` fine selected blindly by Continuous Block-Schur `AutonomousOED` (`~250 NH`) | `3` fine (`L17_15`) selected by Fine-Only GP OED (`~250 NH`) + `2` Wave-1 equalization fine seeds (`fb02, fb08`, `~165 NH`) | `~665 NH` | Ready to launch upon `f01` `DONE` |
| **Wave 3 (OED Rd 2)** | `4` coarse + `2` fine (`~250 NH`, total Track A ≈ `890 NH`) | `3` fine (`~250 NH`, total Track B ≈ `890 NH` — exact equal-NH!) | `~500 NH` | Follows Wave 2 |

---

## Phase 2: Generic 9D Precessing + Eccentric `DI-GW-MF-PFN` Pretraining (0 Frontier NH, Local MI210)
**Goal:** Upgrade `DI-GW-MF-PFN` from `x_dim = 7` to generic **9D intrinsic BBH** (`x_dim = 11`: `log q, η, χ₁x, χ₁y, χ₁z, χ₂x, χ₂y, χ₂z, ex, ey, e`), pretrained strictly on synthetic randomized GR universes combining Boyle minimal-rotation $SO(3)$ spin-precession dynamics + eccentric amplitude/phase/higher-mode modulations (~25 min on local MI210, zero real-NR leakage).
- Extend `Precessing7DSVDBasis` (`transformer_gp.py`) to **all `(ℓ=2, m=-2..+2)` + `(3, ±3)` + `(4, ±4)` co-precessing modes + 3D minimal-rotation frame angles** so fully generic asymmetric precessing + eccentric waveforms are represented losslessly.

---

## Phase 3: Crown-Jewel Capstone — Live Frontier Fully Generic 9D Precessing + Eccentric BBH Inversion
**Goal:** Demonstrate end-to-end closed-loop `Fused (ChannelDIS-GP ⊕ DI-GW-MF-PFN) + AutonomousOED + Exact-Lag Dense Newton-HMC` Bayesian parameter estimation in a **simultaneously precessing + eccentric regime where NO NR surrogate (`NRSur7dq4`) and NO eccentric EOB model (`SEOBNRv5EHM`) exist** — while explicitly accounting for known GW parameter degeneracies (Romero-Shaw et al. 2023; Ramos-Buades et al. 2023; Gamba et al. 2023; Calderón Bustillo et al. 2021).

### Literature Degeneracy Design Rules
1. **Breaking Eccentricity–Precession Mimicry:** Short `1–2`-orbit signals (`D₀ = 8 M`) suffer severe `(e, χ_p)` mimicry. Using **`q = 3.0` at wider initial separation `D₀ = 10.5 M` (`~4–5` eccentric orbits + clear precession wobble)**, observed off-axis (**`ι = 65°`**) across coherent **`H1 + L1 + V1` (`SNR = 30`)** with **all `(2, -2..+2), (3, ±3), (4, ±4)` modes** (capturing precession-induced equatorial symmetry breaking `h_{l,m} ≠ (-1)^l h_{l,-m}^*`), cleanly separates eccentricity from spin precession.
2. **Explicit Identifiability Separation (OPTIMUS Gauss-Newton Spectrum):** At `q = 3`, secondary spin `S₁/S₂ ∝ 1/q² = 1/9` and relative spin azimuths are fundamentally weakly identifiable. Rather than overclaiming 9D point recovery, we explicitly compute the **Gauss-Newton Fisher eigenvalue spectrum** to separate the **identifiable subspace** (`M, q, χ_eff, χ_p, e, cos ι, d_L`) from the **prior-dominated null space** (secondary spin `χ⃗₁`, spin azimuths), demonstrating that `AutonomousOED` concentrates Frontier compute strictly on identifiable directions and recovers unbiased posteriors + calibrated 90% CIs.
3. **Bias Contrast:** Directly show how restricted aligned-eccentric or circular-precessing inversions produce `> 3σ` systematic bias on `tgt_prec_ecc`, whereas joint generic 9D `Fused GP ⊕ DI-PFN + AutonomousOED + Dense GN-HMC` recovers unbiased `(M, q, χ_eff, χ_p, e)`.

- **Held-Out Real Frontier Fine Target (`tgt_prec_ecc`):**
  - `q = 3.0`, wider separation **`D₀ = 10.5 M`** (`~4–5` orbits), primary spin **`|χ₂| = 0.65` tilted at `θ₂ = 70°, φ₂ = 30°`** (`χ_p ≈ 0.61`), secondary spin **`|χ₁| = 0.30` at `θ₁ = 90°, φ₁ = 150°`**, eccentric **`pt_scale = 0.90` (`e ≈ 0.20`)**.
  - **Efficiency bonus:** At `q = 3.0` (`m₁ = 0.25`), `L15_14` coarse (`dx₁/m₁ = 0.0163`, `2N`, `~100 M/hr` → `~15–20 NH`/run) vs `L16_15` fine (`dx₁/m₁ = 0.0081`, `8N`, `~65–80 NH`/run) is `3–4×` faster per $M$ than `q = 12` `L17` while staying well below the `dx₁/m₁ ≤ 0.0203` stability ceiling!
- **Blind Closed-Loop 9D Posterior-Targeted OED Inversion (`~600–900 NH` total, < 6% of remaining budget):**
  1. Inject noisy `H1 + L1 + V1` (`SNR = 30`, `M_det = 80 M☉`, off-axis `ι = 65°`) strain strictly from `tgt_prec_ecc`.
  2. Start from a sparse Round-0 generic 9D coarse+fine seed (`10` coarse + `2` fine across `q ∈ [2.0, 4.5]`, 3D tilted spins, `pt_scale ∈ [0.87, 0.96]`, `~300 NH`).
  3. Run 2 closed-loop waves of **posterior-targeted `AutonomousOED`** (`+6` coarse + `2` fine per wave, `~450 NH` total) focused automatically along the data-informed subspace around the noisy event's 9D posterior.
  4. Run **Exact-Lag Dense Gauss-Newton HMC** on the converged generic 9D multifidelity surrogate to invert `(M, q, χ_eff, χ_p, e, ι, d_L)` and report the full Gauss-Newton identifiability spectrum.

---

## Phase 4: Simulated LISA Massive Black Hole Binary Inference (`0` Extra Frontier NH!)
**Goal:** Leverage exact GR mass-scale invariance (`t ∝ M_tot, f ∝ 1/M_tot`) to reuse our live Frontier **`q = 10..12` eccentric (`tgt_q10_e26`, `tgt_q12_e16`)** and **generic 9D precessing+eccentric (`tgt_prec_ecc`)** `Dendro-GR` waveforms as simulated **LISA Massive Black Hole Binaries** (`M_det ~ 2 × 10⁶ M☉`, `z ~ 1`, `f ∈ [10⁻⁴, 10⁻¹] Hz`, orthogonal `A + E` TDI channels with Robson–Cornish–Liu 2019 LISA PSD, `SNR = 150–300`).
- **Why this directly amplifies the current `q = 6..12` runs:** At LIGO `SNR ~ 25`, the `5%` higher-mode `(4,4)/(2,1)` dissipation of coarse `L17_14` is near the noise floor, whereas at **LISA `SNR ~ 200`**, both coarse-only `Dendro-GR` and `SEOBNRv5EHM` suffer massive **`> 5σ–20σ` systematic biases** — demonstrating why multifidelity direct-NR accuracy + `Dense Newton-HMC` is strictly necessary for LISA MBHB science!
