# Prompt for the Frontier agent: port Dendro-GR to AMD GPUs, then resolution-corrected NR inference

You are taking over a project that so far ran on TACC Horizon (NVIDIA GB200). Your machine is OLCF Frontier
(AMD MI250X). Nothing is set up on Frontier yet. Work in the order below and stop at each gate.

The owner is away for long stretches. Make your own decisions inside the rules in "Rules", and write down
every decision and number in `campaign-notes/STATE_<date>.md`.

## 0. Vocabulary used in the notes

- **Dendro-GR**: octree-AMR BSSN moving-puncture code (6th-order stencils, RK4, wavelet refinement).
- **cap N**: maximum octree depth `BSSN_MAXDEPTH` (and the per-black-hole maximum levels). Finest spacing is
  800/2^N/6 on the +-400 domain. Cap 15 is the Dendro paper's q=1 production level.
- **Frozen-mesh replay**: a fiducial run records its sequence of meshes; other ensemble members are
  re-run on exactly that sequence. On a frozen mesh the discrete solution is a smooth function of the
  physical parameters (no remeshing decisions change).
- **Jet / Taylor mode**: forward-mode differentiation of the discrete solver. `Tay<K>` carries K
  parameter-derivative coefficients through the generated BSSN algebra.
- **Clock model**: the finding in section 3.

## 1. Get the code (exact versions)

```
git clone -b horizon/gb200-campaign https://github.com/s769/Dendro-GR.git
```

- Use the tip of `horizon/gb200-campaign` (commit `11514af` or later). Create `frontier/port` from it.
- Remotes: push ONLY to `origin` (s769/Dendro-GR). Never push to paralab/Dendro-GR.
- The mesh library is a separate repo with local patches. A clean checkout plus the patches was verified
  on 2026-12-05 to reproduce the Horizon working tree byte for byte:

```
git clone https://github.com/paralab/Dendro-5.01 dendrolib
cd dendrolib && git checkout 326ffc3a580d303a0b668a11060d18191daccdea
for p in current_local_full pinned_pool igt_omp zip_grid_over65535 index64; do
  git apply ../Dendro-GR/patches/dendrolib/$p.patch; done
```

  Configure Dendro-GR with `-DDENDRO_dendrolib_DIR=<that checkout>`.
- Other dependencies: MPI, OpenMP, GSL, BLAS/LAPACK, toml11 (fetched by CMake at configure time, so
  configure on a login node). No cuBLAS, cuSPARSE, Thrust or other CUDA libraries are used.
- The Horizon build recipe is `campaign-notes/env_build_horizon.sh` (CMake flags: `WITH_CUDA=ON`,
  `MPIX_CUDA_AWARE_SUPPORT=ON`, Release). Write `env_build_frontier.sh` as its counterpart.
- Read first: `campaign-notes/STATE_2026-11-11.md` (start with the CORRECTION block at the top),
  `RESOLUTION_STUDY.md`, `B4_DESIGN.md`, `TIER1_MESH_REPLAY.md`, `TIER2_SCALE.md`, `BBH_TIME_ESTIMATE.md`,
  `patches/dendrolib/README.md`.

## 2. Port to Frontier

### 2.1 Route A: SCALE (try first)
- Download the latest SCALE tarball on a login node (compute nodes have no internet) and read its docs.
  The docs list MI210/MI250/MI250X under target `gfx90a`; confirm this for the version you install.
- Build the CUDA sources unchanged with SCALE's `nvcc`.
- **Warp size.** AMD wavefronts can be 64 wide. The one hard-coded warp-32 site I know of is the
  minimum reduction in `BSSN_GR/cuda/include/bssn_kernels.cuh` lines ~340-352 (`threadIdx.x >> 5`,
  `smin[32]`, `__shfl_down_sync(0xffffffff, ...)`). Search the patched dendrolib `GPU/` directory for
  others. Follow the SCALE warp-size guide; prefer rewriting such sites to be width-agnostic over
  relying on emulation. Verify each against a CPU reduction.
- CUDA runtime features in use that need checking under SCALE: streams and events, `cudaMallocHost`
  (pinned pool), `cudaFuncSetAttribute` (dynamic shared memory size), `cudaFuncSetCacheConfig`,
  `cudaDeviceSetSharedMemConfig`, `__launch_bounds__`.

### 2.2 Route B: hipify on the fly (fallback)
- If SCALE costs more than about two working days of unresolved trouble, switch to the method used in
  `github.com/s769/FFTMatvec` (already on Frontier and tested there). Copy its CMake pattern.

### 2.3 MPI
- Start with one rank per GPU device and `MPIX_CUDA_AWARE_SUPPORT=OFF`. The Horizon ensemble work ran
  one rank per GPU, so this is enough for everything through section 4.
- Then enable GPU-aware Cray MPICH. Take module sets, link flags, `srun` binding and environment
  variables from the working examples in the `AutonomousInversion` and `FFTMatvec` repos on Frontier
  (locate them; ask the owner for paths and the project/account ID if you cannot find them).
  The OLCF guide's recipe is the `craype-accel-amd-gfx90a` and `rocm` modules plus
  `MPICH_GPU_SUPPORT_ENABLED=1`; verify it against the current Frontier User Guide.
- Unknown and must be tested before any multi-rank run: whether Cray MPICH recognises device
  pointers allocated through SCALE's runtime. Test with a two-rank device-buffer ping-pong.
- Memory: each MI250X device has much less memory than a GB200 GPU. My estimate for one unzipped,
  padded state copy is 27.9 GB at cap 14 and 36.6 GB at cap 15 (from element counts, not measured).
  Measure the real footprint early. If cap 15 does not fit one device, multi-rank runs move onto the
  critical path.

### 2.4 Port acceptance (Gate P)
1. CPU oracles build and pass on Frontier CPUs: `bssnTaylorRef`, `bssnTaylorEnforce`, `bssnTaylorStep`,
   `tpTangent`, `tpPointTest`, `bssnTaylorPsi4` (scripts `campaign-notes/run_b2_*.sh` show usage).
2. GPU RHS matches the CPU RHS to roundoff (`rhsgpu_test`).
3. A q=1 cap-13 run with the shipped parameter file reproduces the Horizon psi4 modes
   (`campaign-notes/data/q1_p13L_T260.tar.xz`) to a stated tolerance. Expect roundoff-level
   differences that grow with time, not bitwise equality; report the growth.
4. Timings: seconds per RK step and per RHS call for a few steps at caps 13/14/15, single device, then
   2/4/8 devices of one node. Do NOT run full simulations for timing. Horizon reference (one GB200
   GPU, measured, q=1, T=110): 784 s / 1863 s / 8606 s at caps 13 / 14 / 15.

## 3. The research idea: resolution-corrected NR inference

### 3.1 Goal
Bayesian inference of binary-black-hole parameters as close as possible to what full-resolution NR
would give, at high mass ratio first, later precessing spins and eccentricity, without relying on
approximant waveform families as the model. Approximants are allowed only as injection generators
and for test harnesses.

### 3.2 Finding that motivates it (measured on Horizon, 2026-12-05)
An under-resolved run is close to the right physics on a wrong clock. Let the fine run at retarded
time u be in the state the coarse run reaches at tau(u): same frequency and amplitude, phase by
integrating. With tau a low-degree polynomial:

| coarse -> fine | window u | raw mismatch | 2-parameter clock | 4-parameter clock |
|---|---|---|---|---|
| cap 13 -> 15 | [60,135] | 3.7e-1 | 7.8e-4 | 1.5e-4 |
| cap 14 -> 15 | [60,135] | 5.1e-5 | 3.1e-7 | 5.0e-8 |
| cap 13 -> 15 | [60,170], includes merger | 1.5e-2 | 1.3e-2 | 5.7e-4 (1.9e-4 with 5) |

- A clock fitted on the (2,2) mode alone, applied unchanged to other modes (cap 13 -> 15):
  (4,4) goes from 4.8e-1 to 1.8e-3, (3,2) from 5.3e-1 to 3.2e-3. For cap 14 -> 15, (4,4) goes from
  1.4e-4 to 1.2e-6.
- Clock rate dtau/du is 0.655 for cap 13 -> 15 and 0.998 for cap 14 -> 15. That is a factor ~170 per
  level, not a power law, so classical Richardson extrapolation does not apply at cap 13.
- Scope of this evidence: q=1 only, nonspinning, psi4 (not strain), r=50 shell, flat PSD, about six
  GW cycles, and the 22 fit is in-sample. Cap 12 is outside the regime (the holes merge unphysically).
- Reproduce: `campaign-notes/analyze_clock.py`, `analyze_clock_modes.py` on the shipped data
  (`campaign-notes/data/`; edit the data root `R` in `analyze_mismatch.py`).

### 3.3 Other assets you inherit
- Forward-mode derivatives of the discrete solver, verified on CPU component by component: RHS,
  RK4 with boundaries and constraint enforcement, TwoPunctures initial data (implicit-function tangent),
  the map to BSSN variables, psi4 extraction. Remainder slopes 1/2/3/4. NOT done: GPU jet kernels,
  whole-run tangent tests, TwoPunctures orders 2 and 3, the map from physical parameters
  (q, spins, eccentricity) to TwoPunctures inputs.
- GPU cost of the generated pointwise algebra in jet form (measured, one GB200, monolithic kernel that
  spills registers): 3.3-3.9x (K=1), 6.6-7.5x (K=2), 9.9-10.9x (K=3) of K=0. Whole-step cost unmeasured.
- Finite differences on a replayed frozen mesh work today (plateau 6e-7 to 6e-4 at cap 13, but that test
  was in the early window only).
- Accuracy facts for q=1 (SNR-30 threshold 5.6e-4 is an assumption): cap 14 vs 15 mismatch 2.6e-4
  (strain, r=50, u in [60,170]); extrapolation in 1/r with areal radius and tortoise time is required
  (unextrapolated r=100 differs by 7e-4; extrapolation uncertainty 2.4e-5).

### 3.4 Method
1. **Coarse NR is the low-fidelity model.** It already contains higher modes, precession and
   eccentricity at the target parameters, which approximants do not at high q. Run coarse ensembles
   on a frozen mesh so the waveform is smooth in the parameters.
2. **A few fine runs calibrate the correction, not the waveform.** The correction is the clock tau(u)
   plus a small per-mode amplitude and phase residual: a handful of smooth functions per run.
3. **Derivatives.** Each coarse run also returns parameter derivatives of the modes in log-amplitude
   and phase. Use tangents where GPU kernels exist, otherwise central differences on the frozen mesh;
   tag every derivative label with its source. A local second-order Taylor model around the posterior
   mode, with a third-order term along a few directions as error estimator, is the event-targeted
   model.
4. **Learned correction operator (the transformer).** Input tokens: per-mode coarse waveform patches
   (log-amplitude, phase, frequency), the difference between two coarse levels, run diagnostics
   (puncture tracks, constraint norms, spacing over each hole's mass), and the parameters. Context:
   the fine anchors run so far, with their fitted clocks and residuals. Output: the clock and residuals
   at a new parameter point, with uncertainty. Train it on resolution ladders generated by Dendro where
   fine runs are cheap (q <= 4), and on public multi-resolution NR data if available (check whether
   the SXS catalog's multiple resolution levels per simulation are usable). Train with derivative
   (Sobolev) losses where derivative labels exist.
5. **Inference.** PSD-weighted network likelihood, marginalised analytically over phase, time and
   distance. Propagate the correction's uncertainty into the posterior. Choose the next run (parameters,
   level, derivative directions) by expected reduction in posterior error per GPU-hour.
6. **No in-the-loop learned physics for now.** A network that replaces fine-scale dynamics inside the
   evolution feeds its own errors back. The clock correction is applied after the run and cannot
   compound. Revisit only if section 4 shows the clock error has a local, identifiable cause.

### 3.5 Baselines the transformer must beat at equal budget
- Constant-rate clock; polynomial clock with coefficients interpolated by a GP in the parameters.
- Classical Richardson extrapolation from two or three levels.
- Fine runs only, interpolated directly (no coarse model).
- GP on values only versus GP with derivative labels.
Drop the transformer if it does not beat the GP on clock coefficients.

## 4. Staged plan and gates

**Stage 1 (no new GPU time).** Re-run the clock analysis on the shipped data in strain with a detector
PSD and with 1/r extrapolation. Test whether the 13->14 clock predicts the 14->15 clock. Search the
literature for prior work on learned resolution correction of NR waveforms and on parameter
derivatives of NR codes; report what exists.

**Stage 2 (small runs, after Gate P).** Resolution ladders (three levels) at about ten parameter points:
q in [1,4], then one aligned spin. Use short runs sized by the timing in Gate P.
- Gate H1: held-out parameter points, clock-corrected coarse versus fine, mismatch below 5.6e-4 for
  all modes that matter. Record where it fails (which level, which spacing over small-hole mass).
- Gate H2: clock coefficients vary smoothly with parameters; a GP with <= 4 fine anchors predicts them
  at held-out points within its stated uncertainty.
- Gate H3: derivatives of the corrected coarse waveform agree with fine-run derivatives.
- Open question to answer: does one clock suffice with spin, and what replaces it for eccentric
  orbits (two orbital phases)?

**Stage 3.** Proxy inference benchmark: 1-D in q at fixed chirp mass, then q plus two aligned spins.
Injection from the fine level; compare posteriors from coarse only, corrected coarse (GP), corrected
coarse (transformer), and fine-only interpolation, at budgets of 0, 2, 4, 8 fine runs. Score by
posterior divergence, standardised bias and calibration of the predicted uncertainty. Fix the
accuracy threshold before looking at held-out cases.

**Stage 4.** High mass ratio. The Dendro paper used levels 16/15 at q=2, 16/14 at q=4, 18/14 at q=8,
19/14 at q=16. Measure per-step cost at q=4 and q=8 from a few steps, estimate full-run cost, and
propose ONE first production simulation with its cost and the question it settles. Then audit the
public Dendro q=12 and q=24 data (zenodo record 24169963, not yet examined) as independent tests.

**Stage 5.** Precessing spins, then eccentricity. Finish GPU jet kernels only if Stage 2 shows
derivative labels reduce the number of fine runs; the measured spills mean the monolithic kernel must
be split into stages first (`B4_DESIGN.md`).

## 5. Rules

- No speedup that costs scientific accuracy. FP64 state only.
- Tag every number with window, resolution, extraction radius, mode, PSD, and measured vs estimated.
- Large outputs on Orion scratch, not in home or the repo. Keep small reference waveforms in the repo.
- 64-bit indices where element or point counts can exceed 2^31 (see `index64.patch`).
- Estimate cost before any production campaign. Ask the owner before a single run above about
  50 GPU-hours or a campaign above about 500.
- Stop and report if: tangents show unexplained growth; a floor or clamp is active where it affects
  the waveform; Frontier and Horizon results differ beyond roundoff growth; a gate fails.
- Commit trailers and remotes as the repo history shows. Never push to `upstream`.
