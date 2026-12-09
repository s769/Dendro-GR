# Upstream PR-Ready Multi-GPU Bug Fixes (Frontier Campaign 2026-12-08)

Three critical multi-GPU correctness bugs were discovered, root-caused, and verified fixed across 32 MI250X GCDs (`0 / 13,000+` remesh anomalies, exact element-count match across multi-rank replay).

## PR 1 — `dendrolib` (NVIDIA & AMD)
- **Patch:** `patches/dendrolib/fix_hanging_info_and_waitall.patch` (full Frontier HIP + fix bundle in `patches/dendrolib/frontier_hip_and_hanging_info.patch`)
- **Bugs fixed:**
  1. **Uninitialized & leaked `hanging_info` (`GPU/src/mesh_gpu.cu`):** `GPUDevice::host_malloc<HangingInfo>` returns recycled unzeroed pinned-pool memory while the hanging-element bitmask loop uses `|=`, corrupting up to 99.8% of elements on remesh and leaking pinned host memory on every remesh. Fix: value-initialize `hanging_info[ele] = HangingInfo()` before the loop and call `GPUDevice::host_free<HangingInfo>(hanging_info)` after `device_synchronize()`.
  2. **Coupled send/recv `MPI_Waitall` (`GPU/include/mesh_gpu.cuh`):** In `read_from_ghost_dg_end` and `read_from_ghost_cg_end`, `MPI_Waitall` on `m_send_req` was nested inside `if (recvBSz)`. Fix: wait on `m_send_req` under `if (sendBSz)` independently of `recvBSz`.

## PR 2 — `Dendro-GR` (`DENDRO_MESH_REPLAY` multi-rank correctness)
- **Commits on `origin/frontier/port`:**
  - `a263291` (`BSSN_GR/cuda/src/meshReplay.cpp`): `setMeshRefinementFlags()` returns per-rank `isMeshChangeLocal`, which is legitimately `false` on ranks whose local elements all have `OCT_NO_CHANGE`; replace local bool check with explicit global size reduction (`MPI_Allreduce`).
  - `63ead1e` (`BSSN_GR/cuda/src/bssnCtxGPU.cu`): `replay_mode` skips `is_remesh()`, leaving host `CPU_EV` ghost nodes stale before `DVec::grid_transfer`, causing instant `NaN` on the first topology-changing replay remesh. Fix: refresh `CPU_EV` ghost nodes via `readFromGhostBegin/End` inside `BSSNCtxGPU::grid_transfer` when `npes > 1`.
- **Verification:** `job 6118922` on 32 MI250X GCDs (`q=2.02` replaying `q=2.00` mesh at `L15_14`), `REPLAY2 rc=0`, exact element-count match across all 14 remeshes, clean central FDs in Gate H3.

## PR 3 — `Dendro-GR` (Frontier Native HIP + GPU-Aware Cray MPICH Support)
- **Branch:** `origin/frontier/port` (pushed `2026-12-08`, ready for PR against `horizon/gb200-campaign` or `main`).
- Includes `WITH_HIP` on-the-fly hipify CMake support (`patches/dendrolib/frontier_hip_support.patch`), `env_build_frontier_hip.sh`, and default Cray MPICH GPU-aware IPC settings (`MPICH_GPU_SUPPORT_ENABLED=1`; warning: do NOT cap `MPICH_GPU_IPC_CACHE_MAX_SIZE=5`, which deadlocks `gtlt_hsa_query_request` on 8-GCD nodes).
