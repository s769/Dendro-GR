#!/usr/bin/env bash
# Frontier MI250X native HIP build environment for Dendro-GR (Route B: hipify-on-the-fly + GPU-aware Cray MPICH)
# Usage: source ~/Dendro-GR/campaign-notes/env_build_frontier_hip.sh
set -euo pipefail

# Scrub SCALE and stray ROCm paths before loading modules
export PATH="$(echo "${PATH}" | tr ':' '\n' | grep -vE 'scale|/opt/rocm-' | paste -sd: -)"
export LD_LIBRARY_PATH="$(echo "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | grep -vE 'scale|/opt/rocm-' | paste -sd: -)"
export LIBRARY_PATH="$(echo "${LIBRARY_PATH:-}" | tr ':' '\n' | grep -vE 'scale|/opt/rocm-' | paste -sd: -)"
unset CPATH CPLUS_INCLUDE_PATH C_INCLUDE_PATH

export ROCM_VER="${ROCM_VER:-7.2.0}"
export AMD_VER="${AMD_VER:-7.2.0}"
export ROCM_PATH="/opt/rocm-${ROCM_VER}"

module unload darshan-runtime 2>/dev/null || true
module load PrgEnv-amd "amd/${AMD_VER}" "rocm/${ROCM_VER}" craype-accel-amd-gfx90a cmake/3.31.11 gsl/2.8

export PATH="${ROCM_PATH}/bin:${ROCM_PATH}/llvm/bin:${PATH}"
# Append /opt/rocm-7.0.2/lib/llvm/lib for libflang/libpgmath required by cray-libsci (amd/7.0)
export LD_LIBRARY_PATH="${ROCM_PATH}/lib:${ROCM_PATH}/lib/llvm/lib:${ROCM_PATH}/llvm/lib:${CRAY_LD_LIBRARY_PATH:-}:${LD_LIBRARY_PATH:-}:/opt/rocm-7.0.2/lib/llvm/lib"
export LIBRARY_PATH="/opt/xpmem/lib64:${LIBRARY_PATH:-}"

export CC=cc CXX=CC
if [[ -x /opt/cray/pe/gcc-native/14/bin/gfortran ]]; then
  export FC=/opt/cray/pe/gcc-native/14/bin/gfortran
else
  export FC="$(command -v gfortran)"
fi
export HIPCXX="${ROCM_PATH}/llvm/bin/clang++"
export GSL_ROOT_DIR="${GSL_ROOT_DIR:-$(pkg-config --variable=prefix gsl)}"

export DENDRO_ROOT="${DENDRO_ROOT:-$HOME/Dendro-GR}"
export DENDRO_DENDROLIB="${DENDRO_DENDROLIB:-$HOME/dendrolib}"
export DENDRO_BUILD="${DENDRO_BUILD:-$HOME/Dendro-GR-build-hip}"
export DENDRO_RUNS="${DENDRO_RUNS:-/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export DENDRO_CUDA_AWARE_MPI="${DENDRO_CUDA_AWARE_MPI:-ON}"
export MPICH_GPU_SUPPORT_ENABLED="${MPICH_GPU_SUPPORT_ENABLED:-1}"

MPI_INC="$(CC --cray-print-opts=cflags 2>/dev/null | tr ' ' '\n' | awk '/^-I.*mpich/{sub(/^-I/,""); print; exit}')"
LIBSCI_LIB="${CRAY_LIBSCI_PREFIX_DIR}/AMD/7.0/x86_64/lib/libsci_amd.so"
if [[ ! -f "$LIBSCI_LIB" ]]; then
  LIBSCI_LIB="$(find "${CRAY_LIBSCI_PREFIX_DIR}" -name 'libsci_amd.so' 2>/dev/null | head -n 1)"
fi

dendro_cmake_hip() {
  mkdir -p "$DENDRO_BUILD"
  local extra_fc=()
  if [[ -d "$HOME/Dendro-GR-build/_deps/toml11-src" ]]; then
    extra_fc+=(-DFETCHCONTENT_SOURCE_DIR_TOML11="$HOME/Dendro-GR-build/_deps/toml11-src")
  fi
  if [[ -d "$HOME/Dendro-GR-build/_deps/spdlog-src" ]]; then
    extra_fc+=(-DFETCHCONTENT_SOURCE_DIR_SPDLOG="$HOME/Dendro-GR-build/_deps/spdlog-src")
  fi
  env -u all_proxy \
    http_proxy="${http_proxy:-http://proxy.ccs.ornl.gov:3128/}" \
    https_proxy="${https_proxy:-http://proxy.ccs.ornl.gov:3128/}" \
    cmake -S "$DENDRO_ROOT" -B "$DENDRO_BUILD" \
      -DCMAKE_BUILD_TYPE=Release \
      -DWITH_CUDA=OFF \
      -DWITH_HIP=ON \
      -DMPIX_CUDA_AWARE_SUPPORT="${DENDRO_CUDA_AWARE_MPI}" \
      -DCMAKE_HIP_COMPILER="${HIPCXX}" \
      -DCMAKE_HIP_ARCHITECTURES=gfx90a \
      -DCMAKE_AR="${ROCM_PATH}/llvm/bin/llvm-ar" \
      -DCMAKE_RANLIB="${ROCM_PATH}/llvm/bin/llvm-ranlib" \
      -DDENDRO_dendrolib_DIR="${DENDRO_DENDROLIB}" \
      -DCPU_ARCH=znver3 \
      -DGSL_ROOT_DIR="${GSL_ROOT_DIR}" \
      -DCMAKE_PREFIX_PATH="${GSL_ROOT_DIR};${ROCM_PATH}" \
      -DBLAS_LIBRARIES="${LIBSCI_LIB}" \
      -DLAPACK_LIBRARIES="${LIBSCI_LIB}" \
      -DOpenMP_C_LIB_NAMES=omp \
      -DOpenMP_CXX_LIB_NAMES=omp \
      -DOpenMP_omp_LIBRARY="${ROCM_PATH}/lib/llvm/lib/libomp.so" \
      -DCMAKE_HIP_FLAGS="-I${MPI_INC} -D__HIP_PLATFORM_AMD__ -fgpu-rdc -fopenmp" \
      "${extra_fc[@]}"
}

dendro_build_hip() {
  cmake --build "$DENDRO_BUILD" -j"${DENDRO_BUILD_JOBS:-16}" --target \
    bssnTaylorRef bssnTaylorEnforce bssnTaylorStep \
    tpTangent tpPointTest bssnTaylorPsi4 \
    tpid rhsgpu_test bssnSolverCUDA
}

echo "DENDRO_ROOT=$DENDRO_ROOT"
echo "DENDRO_BUILD=$DENDRO_BUILD (HIP, GPU-aware MPI=${DENDRO_CUDA_AWARE_MPI})"
echo "hipcc=$HIPCXX  CXX=$CXX  ROCM_PATH=$ROCM_PATH"
echo "GSL_ROOT_DIR=$GSL_ROOT_DIR  LIBSCI_LIB=$LIBSCI_LIB  MPI_INC=$MPI_INC"
echo "Helpers: dendro_cmake_hip   dendro_build_hip"
