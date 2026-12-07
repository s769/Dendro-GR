#!/usr/bin/env bash
# Frontier MI250X build environment for Dendro-GR (Route A: SCALE)
# Usage: source ~/Dendro-GR/campaign-notes/env_build_frontier.sh
set -euo pipefail

# Scrub stale ROCm/SCALE paths before loading modules
export PATH="$(echo "${PATH}" | tr ':' '\n' | grep -vE 'scale|/opt/rocm-' | paste -sd: -)"
export LD_LIBRARY_PATH="$(echo "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | grep -vE 'scale|/opt/rocm-' | paste -sd: -)"
export LIBRARY_PATH="$(echo "${LIBRARY_PATH:-}" | tr ':' '\n' | grep -vE 'scale|/opt/rocm-' | paste -sd: -)"
unset CPATH CPLUS_INCLUDE_PATH C_INCLUDE_PATH

module unload darshan-runtime rocm craype-accel-amd-gfx90a 2>/dev/null || true
module load PrgEnv-gnu cmake/3.31.11 gsl/2.8

export SCALE_ROOT="${SCALE_ROOT:-$HOME/scale-1.6.1-Linux}"
export SCALE_LIB="${SCALE_ROOT}/targets/gfx90a/lib"
# shellcheck source=/dev/null
source "${SCALE_ROOT}/bin/scaleenv" gfx90a
unset CPATH CPLUS_INCLUDE_PATH C_INCLUDE_PATH
export LIBRARY_PATH="${SCALE_LIB}:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="${SCALE_LIB}:${LD_LIBRARY_PATH:-}"

export CC=cc CXX=CC FC=ftn
export CUDACXX="${SCALE_ROOT}/targets/gfx90a/bin/nvcc"
export CUDAHOSTCXX="$(command -v g++)"
export GSL_ROOT_DIR="${GSL_ROOT_DIR:-$(pkg-config --variable=prefix gsl)}"

export DENDRO_ROOT="${DENDRO_ROOT:-$HOME/Dendro-GR}"
export DENDRO_DENDROLIB="${DENDRO_DENDROLIB:-$HOME/dendrolib}"
export DENDRO_BUILD="${DENDRO_BUILD:-$HOME/Dendro-GR-build}"
export DENDRO_RUNS="${DENDRO_RUNS:-/lustre/orion/geo165/proj-shared/srvenkat/Dendro-GR-runs}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export DENDRO_CUDA_AWARE_MPI="${DENDRO_CUDA_AWARE_MPI:-OFF}"

MPI_INC="$(CC --cray-print-opts=cflags 2>/dev/null | tr ' ' '\n' | awk '/^-I.*mpich/{sub(/^-I/,""); print; exit}')"
LIBSCI_LIB="${CRAY_LIBSCI_PREFIX_DIR}/GNU/12/x86_64/lib/libsci_gnu.so"
if [[ ! -f "$LIBSCI_LIB" ]]; then
  LIBSCI_LIB="$(find "${CRAY_LIBSCI_PREFIX_DIR}" -name 'libsci_gnu.so' 2>/dev/null | head -n 1)"
fi

dendro_cmake() {
  mkdir -p "$DENDRO_BUILD"
  # Login-node proxy for CMake FetchContent (toml11, spdlog); unset socks all_proxy
  env -u all_proxy \
    http_proxy="${http_proxy:-http://proxy.ccs.ornl.gov:3128/}" \
    https_proxy="${https_proxy:-http://proxy.ccs.ornl.gov:3128/}" \
    cmake -S "$DENDRO_ROOT" -B "$DENDRO_BUILD" \
      -DCMAKE_BUILD_TYPE=Release \
      -DWITH_CUDA=ON \
      -DMPIX_CUDA_AWARE_SUPPORT="${DENDRO_CUDA_AWARE_MPI}" \
      -DCMAKE_CUDA_COMPILER="${CUDACXX}" \
      -DCMAKE_CUDA_HOST_COMPILER="${CUDAHOSTCXX}" \
      -DCMAKE_CUDA_ARCHITECTURES="${CUDAARCHS:-86}" \
      -DCUDAToolkit_ROOT="${SCALE_ROOT}/targets/gfx90a" \
      -DDENDRO_dendrolib_DIR="${DENDRO_DENDROLIB}" \
      -DCPU_ARCH=znver3 \
      -DGSL_ROOT_DIR="${GSL_ROOT_DIR}" \
      -DCMAKE_PREFIX_PATH="${GSL_ROOT_DIR}" \
      -DBLAS_LIBRARIES="${LIBSCI_LIB}" \
      -DLAPACK_LIBRARIES="${LIBSCI_LIB}" \
      -DCMAKE_CUDA_FLAGS="-I${MPI_INC}" \
      -DCMAKE_EXE_LINKER_FLAGS="-L${SCALE_LIB} -Wl,-rpath,${SCALE_LIB} -lomp"
}

dendro_build_gate_p() {
  cmake --build "$DENDRO_BUILD" -j"${DENDRO_BUILD_JOBS:-16}" --target \
    bssnTaylorRef bssnTaylorEnforce bssnTaylorStep tpTangent tpPointTest bssnTaylorPsi4 \
    rhscpu_test rhsgpu_test bssnSolverCUDA
}

echo "DENDRO_ROOT=$DENDRO_ROOT"
echo "DENDRO_DENDROLIB=$DENDRO_DENDROLIB"
echo "DENDRO_BUILD=$DENDRO_BUILD"
echo "DENDRO_RUNS=$DENDRO_RUNS"
echo "nvcc=$CUDACXX  CXX=$CXX  CUDAHOSTCXX=$CUDAHOSTCXX"
echo "GSL_ROOT_DIR=$GSL_ROOT_DIR  LIBSCI_LIB=$LIBSCI_LIB  MPI_INC=$MPI_INC"
echo "Helpers: dendro_cmake   dendro_build_gate_p"
