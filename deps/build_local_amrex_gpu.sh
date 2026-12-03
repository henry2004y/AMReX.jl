#!/usr/bin/env bash
set -euo pipefail

# Build and install a CUDA-enabled AMReX library prefix for AMReX.jl
# Usage:
#   ./deps/build_local_amrex_gpu.sh --src /path/to/amrex --prefix $HOME/.local/amrex-cuda [options]

AMREX_SRC=""
INSTALL_PREFIX=""
CUDA_ARCH=""
JOBS=4
WITH_MPI="yes"
PRECISION="double"
PARTICLE_PRECISION=""
NVCC_CCBIN="${NVCC_CCBIN:-}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --src) AMREX_SRC="$2"; shift 2 ;;
        --prefix) INSTALL_PREFIX="$2"; shift 2 ;;
        --cuda-arch) CUDA_ARCH="$2"; shift 2 ;;
        --jobs) JOBS="$2"; shift 2 ;;
        --mpi) WITH_MPI="$2"; shift 2 ;;
        --precision) PRECISION="$2"; shift 2 ;;
        --particle-precision) PARTICLE_PRECISION="$2"; shift 2 ;;
        --ccbin) NVCC_CCBIN="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 --src <amrex_src> --prefix <install_prefix> [--cuda-arch <NN>] [--jobs 4] [--mpi yes|no] [--precision double|single] [--particle-precision double|single] [--ccbin <host_cxx>]"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
done

if [[ -z "$AMREX_SRC" || -z "$INSTALL_PREFIX" ]]; then
    echo "ERROR: Both --src and --prefix are required." >&2
    exit 1
fi

if [[ ! -d "$AMREX_SRC" ]]; then
    echo "ERROR: AMReX source directory does not exist: $AMREX_SRC" >&2
    exit 1
fi

if [[ -z "$PARTICLE_PRECISION" ]]; then
    PARTICLE_PRECISION="$PRECISION"
fi

if [[ -z "$CUDA_ARCH" ]]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
        CUDA_ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '.[:space:]')
    else
        CUDA_ARCH="80"
    fi
fi

SINGLE_PREC_FLAG=""
if [[ "$PRECISION" == "single" ]]; then
    SINGLE_PREC_FLAG="--single-precision=yes"
else
    SINGLE_PREC_FLAG="--single-precision=no"
fi
if [[ "$PARTICLE_PRECISION" == "single" ]]; then
    SINGLE_PREC_FLAG="$SINGLE_PREC_FLAG --single-precision-particles=yes"
else
    SINGLE_PREC_FLAG="$SINGLE_PREC_FLAG --single-precision-particles=no"
fi

BUILD_TMP=$(mktemp -d)
trap 'rm -rf "$BUILD_TMP"' EXIT

echo "Building CUDA-enabled AMReX in $BUILD_TMP"
echo "  Source:             $AMREX_SRC"
echo "  Prefix:             $INSTALL_PREFIX"
echo "  CUDA arch:          sm_${CUDA_ARCH}"
echo "  MPI:                $WITH_MPI"
echo "  Precision:          $PRECISION"
echo "  Particle precision: $PARTICLE_PRECISION"
echo "  Jobs:               $JOBS"

mkdir -p "$BUILD_TMP"
for item in Src Tools configure GNUmakefile.in LICENSE README.md CHANGES.md; do
    if [[ -e "$AMREX_SRC/$item" ]]; then
        cp -a "$AMREX_SRC/$item" "$BUILD_TMP/"
    fi
done
cd "$BUILD_TMP"

EXTRA_ARGS=()
if [[ -n "$NVCC_CCBIN" ]]; then
    EXTRA_ARGS+=("NVCC_CCBIN=$NVCC_CCBIN")
fi

./configure \
    --prefix="$INSTALL_PREFIX" \
    --dim=3 \
    --with-fortran=no \
    --enable-fortran-api=no \
    --with-cuda=yes \
    --cuda-arch="$CUDA_ARCH" \
    --with-omp=no \
    --with-mpi="$WITH_MPI" \
    --enable-particle=yes \
    --enable-linear-solver=yes \
    --enable-pic=yes \
    $SINGLE_PREC_FLAG

make -j"$JOBS" "${EXTRA_ARGS[@]}"
make install

echo ""
echo "AMReX CUDA prefix installed to: $INSTALL_PREFIX"
echo "Configure AMReX.jl in Julia with:"
echo "  julia --project -e 'using AMReX; AMReX.set_amrex_prefix!(\"$INSTALL_PREFIX\")'"
