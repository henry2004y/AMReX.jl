# GPU & Custom AMReX Builds

By default, `AMReX.jl` loads prebuilt binaries from [`jlamrex_jll`](https://github.com/henry2004y/jlamrex) and [`AMReX_jll`](https://github.com/JuliaBinaryWrappers/AMReX_jll.jl), which provide CPU + MPI artifacts across Linux and macOS as well as CUDA 13.2 artifacts on `x86_64-linux-gnu` (`sm_80`/`90`/`100` + `sm_80` PTX).

## Using a Custom or Cluster-Built AMReX

On HPC clusters or systems that need a specific GPU architecture, HIP/SYCL backend, or GPU-aware system MPI, build AMReX and the standalone [`jlamrex`](https://github.com/henry2004y/jlamrex) wrapper with CMake and point `AMReX.jl` at the resulting shared library via `Preferences.jl` (`AMReX.jl` itself never invokes a compiler).

### 1. Build AMReX (example: CUDA)

You can configure and install AMReX with CMake (or use the helper script `deps/build_local_amrex_gpu.sh`):

```bash
cmake -S /path/to/amrex -B /tmp/amrex-build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=/opt/amrex-cuda \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DAMReX_SPACEDIM=3 \
  -DAMReX_GPU_BACKEND=CUDA \
  -DAMReX_CUDA_ARCH=8.0 \
  -DAMReX_PARTICLES=ON \
  -DAMReX_LINEAR_SOLVERS=ON
cmake --build /tmp/amrex-build --parallel
cmake --install /tmp/amrex-build
```

### 2. Build `jlamrex` against your AMReX installation

```bash
git clone https://github.com/henry2004y/jlamrex.git
JLCXX_PREFIX=$(julia -e 'using CxxWrap; print(CxxWrap.prefix_path())')

cmake -S jlamrex -B jlamrex/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=/opt/jlamrex-cuda \
  -DCMAKE_PREFIX_PATH="/opt/amrex-cuda;${JLCXX_PREFIX}"
cmake --build jlamrex/build --parallel
cmake --install jlamrex/build
```

### 3. Point `AMReX.jl` at the prebuilt shared library

```julia
using AMReX

AMReX.set_shim_library!("/opt/jlamrex-cuda/lib/libjlamrex.so")
```

This writes `custom_shim_lib` into `LocalPreferences.toml` in your active Julia environment. Restart Julia for the change to take effect. (During local C++ development, you can also override `jlamrex_jll` directly via `libjlamrex_path` in `LocalPreferences.toml`.)

To revert to the default `jlamrex_jll` artifact at any time:

```julia
AMReX.set_shim_library!(nothing)
```
