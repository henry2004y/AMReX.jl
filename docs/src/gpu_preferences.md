# GPU & Custom AMReX Builds

By default, `AMReX.jl` loads prebuilt `libjlamrex` binaries from `jlamrex_jll` (linked against `AMReX_jll` with MPI + HDF5).

## Prebuilt CUDA 13.2 vs. CPU Artifact Selection

On supported `x86_64-linux-gnu` systems with an NVIDIA GPU driver compatible with CUDA 13.2, `jlamrex_jll` automatically selects the prebuilt CUDA 13.2 artifact via `CUDA_Runtime_jll` platform augmentation (`is_gpu_build() == true`). Elsewhere, it selects the CPU + OpenMP + MPI build (`is_gpu_build() == false`).

To force the CPU build on a machine that has an NVIDIA GPU, ensure `CUDA_Runtime_jll` is in your active environment's `Project.toml` and configure it via `Preferences.jl`:

```julia
using Pkg
Pkg.add(["Preferences", "CUDA_Runtime_jll"])

using Preferences, CUDA_Runtime_jll
set_preferences!(CUDA_Runtime_jll, "version" => "none")
```

Clear the preference (or remove the `[CUDA_Runtime_jll]` block from `LocalPreferences.toml`) and restart Julia to restore automatic GPU selection.

## Switching to a Custom `jlamrex` / AMReX Build

If you need a custom AMReX configuration (for example, a specific CUDA architecture, single-precision `Float32` `Real`/`ParticleReal`, HIP/SYCL, or a system OpenMPI / Cray MPICH installation), build [`jlamrex`](https://github.com/henry2004y/jlamrex) manually with CMake against your local AMReX installation and point `AMReX.jl` at the resulting `libjlamrex` shared library via `Preferences.jl`:

```julia
using AMReX

# Point to a manually built libjlamrex shared library (writes LocalPreferences.toml; never invokes a compiler):
AMReX.set_jlamrex_lib!("/opt/jlamrex/lib/libjlamrex.so")
```

Alternatively, you can override the JLL artifact path directly in `LocalPreferences.toml`:

```toml
[jlamrex_jll]
libjlamrex_path = "/opt/jlamrex/lib/libjlamrex.so"
```

To revert to the default `jlamrex_jll` artifact at any time (and restart Julia):

```julia
AMReX.set_jlamrex_lib!(nothing)
```

## Single / Double Precision (`AMREX_REAL_TYPE` & `AMREX_PARTICLE_REAL_TYPE`)

`AMReX.jl` detects `sizeof(amrex::Real)` and `sizeof(amrex::ParticleReal)` directly from the loaded `libjlamrex` library at compile time and binds `AMREX_REAL_TYPE` (`amrex_real_type()`) and `AMREX_PARTICLE_REAL_TYPE` (`amrex_particle_real_type()`) to `Float64` or `Float32` automatically. Standard `jlamrex_jll` builds use `Float64` for both.

## GPU Runtime Options & Device Binding

When initializing AMReX on a GPU build:

```julia
AMReX.amrex_init(;
    use_parmparse = false,
    arena_init_size = 2 * 1024^3, # reserve 20%–30% VRAM when sharing with CuArray VDFs
    use_gpu_aware_mpi = false,    # set true only on CUDA-aware MPI builds
    managed_arena = false,        # set true to back The_Arena with CUDA managed memory
)
```

`amrex_init` calls `AMReX.bind_cuda_device!()` automatically so `CUDA.jl`'s active device stays synchronized with `AMReX.amrex_gpu_device_id()` across multi-GPU MPI ranks. `AMReXCUDAExt` also guards `batched_mf_descriptor` and `with_julia_stream` against device drift.
