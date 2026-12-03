# GPU & Custom AMReX Builds

By default, `AMReX.jl` links against `AMReX_jll`, which provides a prebuilt CPU + MPI `libamrex_3d`.

## Switching to a Custom or GPU-Enabled AMReX Build

Using `Preferences.jl` and `Scratch.jl`, you can point `AMReX.jl` to any local installation of AMReX (for example, an AMReX library compiled with `-DAMReX_GPU_BACKEND=CUDA` or `-DAMReX_OMP=ON`, or against a system OpenMPI installation):

```julia
using AMReX

# Point to a custom AMReX install prefix and compile the shim into Scratch.jl storage:
AMReX.set_amrex_prefix!("/opt/amrex-cuda")
```

This writes a `LocalPreferences.toml` entry (`amrex_prefix`) in your active environment and invokes the configured C++ compiler (`ENV["CXX"]`, defaulting to `g++`) to compile `libamrex_jl_shim` into a `Scratch.jl` directory keyed by Julia version, AMReX prefix/artifact, `CxxWrap` prefix, compiler, and architecture, without writing into the package source tree or leaking `AMReX_jll` (`MPICH_jll`) RPATHs.

You may also point directly to a prebuilt shim shared library via `Preferences.set_preferences!(AMReX, "custom_shim_lib" => "/path/to/libamrex_jl_shim.so")`.

To revert to the default `AMReX_jll` artifact at any time:

```julia
AMReX.set_amrex_prefix!(nothing)
```

## Single / Double Precision (`AMREX_REAL_TYPE` & `AMREX_PARTICLE_REAL_TYPE`)

`AMReX.jl` compiles floating-point ABI bindings against compile-time `Float64` (`double`) or `Float32` (`float`) preferences matching the linked `libamrex_3d`:

```julia
AMReX.set_amrex_precision!(Float32)          # sets AMREX_REAL_TYPE (Float64 default)
AMReX.set_amrex_particle_precision!(Float32) # sets AMREX_PARTICLE_REAL_TYPE (Float64 default)
```

Both helpers accept `Float32`, `Float64`, or `nothing` to revert to the default (`Float64`). Changing either preference invalidates and recompiles `AMReX.jl` automatically.

## GPU Runtime Options & Device Binding

When initializing AMReX on a GPU build:

```julia
AMReX.amrex_init(;
    use_parmparse = false,
    arena_init_size = 2 * 1024^3, # reserve 20%–30% VRAM when sharing with CuArray VDFs
    use_gpu_aware_mpi = false,    # set true only on CUDA-aware MPI builds
)
```

`amrex_init` calls `AMReX.bind_cuda_device!()` automatically so `CUDA.jl`'s active device stays synchronized with `AMReX.amrex_gpu_device_id()` across multi-GPU MPI ranks. `AMReXCUDAExt` also guards `batched_mf_descriptor` and `with_julia_stream` against device drift.
