# AMReX.jl

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://henry2004y.github.io/AMReX.jl/stable)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://henry2004y.github.io/AMReX.jl/dev)
[![Build Status](https://github.com/henry2004y/AMReX.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/henry2004y/AMReX.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/henry2004y/AMReX.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/henry2004y/AMReX.jl)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

High-performance Julia bindings for the [AMReX](https://amrex-codes.github.io/amrex/) C++ framework for block-structured Adaptive Mesh Refinement (AMR), powered by [`CxxWrap.jl`](https://github.com/JuliaInterop/CxxWrap.jl), [`jlamrex_jll.jl`](https://github.com/JuliaBinaryWrappers/jlamrex_jll.jl), and [`AMReX_jll.jl`](https://github.com/JuliaBinaryWrappers/AMReX_jll.jl).

## Key Features

- **Zero-Copy 4D `Array4View`s**: Access cell-centered, face-centered, edge-centered, and nodal `MultiFab`, `iMultiFab`, and `TagBoxArray` patches directly with 0-based AMReX index ranges `(rx, ry, rz, 1:ncomp)` and zero heap allocations in inner loops via `each_fab`.
- **Multi-Level `AmrCore` & Dynamic Error Tagging**: Manage hierarchical AMR grids with coarse-fine interpolation (`CellConservativeLinear`, `NodeBilinear`, `PiecewiseConstant`, `CellQuadratic`), physical boundary conditions (`BCRec`, `fill_domain_boundary!`), `FillPatchSingleLevel` / `FillPatchTwoLevels`, and dynamic regridding via `TagBoxArray` and Julia callbacks (`on_error_est!`, `tag_cells_by_value!`, `tag_cells_by_grad!`).
- **Flux Registers & Staggered Averaging**: Enforce conservation and divergence/curl constraints across coarse-fine interfaces with `YAFluxRegister`, `EdgeFluxRegister`, `average_down!`, `average_down_nodal!`, `average_down_faces!`, and `average_down_edges!`.
- **Multi-Level Linear Solvers (`MLMG`)**: Solve elliptic equations across single-level and multi-level AMR hierarchies using `MLPoisson`, `MLABecLaplacian`, and `MLNodeLaplacian` with configurable boundary conditions (`LinOpBCType`), bottom solvers (`BottomSolver`), gradients, and fluxes.
- **Pure-SoA `ParticleContainer`**: High-throughput Structure-of-Arrays (SoA) particle storage with 64-bit packed `idcpu` words (`pack_idcpu`, `unpack_id`, `unpack_cpu`), zero-copy 1D `Vector` views over particle tiles, and multi-level/multi-rank `redistribute!`.
- **Plotfiles, HDF5 & Checkpoint/Restart I/O**: Write and read arbitrary $N$-level native and HDF5 plotfiles (`write_plotfile`, `write_plotfile_hdf5`), `VisMF` field checkpoints (`vismf_write`, `vismf_read!`), and native or HDF5 particle checkpoints (`checkpoint`, `restart!`, `checkpoint_hdf5`, `restart_hdf5!`).
- **MPI Parallelism**: Works out of the box with `AMReX_jll` (MPICH + HDF5) for multi-process domain decomposition, halo exchange (`fill_boundary!`, `sum_boundary!`, `parallel_copy_from!`), global reductions (`parallel_reduce_*`), and cross-rank particle migration.

## Installation

Requires Julia ≥ 1.13.

```julia
using Pkg
Pkg.add("AMReX")
```

`AMReX.jl` downloads prebuilt binaries via `jlamrex_jll` (built from [`jlamrex`](https://github.com/henry2004y/jlamrex)) for both CPU + MPI and CUDA 13.2 platforms—no local C++ compiler is required.

To switch between the default `jlamrex_jll` artifact and a manually built local `libjlamrex` shared library (e.g., for custom GPU architectures, single-precision AMReX, or system MPI) via `Preferences.jl`:

```julia
using AMReX
set_jlamrex_lib!("/path/to/install/lib/libjlamrex.so") # or `nothing` to restore jlamrex_jll default
```

You can also override the JLL artifact directly via `[jlamrex_jll] libjlamrex_path` in `LocalPreferences.toml`. See the [GPU & Custom AMReX Builds](docs/src/gpu_preferences.md) guide for details.

## Quick Start

```julia
using AMReX

amrex_init()

# 1. Define a 3D index domain [0:31, 0:31, 0:31] and physical box [0, 1]^3
dom  = Box(0, 0, 0, 31, 31, 31)
rbox = RealBox(0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
geom = Geometry(dom, rbox; is_periodic=(false, false, false))

# 2. Decompose into 16^3 patches and distribute across MPI ranks
ba = BoxArray(dom; max_grid_size=16)
dm = DistributionMapping(ba)

# 3. Allocate solution and RHS MultiFabs
sol = MultiFab(ba, dm, 1, 1)
rhs = MultiFab(ba, dm, 1, 0)
set_val!(sol, 0.0)

dx, dy, dz = cell_sizes(geom)
each_fab(rhs) do mfi, vbx, arr
    rx, ry, rz = bounds(vbx)
    @inbounds for k in rz, j in ry, i in rx
        x = (i + 0.5) * dx
        y = (j + 0.5) * dy
        z = (k + 0.5) * dz
        arr[i, j, k, 1] = -3π^2 * sin(π * x) * sin(π * y) * sin(π * z)
    end
end

# 4. Solve ∇²ϕ = rhs with homogeneous Dirichlet BCs using MLMG
poisson = MLPoisson(geom, ba, dm)
set_domain_bc!(poisson,
               (LODirichlet, LODirichlet, LODirichlet),
               (LODirichlet, LODirichlet, LODirichlet))
set_level_bc!(poisson, 0, nothing)

mlmg = MLMG(poisson; verbose=0)
solve!(mlmg, sol, rhs; reltol=1e-10)

# 5. Write plotfile
write_plotfile("plt00000", sol, geom; varnames=["phi"], time=0.0, step=0)

amrex_finalize()
```

## Running with MPI

You can launch multi-process MPI scripts using the MPICH `mpiexec` bundled with `jlamrex_jll` (`AMReX_jll`):

```bash
julia --project=AMReX.jl -e '
using AMReX
run(`$(AMReX.jlamrex_jll.MPICH_jll.mpiexec()) -n 2 env -u LD_LIBRARY_PATH $(Base.julia_cmd()) --project=AMReX.jl my_script.jl`)
'
```

> **Note**: Prefixing the spawned Julia command with `env -u LD_LIBRARY_PATH` (or restoring your shell's `LD_LIBRARY_PATH`) prevents `JLLWrappers`'s `lib/julia` path from leaking into child Julia processes and causing `CXXABI` mismatches on Julia 1.11.

## Running the Test Suite

Run the full test suite (including `Aqua.jl` code quality checks, single-rank unit tests, and the 2-process MPI subprocess suite):

```bash
julia --project=AMReX.jl -e 'using Pkg; Pkg.test()'
```

You can also run individual test suites via `test_args` or run the 2-rank MPI test directly:

```bash
# Run only the MLMG and MPI suites
julia --project=AMReX.jl -e 'using Pkg; Pkg.test(; test_args=["mlmg", "mpi"])'

# Run the 2-rank MPI test script directly
julia --project=AMReX.jl -e 'using AMReX; run(`$(AMReX.jlamrex_jll.MPICH_jll.mpiexec()) -n 2 env -u LD_LIBRARY_PATH $(Base.julia_cmd()) --project=AMReX.jl AMReX.jl/test/test_mpi.jl`)'
```

## License

`AMReX.jl` is licensed under the [MIT License](LICENSE).

The underlying [AMReX](https://amrex-codes.github.io/amrex/) C++ library distributed via [`AMReX_jll.jl`](https://github.com/JuliaBinaryWrappers/AMReX_jll.jl) is licensed under the **BSD-3-Clause License** (Copyright © The Regents of the University of California, through Lawrence Berkeley National Laboratory). `AMReX.jl` is an independent Julia package and is not endorsed by the University of California, Lawrence Berkeley National Laboratory, or the U.S. Department of Energy.
