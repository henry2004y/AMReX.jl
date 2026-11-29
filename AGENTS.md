See [README.md](./README.md) for the package overview, [docs/src/api.md](./docs/src/api.md) for the public API, [docs/src/getting_started.md](./docs/src/getting_started.md) for setup and quick start, [docs/src/multifab_iterators.md](./docs/src/multifab_iterators.md) for `Array4View` and `each_fab` iterators, [docs/src/amr_particles.md](./docs/src/amr_particles.md) for multi-level `AmrCore` and SoA particles, and [docs/src/gpu_preferences.md](./docs/src/gpu_preferences.md) for custom/GPU builds.

# Code, invariants, and commits
- Format Julia code with [Runic.jl](https://github.com/fredrikekre/Runic.jl) (92-char limit; enforced by [`.github/workflows/Format.yml`](./.github/workflows/Format.yml)).
- Avoid `Any` in function signatures, use an explicit `;` before keyword arguments in calls, and prefer explicit imports (`using Pkg: sym`) in `src/`.
- Preserve zero-allocation C-ABI views (`Array4View`, `PtrVector`, `each_fab`) and cached `Ptr{Cvoid}` function pointers populated in `__init__()` ([src/AMReX.jl](./src/AMReX.jl)). Keep C++20 shim changes in [deps/cshim/amrex_jl_shim.cpp](./deps/cshim/amrex_jl_shim.cpp) synchronized with [src/build_cshim.jl](./src/build_cshim.jl) and the Julia wrappers, and keep `@compile_workload` in [src/AMReX.jl](./src/AMReX.jl) in sync with API changes.
- Always call `GC.gc()` before `amrex_finalize()` in tests and scripts so C++ handles are released cleanly before AMReX teardown.
- Document every exported symbol and keep [docs/src/api.md](./docs/src/api.md) updated when exports change; add internal comments or docstrings only when behavior is not obvious from names and types.
- Commit titles follow `<type>: brief summary` (e.g., `feat:`, `fix:`, `perf:`, `docs:`, `style:`, `chore:`) with a brief prose body when needed; link external issues/PRs as `owner/repo#123`.
- Respect manual user edits to code you wrote; explain concerns and ask before reintroducing modified or deleted code.

# Dependencies and environments
- Never edit `Manifest.toml` manually. Manage dependencies with `Pkg.add` and `Pkg.rm`; edit [Project.toml](./Project.toml) directly only for `[compat]` (keep `Aqua.test_all` passing; minimum supported Julia version is `1.11`).
- Keep optional integrations (`CUDA`, `Krylov`) in `[weakdeps]` + `ext/` ([ext/AMReXCUDAExt.jl](./ext/AMReXCUDAExt.jl), [ext/AMReXKrylovExt.jl](./ext/AMReXKrylovExt.jl)). [docs/Project.toml](./docs/Project.toml) wires the root package via `[sources]`.

# Testing, docs, and benchmarks
- Full test suite (`Aqua.jl` hygiene, single-rank unit suites, and 2-rank MPI subprocess [test/test_mpi.jl](./test/test_mpi.jl)): `julia --project=. -e 'using Pkg; Pkg.test()'`
- Targeted test suites via `test_args` (e.g., `hygiene`, `geometry_box`, `multifab`, `mlmg`, `particles_io`, `utilities`, `mpi`): `julia --project=. -e 'using Pkg; Pkg.test(; test_args=["mlmg", "mpi"])'`
- Direct 2-rank MPI run (prefix with `env -u LD_LIBRARY_PATH` on Linux to avoid `JLLWrappers` `CXXABI` mismatches on Julia 1.11):
  `julia --project=. -e 'using AMReX_jll; run(`$(AMReX_jll.MPICH_jll.mpiexec()) -n 2 env -u LD_LIBRARY_PATH $(Base.julia_cmd()) --project=. test/test_mpi.jl`)'`
- Docs build (set `BUILD_VITEPRESS=false` to skip VitePress): `julia --project=docs -e 'using Pkg; Pkg.instantiate()'` then `julia --project=docs docs/make.jl`.
- Benchmarks ([benchmark/benchmarks.jl](./benchmark/benchmarks.jl)): `benchpkg AMReX --rev=main,dirty` (`AirspeedVelocity.jl`).
- **OpenMP & thread budgeting:** `AMReX_jll` enables OpenMP and reads `OMP_NUM_THREADS` when `libgomp` initializes during module load; unset `OMP_NUM_THREADS` defaults to all logical CPUs and severely contends with Julia threads. Export `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` and pass explicit `-t <N>` before running benchmarks or coupling with downstream Julia solvers (`LingXiaoBoltzX.jl`); run heavy Julia sessions sequentially on WSL hosts with `JULIA_NUM_PRECOMPILE_TASKS=2 --heap-size-hint=4G`.
