ENV["OMP_NUM_THREADS"] = get(ENV, "OMP_NUM_THREADS", "1")

using Test
using AMReX

function parse_test_filters(args::Vector{String})
    filters = String[]
    for a in args
        if startswith(a, "--test=")
            push!(filters, lowercase(split(a, '='; limit = 2)[2]))
        elseif !startswith(a, "-")
            push!(filters, lowercase(a))
        end
    end
    return filters
end

function should_run_suite(name::String, filters::Vector{String})
    isempty(filters) && return true
    lname = lowercase(name)
    return any(f -> occursin(f, lname), filters)
end

const TEST_FILTERS = parse_test_filters(ARGS)

if should_run_suite("hygiene", TEST_FILTERS)
    include("test_hygiene.jl")
end

const AMREX_SUITES = [
    ("geometry_box", "test_geometry_box.jl"),
    ("multifab", "test_multifab.jl"),
    ("mlmg", "test_mlmg.jl"),
    ("particles_io", "test_particles_io.jl"),
    ("utilities", "test_utilities.jl"),
    ("gpu_foundation", "test_gpu_foundation.jl"),
]

const ACTIVE_AMREX_SUITES = filter(s -> should_run_suite(s[1], TEST_FILTERS), AMREX_SUITES)

if !isempty(ACTIVE_AMREX_SUITES)
    if !amrex_initialized()
        if is_gpu_build()
            amrex_init(;
                use_parmparse = false,
                managed_arena = true,
                use_gpu_aware_mpi = false,
                arena_init_size = 256 * 1024^2,
            )
        else
            amrex_init(false)
        end
    end

    try
        @testset "AMReX.jl Modular Test Suite" begin
            for (_, file) in ACTIVE_AMREX_SUITES
                include(file)
            end
        end
    finally
        GC.gc()
        if amrex_initialized()
            amrex_finalize()
        end
    end
end

function _find_mpiexec()
    jll_sym = Symbol(AMReX.jlamrex_jll.MPIPreferences.binary)
    if isdefined(AMReX.jlamrex_jll, jll_sym)
        mpi_jll = getfield(AMReX.jlamrex_jll, jll_sym)
        if isdefined(mpi_jll, :mpiexec)
            return mpi_jll.mpiexec()
        end
    end
    return Cmd([get(ENV, "JULIA_MPIEXEC", "mpiexec")])
end

function _mpi_julia_cmd(mpi_test_script::String)
    mpiexec = _find_mpiexec()
    julia_cmd = `$(Base.julia_cmd()) --project=$(Base.active_project()) $mpi_test_script`
    if Sys.isunix()
        ld_key = Sys.isapple() ? "DYLD_FALLBACK_LIBRARY_PATH" : "LD_LIBRARY_PATH"
        env_prefix = haskey(ENV, ld_key) ? `env $(ld_key)=$(ENV[ld_key])` : `env -u $(ld_key)`
        return `$mpiexec -n 2 $env_prefix $julia_cmd`
    end
    return `$mpiexec -n 2 $julia_cmd`
end

if should_run_suite("mpi", TEST_FILTERS)
    @testset "2-Process MPI Subprocess Suite" begin
        mpi_test_script = joinpath(@__DIR__, "test_mpi.jl")
        cmd = _mpi_julia_cmd(mpi_test_script)
        @test success(pipeline(cmd; stdout = stdout, stderr = stderr))
    end
end
