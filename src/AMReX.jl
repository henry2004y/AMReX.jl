"""
    AMReX

High-performance Julia bindings for the [AMReX](https://amrex-codes.github.io/amrex/)
block-structured Adaptive Mesh Refinement (AMR) framework, powered by `CxxWrap.jl`,
`jlamrex_jll` (prebuilt CPU and CUDA binaries), and zero-allocation C-ABI views.

Provides zero-allocation 4D `Array4View`s over `MultiFab`/`iMultiFab` `FArrayBox`es,
zero-allocation `PtrVector` views over pure Structure-of-Arrays (SoA) `ParticleContainer`
tiles, multi-threaded tile iterators, multi-level `AmrCore` mesh hierarchies, ABI-portable
MPI primitives, and `Preferences.jl`-configurable custom `libjlamrex` overrides.
"""
module AMReX

using CxxWrap
using jlamrex_jll
using Libdl
using LinearAlgebra: LinearAlgebra, dot
using PrecompileTools: @setup_workload, @compile_workload
using Preferences

if isdefined(jlamrex_jll, :AMReX_jll)
    const AMReX_jll = jlamrex_jll.AMReX_jll
end

const _SHIM_HANDLE = Ref{Ptr{Cvoid}}(C_NULL)

# Cached C-ABI function pointers populated in __init__() for zero-allocation @ccall dispatch
const _FN_IS_GPU_BUILD = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_HAS_HDF5 = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_IS_DEVICE_ACCESSIBLE = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_BOX_BOUNDS = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_JLMFI_RAW = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_MFITER_ACQUIRE_MF = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_MFITER_ACQUIRE_IMF = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_MFITER_ACQUIRE_TB = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_MFITER_ACQUIRE_TB_RAW = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_MFITER_RELEASE = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_MFITER_IS_VALID = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_MFITER_NEXT = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_MFITER_INDEX = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_MFITER_LOCAL_TILE_INDEX = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_MFITER_VALID_BOX = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_MFITER_TILE_BOX = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_MFITER_FAB_BOX = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_FAB_VIEW = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_IFAB_VIEW = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_TFAB_VIEW = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_TFAB_VIEW_RAW = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_FAB_VIEW_BY_GID = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_IFAB_VIEW_BY_GID = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_YAFR_CRSE_HAS_WORK = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_YAFR_FINE_HAS_WORK = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_YAFR_CRSE_ADD = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_YAFR_FINE_ADD = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_EFR_CRSE_ADD = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_EFR_FINE_ADD = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_JLPTI_RAW = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_PARITER_ACQUIRE = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_PARITER_RELEASE = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_PARITER_IS_VALID = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_PARITER_NEXT = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_PARITER_INDEX = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_PARITER_LOCAL_TILE_INDEX = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_PARITER_NUM_PARTICLES = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_PARITER_VALID_BOX = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_PARITER_TILE_BOX = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_PARITER_RESIZE_TILE = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_PARITER_IDCPU_PTR = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_PARITER_POS_PTR = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_PARITER_REAL_PTR = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_PARITER_INT_PTR = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_PARITER_SOA_INFO = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_TILE_SOA_INFO = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_TILE_NUM_PARTICLES = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_TILE_IDCPU_PTR = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_TILE_POS_PTR = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_TILE_REAL_PTR = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_TILE_INT_PTR = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_MPI_REQUEST_SIZEOF = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_MPI_IRECV_BYTES = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_MPI_ISEND_BYTES = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_MPI_WAITALL = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_MPI_ALLGATHER_BYTES = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_SET_OMP_NUM_THREADS = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_REAL_SIZEOF = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_PARTICLE_REAL_SIZEOF = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_GPU_DEVICE_ID = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_GPU_STREAM_SYNC = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_GPU_STREAM_PTR = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_SET_EXTERNAL_GPU_STREAM = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_RESET_EXTERNAL_GPU_STREAM = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_ARENA_FREE_UNUSED = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_GPU_AWARE_MPI = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_IS_DEVICE_ACCESSIBLE_IMF = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_IS_DEVICE_ACCESSIBLE_TB = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_IS_DEVICE_ACCESSIBLE_TB_RAW = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_IS_DEVICE_ACCESSIBLE_PC = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_COPY_MF_D2H = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_COPY_MF_H2D = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_COPY_IMF_D2H = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_COPY_IMF_H2D = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_MF_BATCH_FILL = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_IMF_BATCH_FILL = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_DENSEBINS_NUM_BINS = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_DENSEBINS_NUM_ITEMS = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_DENSEBINS_OFFSETS_PTR = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_DENSEBINS_PERM_PTR = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_DENSEBINS_IS_DEVICE = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_IS_HOST_ACCESSIBLE = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_IS_HOST_ACCESSIBLE_IMF = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_IS_HOST_ACCESSIBLE_TB = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_IS_HOST_ACCESSIBLE_TB_RAW = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_IS_HOST_ACCESSIBLE_PC = Ref{Ptr{Cvoid}}(C_NULL)
const _FN_DENSEBINS_IS_HOST = Ref{Ptr{Cvoid}}(C_NULL)

const _MPI_REQ_SIZE = Ref{Int}(0)

function get_shim_library_path()
    custom_lib = @load_preference("custom_shim_lib", nothing)
    if custom_lib !== nothing
        isfile(custom_lib) || throw(
            ErrorException(
                "AMReX preference `custom_shim_lib` points to a missing file: $custom_lib. " *
                    "Update it with `AMReX.set_jlamrex_lib!(...)` or pass `nothing` to restore `jlamrex_jll`.",
            ),
        )
        return custom_lib
    end
    jlamrex_jll.is_available() || throw(
        ErrorException(
            "jlamrex_jll is not available on this platform. " *
                "Build `jlamrex` with CMake against your local AMReX installation and configure it via " *
                "`AMReX.set_jlamrex_lib!(\"/path/to/libjlamrex.$(Libdl.dlext)\")`.",
        ),
    )
    return jlamrex_jll.get_libjlamrex_path()
end

"""
    set_jlamrex_lib!(lib_path::Union{Nothing, String})

Configure `AMReX.jl` via `Preferences.jl` to load either the default prebuilt
`jlamrex_jll` binary (`nothing`) or a manually built local `libjlamrex` shared library
(e.g., for custom GPU architectures, single-precision AMReX, or system MPI).

This function only writes a `Preferences.jl` entry and never invokes a compiler.
Restart Julia for changes to take effect.
"""
function set_jlamrex_lib!(lib_path::Union{Nothing, String})
    if lib_path === nothing
        @delete_preferences!("custom_shim_lib")
        @info "Cleared custom_shim_lib preference; AMReX.jl will use jlamrex_jll. Restart Julia for changes to take effect."
    else
        resolved = abspath(lib_path)
        isfile(resolved) || throw(ArgumentError("Library file does not exist: $resolved"))
        @set_preferences!("custom_shim_lib" => resolved)
        @info "Updated AMReX custom_shim_lib preference to $resolved. Restart Julia for changes to take effect."
    end
    return nothing
end

import Base: length, size, contains

@wrapmodule(get_shim_library_path)

function _query_shim_scalar_types(lib_path::String)
    h = Libdl.dlopen(lib_path, Libdl.RTLD_LOCAL | Libdl.RTLD_LAZY)
    try
        real_sz = Int(@ccall $(Libdl.dlsym(h, :amrex_jl_real_sizeof))()::Int32)
        preal_sz = Int(@ccall $(Libdl.dlsym(h, :amrex_jl_particle_real_sizeof))()::Int32)
        real_T = if real_sz == 4
            Float32
        elseif real_sz == 8
            Float64
        else
            throw(ErrorException("Unsupported sizeof(amrex::Real) = $real_sz in $lib_path"))
        end
        preal_T = if preal_sz == 4
            Float32
        elseif preal_sz == 8
            Float64
        else
            throw(ErrorException("Unsupported sizeof(amrex::ParticleReal) = $preal_sz in $lib_path"))
        end
        return (real_T, preal_T)
    finally
        Libdl.dlclose(h)
    end
end

const (AMREX_REAL_TYPE, AMREX_PARTICLE_REAL_TYPE) =
    _query_shim_scalar_types(get_shim_library_path())

function _resolve_c_symbols!(h::Ptr{Cvoid})
    _FN_IS_GPU_BUILD[] = Libdl.dlsym(h, :amrex_jl_is_gpu_build)
    fn_hdf5 = Libdl.dlsym(h, :amrex_jl_has_hdf5; throw_error = false)
    _FN_HAS_HDF5[] = fn_hdf5 === nothing ? C_NULL : fn_hdf5
    _FN_IS_DEVICE_ACCESSIBLE[] = Libdl.dlsym(h, :amrex_jl_is_device_accessible)
    _FN_BOX_BOUNDS[] = Libdl.dlsym(h, :amrex_jl_box_bounds)
    _FN_JLMFI_RAW[] = Libdl.dlsym(h, :amrex_jl_jlmfi_raw)
    _FN_MFITER_ACQUIRE_MF[] = Libdl.dlsym(h, :amrex_jl_mfiter_acquire_mf)
    _FN_MFITER_ACQUIRE_IMF[] = Libdl.dlsym(h, :amrex_jl_mfiter_acquire_imf)
    _FN_MFITER_ACQUIRE_TB[] = Libdl.dlsym(h, :amrex_jl_mfiter_acquire_tb)
    _FN_MFITER_ACQUIRE_TB_RAW[] = Libdl.dlsym(h, :amrex_jl_mfiter_acquire_tb_raw)
    _FN_MFITER_RELEASE[] = Libdl.dlsym(h, :amrex_jl_mfiter_release)
    _FN_MFITER_IS_VALID[] = Libdl.dlsym(h, :amrex_jl_mfiter_is_valid)
    _FN_MFITER_NEXT[] = Libdl.dlsym(h, :amrex_jl_mfiter_next)
    _FN_MFITER_INDEX[] = Libdl.dlsym(h, :amrex_jl_mfiter_index)
    _FN_MFITER_LOCAL_TILE_INDEX[] = Libdl.dlsym(h, :amrex_jl_mfiter_local_tile_index)
    _FN_MFITER_VALID_BOX[] = Libdl.dlsym(h, :amrex_jl_mfiter_valid_box)
    _FN_MFITER_TILE_BOX[] = Libdl.dlsym(h, :amrex_jl_mfiter_tile_box)
    _FN_MFITER_FAB_BOX[] = Libdl.dlsym(h, :amrex_jl_mfiter_fab_box)
    _FN_FAB_VIEW[] = Libdl.dlsym(h, :amrex_jl_fab_view)
    _FN_IFAB_VIEW[] = Libdl.dlsym(h, :amrex_jl_ifab_view)
    _FN_TFAB_VIEW[] = Libdl.dlsym(h, :amrex_jl_tfab_view)
    _FN_TFAB_VIEW_RAW[] = Libdl.dlsym(h, :amrex_jl_tfab_view_raw)
    _FN_FAB_VIEW_BY_GID[] = Libdl.dlsym(h, :amrex_jl_fab_view_by_gid)
    _FN_IFAB_VIEW_BY_GID[] = Libdl.dlsym(h, :amrex_jl_ifab_view_by_gid)
    _FN_YAFR_CRSE_HAS_WORK[] = Libdl.dlsym(h, :amrex_jl_yafr_crse_has_work)
    _FN_YAFR_FINE_HAS_WORK[] = Libdl.dlsym(h, :amrex_jl_yafr_fine_has_work)
    _FN_YAFR_CRSE_ADD[] = Libdl.dlsym(h, :amrex_jl_yafr_crse_add)
    _FN_YAFR_FINE_ADD[] = Libdl.dlsym(h, :amrex_jl_yafr_fine_add)
    _FN_EFR_CRSE_ADD[] = Libdl.dlsym(h, :amrex_jl_efr_crse_add)
    _FN_EFR_FINE_ADD[] = Libdl.dlsym(h, :amrex_jl_efr_fine_add)
    _FN_JLPTI_RAW[] = Libdl.dlsym(h, :amrex_jl_jlpti_raw)
    _FN_PARITER_ACQUIRE[] = Libdl.dlsym(h, :amrex_jl_pariter_acquire)
    _FN_PARITER_RELEASE[] = Libdl.dlsym(h, :amrex_jl_pariter_release)
    _FN_PARITER_IS_VALID[] = Libdl.dlsym(h, :amrex_jl_pariter_is_valid)
    _FN_PARITER_NEXT[] = Libdl.dlsym(h, :amrex_jl_pariter_next)
    _FN_PARITER_INDEX[] = Libdl.dlsym(h, :amrex_jl_pariter_index)
    _FN_PARITER_LOCAL_TILE_INDEX[] = Libdl.dlsym(h, :amrex_jl_pariter_local_tile_index)
    _FN_PARITER_NUM_PARTICLES[] = Libdl.dlsym(h, :amrex_jl_pariter_num_particles)
    _FN_PARITER_VALID_BOX[] = Libdl.dlsym(h, :amrex_jl_pariter_valid_box)
    _FN_PARITER_TILE_BOX[] = Libdl.dlsym(h, :amrex_jl_pariter_tile_box)
    _FN_PARITER_RESIZE_TILE[] = Libdl.dlsym(h, :amrex_jl_pariter_resize_tile)
    _FN_PARITER_IDCPU_PTR[] = Libdl.dlsym(h, :amrex_jl_pariter_idcpu_ptr)
    _FN_PARITER_POS_PTR[] = Libdl.dlsym(h, :amrex_jl_pariter_pos_ptr)
    _FN_PARITER_REAL_PTR[] = Libdl.dlsym(h, :amrex_jl_pariter_real_ptr)
    _FN_PARITER_INT_PTR[] = Libdl.dlsym(h, :amrex_jl_pariter_int_ptr)
    _FN_PARITER_SOA_INFO[] = Libdl.dlsym(h, :amrex_jl_pariter_soa_info)
    _FN_TILE_SOA_INFO[] = Libdl.dlsym(h, :amrex_jl_tile_soa_info)
    _FN_TILE_NUM_PARTICLES[] = Libdl.dlsym(h, :amrex_jl_tile_num_particles)
    _FN_TILE_IDCPU_PTR[] = Libdl.dlsym(h, :amrex_jl_tile_idcpu_ptr)
    _FN_TILE_POS_PTR[] = Libdl.dlsym(h, :amrex_jl_tile_pos_ptr)
    _FN_TILE_REAL_PTR[] = Libdl.dlsym(h, :amrex_jl_tile_real_ptr)
    _FN_TILE_INT_PTR[] = Libdl.dlsym(h, :amrex_jl_tile_int_ptr)
    _FN_MPI_REQUEST_SIZEOF[] = Libdl.dlsym(h, :amrex_jl_mpi_request_sizeof)
    _FN_MPI_IRECV_BYTES[] = Libdl.dlsym(h, :amrex_jl_mpi_irecv_bytes)
    _FN_MPI_ISEND_BYTES[] = Libdl.dlsym(h, :amrex_jl_mpi_isend_bytes)
    _FN_MPI_WAITALL[] = Libdl.dlsym(h, :amrex_jl_mpi_waitall)
    _FN_MPI_ALLGATHER_BYTES[] = Libdl.dlsym(h, :amrex_jl_mpi_allgather_bytes)
    _FN_SET_OMP_NUM_THREADS[] = Libdl.dlsym(h, :amrex_jl_set_omp_num_threads)
    _FN_REAL_SIZEOF[] = Libdl.dlsym(h, :amrex_jl_real_sizeof)
    _FN_PARTICLE_REAL_SIZEOF[] = Libdl.dlsym(h, :amrex_jl_particle_real_sizeof)
    _FN_GPU_DEVICE_ID[] = Libdl.dlsym(h, :amrex_jl_gpu_device_id)
    _FN_GPU_STREAM_SYNC[] = Libdl.dlsym(h, :amrex_jl_gpu_stream_sync)
    _FN_GPU_STREAM_PTR[] = Libdl.dlsym(h, :amrex_jl_gpu_stream_ptr)
    _FN_SET_EXTERNAL_GPU_STREAM[] = Libdl.dlsym(h, :amrex_jl_set_external_gpu_stream)
    _FN_RESET_EXTERNAL_GPU_STREAM[] = Libdl.dlsym(h, :amrex_jl_reset_external_gpu_stream)
    _FN_ARENA_FREE_UNUSED[] = Libdl.dlsym(h, :amrex_jl_arena_free_unused)
    _FN_GPU_AWARE_MPI[] = Libdl.dlsym(h, :amrex_jl_gpu_aware_mpi)
    _FN_IS_DEVICE_ACCESSIBLE_IMF[] = Libdl.dlsym(h, :amrex_jl_is_device_accessible_imf)
    _FN_IS_DEVICE_ACCESSIBLE_TB[] = Libdl.dlsym(h, :amrex_jl_is_device_accessible_tb)
    _FN_IS_DEVICE_ACCESSIBLE_TB_RAW[] = Libdl.dlsym(h, :amrex_jl_is_device_accessible_tb_raw)
    _FN_IS_DEVICE_ACCESSIBLE_PC[] = Libdl.dlsym(h, :amrex_jl_is_device_accessible_pc)
    _FN_COPY_MF_D2H[] = Libdl.dlsym(h, :amrex_jl_copy_mf_d2h)
    _FN_COPY_MF_H2D[] = Libdl.dlsym(h, :amrex_jl_copy_mf_h2d)
    _FN_COPY_IMF_D2H[] = Libdl.dlsym(h, :amrex_jl_copy_imf_d2h)
    _FN_COPY_IMF_H2D[] = Libdl.dlsym(h, :amrex_jl_copy_imf_h2d)
    _FN_MF_BATCH_FILL[] = Libdl.dlsym(h, :amrex_jl_mf_batch_fill)
    _FN_IMF_BATCH_FILL[] = Libdl.dlsym(h, :amrex_jl_imf_batch_fill)
    _FN_DENSEBINS_NUM_BINS[] = Libdl.dlsym(h, :amrex_jl_densebins_num_bins)
    _FN_DENSEBINS_NUM_ITEMS[] = Libdl.dlsym(h, :amrex_jl_densebins_num_items)
    _FN_DENSEBINS_OFFSETS_PTR[] = Libdl.dlsym(h, :amrex_jl_densebins_offsets_ptr)
    _FN_DENSEBINS_PERM_PTR[] = Libdl.dlsym(h, :amrex_jl_densebins_perm_ptr)
    _FN_DENSEBINS_IS_DEVICE[] = Libdl.dlsym(h, :amrex_jl_densebins_is_device)
    _FN_IS_HOST_ACCESSIBLE[] = Libdl.dlsym(h, :amrex_jl_is_host_accessible)
    _FN_IS_HOST_ACCESSIBLE_IMF[] = Libdl.dlsym(h, :amrex_jl_is_host_accessible_imf)
    _FN_IS_HOST_ACCESSIBLE_TB[] = Libdl.dlsym(h, :amrex_jl_is_host_accessible_tb)
    _FN_IS_HOST_ACCESSIBLE_TB_RAW[] = Libdl.dlsym(h, :amrex_jl_is_host_accessible_tb_raw)
    _FN_IS_HOST_ACCESSIBLE_PC[] = Libdl.dlsym(h, :amrex_jl_is_host_accessible_pc)
    _FN_DENSEBINS_IS_HOST[] = Libdl.dlsym(h, :amrex_jl_densebins_is_host)
    _MPI_REQ_SIZE[] = Int(@ccall $(_FN_MPI_REQUEST_SIZEOF[])()::Int32)
    return nothing
end

include("box_geometry.jl")
include("multifab.jl")
include("amrcore.jl")
include("scratch_pool.jl")
include("flux_register.jl")
include("mlmg.jl")
include("particles.jl")
include("io.jl")
include("mpi_vector.jl")
include("gpu.jl")

function __init__()
    @initcxx
    custom_lib = @load_preference("custom_shim_lib", nothing)
    h = if custom_lib === nothing &&
            isdefined(jlamrex_jll, :libjlamrex_handle) &&
            jlamrex_jll.libjlamrex_handle != C_NULL
        jlamrex_jll.libjlamrex_handle
    else
        Libdl.dlopen(get_shim_library_path(), Libdl.RTLD_LOCAL | Libdl.RTLD_LAZY)
    end
    _SHIM_HANDLE[] = h
    _resolve_c_symbols!(h)
    real_sz = Int(@ccall $(_FN_REAL_SIZEOF[])()::Int32)
    preal_sz = Int(@ccall $(_FN_PARTICLE_REAL_SIZEOF[])()::Int32)
    real_sz == sizeof(AMREX_REAL_TYPE) || throw(
        ErrorException(
            "AMReX.jl AMREX_REAL_TYPE ($AMREX_REAL_TYPE) does not match loaded shim sizeof(amrex::Real)=$real_sz. " *
                "Recompile AMReX.jl or check AMReX.set_jlamrex_lib!(...) and restart Julia.",
        ),
    )
    preal_sz == sizeof(AMREX_PARTICLE_REAL_TYPE) || throw(
        ErrorException(
            "AMReX.jl AMREX_PARTICLE_REAL_TYPE ($AMREX_PARTICLE_REAL_TYPE) does not match loaded shim sizeof(amrex::ParticleReal)=$preal_sz. " *
                "Recompile AMReX.jl or check AMReX.set_jlamrex_lib!(...) and restart Julia.",
        ),
    )
    _ERROR_EST_TRAMPOLINE[] = @cfunction(_amrex_error_est_trampoline, Cvoid, (UInt64, Cint, UInt64, Cdouble))
    return nothing
end

"""
    is_gpu_build() -> Bool

Return `true` if the active `AMReX` C++ shim was compiled against a GPU-enabled AMReX (`AMREX_USE_GPU`).
"""
@inline is_gpu_build()::Bool = (@ccall $(_FN_IS_GPU_BUILD[])()::UInt8) != 0

"""
    has_hdf5() -> Bool

Return `true` if the active AMReX library was compiled with HDF5 support (`AMREX_USE_HDF5`).
"""
@inline function has_hdf5()::Bool
    fn = _FN_HAS_HDF5[]
    return fn == C_NULL ? !Sys.iswindows() : (@ccall $(fn)()::UInt8) != 0
end

"""
    is_device_accessible(mf::JlMultiFab) -> Bool

Return `true` when `mf` resides in GPU/device-accessible AMReX memory (note: under CUDA UVA,
pinned host staging `MultiFab`s can be both device-accessible and host-accessible; use
[`is_host_accessible`](@ref) to decide whether CPU loops can dereference pointers directly).
"""
@inline is_device_accessible(mf::JlMultiFab)::Bool =
    (@ccall $(_FN_IS_DEVICE_ACCESSIBLE[])(mf.cpp_object::Ptr{Cvoid})::UInt8) != 0

"""
    is_host_accessible(x) -> Bool

Return `true` when `x` resides in host-accessible memory where CPU Julia loops can safely
dereference `array4` / `iarray4` / SoA pointers directly (always `true` on CPU builds and for
`pinned_multifab` / `pinned_imultifab` or managed memory on GPU builds; `false` for device-only
`The_Arena()` allocations).
"""
@inline is_host_accessible(mf::JlMultiFab)::Bool =
    (@ccall $(_FN_IS_HOST_ACCESSIBLE[])(mf.cpp_object::Ptr{Cvoid})::UInt8) != 0

# Extension hooks implemented by AMReXCUDAExt (in ext/) and C-ABI stream sync in gpu.jl
# (device_array4, device_iarray4, device_soa_views, device_bin_views, sync_julia_stream!, with_julia_stream)

# ABI-portable MPI point-to-point & collective helpers on AMReX's communicator
const PARALLEL_ANY_SOURCE = Int32(-1)

@inline _mpi_ptr_to_cvoid(p::Ptr) = Ptr{Cvoid}(p)
@inline function _mpi_ptr_to_cvoid(p)
    amrex_gpu_aware_mpi() || throw(
        ArgumentError(
            "Passing a non-host pointer ($(typeof(p))) to AMReX MPI requires GPU-aware MPI " *
                "(`amrex_init(; use_gpu_aware_mpi = true)` on a GPU-aware MPI build). " *
                "Stage to a host buffer when `amrex_gpu_aware_mpi()` is false.",
        ),
    )
    return Ptr{Cvoid}(UInt(p))
end

"""
    MPIRequestBuffer(capacity::Integer = 0)

Opaque buffer storing `MPI_Request` handles sized dynamically to the active MPI ABI's
`sizeof(MPI_Request)`. Reused across steps for zero-allocation non-blocking exchanges.
"""
mutable struct MPIRequestBuffer
    bytes::Vector{UInt8}
    req_size::Int
end

function MPIRequestBuffer(capacity::Integer = 0)
    rs = max(1, _MPI_REQ_SIZE[])
    return MPIRequestBuffer(Vector{UInt8}(undef, Int(capacity) * rs), rs)
end

"""
    ensure_requests!(buf::MPIRequestBuffer, n::Integer) -> MPIRequestBuffer

Resize `buf` if needed to hold at least `n` `MPI_Request` entries without shrinking.
"""
@inline function ensure_requests!(buf::MPIRequestBuffer, n::Integer)
    needed = Int(n) * buf.req_size
    if length(buf.bytes) < needed
        resize!(buf.bytes, needed)
    end
    return buf
end

"""
    parallel_irecv!(buf::AbstractArray{T}, src_rank::Integer, tag::Integer,
                    reqs::MPIRequestBuffer, req_idx::Integer; n::Integer = length(buf))

Post a non-blocking `MPI_Irecv` on AMReX's MPI communicator for `n` elements of `T` into `buf`
at 1-based request slot `req_idx`. Pass `PARALLEL_ANY_SOURCE` (`-1`) to accept any source rank.
"""
@inline function parallel_irecv!(
        buf::AbstractArray{T}, src_rank::Integer, tag::Integer,
        reqs::MPIRequestBuffer, req_idx::Integer;
        n::Integer = length(buf)
    ) where {T}
    isbitstype(T) || throw(ArgumentError("parallel_irecv! requires an isbits element type, got $T"))
    nbytes = Int64(n) * Int64(sizeof(T))
    0 <= nbytes <= typemax(Int32) || throw(ArgumentError("parallel_irecv! byte count $nbytes exceeds 32-bit MPI limit"))
    ptr = _mpi_ptr_to_cvoid(pointer(buf))
    GC.@preserve buf reqs begin
        @ccall $(_FN_MPI_IRECV_BYTES[])(
            ptr::Ptr{Cvoid}, nbytes::Int64, Int32(src_rank)::Int32, Int32(tag)::Int32,
            pointer(reqs.bytes)::Ptr{Cvoid}, Int32(req_idx - 1)::Int32
        )::Cvoid
    end
    return nothing
end

"""
    parallel_isend!(buf::AbstractArray{T}, dst_rank::Integer, tag::Integer,
                    reqs::MPIRequestBuffer, req_idx::Integer; n::Integer = length(buf))

Post a non-blocking `MPI_Isend` on AMReX's MPI communicator for `n` elements of `T` from `buf`
at 1-based request slot `req_idx`.
"""
@inline function parallel_isend!(
        buf::AbstractArray{T}, dst_rank::Integer, tag::Integer,
        reqs::MPIRequestBuffer, req_idx::Integer;
        n::Integer = length(buf)
    ) where {T}
    isbitstype(T) || throw(ArgumentError("parallel_isend! requires an isbits element type, got $T"))
    nbytes = Int64(n) * Int64(sizeof(T))
    0 <= nbytes <= typemax(Int32) || throw(ArgumentError("parallel_isend! byte count $nbytes exceeds 32-bit MPI limit"))
    ptr = _mpi_ptr_to_cvoid(pointer(buf))
    GC.@preserve buf reqs begin
        @ccall $(_FN_MPI_ISEND_BYTES[])(
            ptr::Ptr{Cvoid}, nbytes::Int64, Int32(dst_rank)::Int32, Int32(tag)::Int32,
            pointer(reqs.bytes)::Ptr{Cvoid}, Int32(req_idx - 1)::Int32
        )::Cvoid
    end
    return nothing
end

"""
    parallel_waitall!(reqs::MPIRequestBuffer, count::Integer)

Complete the first `count` non-blocking requests in `reqs` via `MPI_Waitall`.
"""
@inline function parallel_waitall!(reqs::MPIRequestBuffer, count::Integer)
    c = Int32(count)
    c <= 0 && return nothing
    GC.@preserve reqs begin
        @ccall $(_FN_MPI_WAITALL[])(c::Int32, pointer(reqs.bytes)::Ptr{Cvoid})::Cvoid
    end
    return nothing
end

"""
    parallel_allgather!(recvbuf::AbstractArray{T}, sendbuf::AbstractArray{T}; n_per_rank::Integer = length(sendbuf))

Gather `n_per_rank` elements of `isbits` type `T` from every rank in `AMReX`'s communicator into `recvbuf`.
"""
@inline function parallel_allgather!(
        recvbuf::AbstractArray{T}, sendbuf::AbstractArray{T};
        n_per_rank::Integer = length(sendbuf)
    ) where {T}
    isbitstype(T) || throw(ArgumentError("parallel_allgather! requires an isbits element type, got $T"))
    nbytes = Int64(n_per_rank) * Int64(sizeof(T))
    0 <= nbytes <= typemax(Int32) || throw(ArgumentError("parallel_allgather! byte count $nbytes exceeds 32-bit MPI limit"))
    sptr = _mpi_ptr_to_cvoid(pointer(sendbuf))
    rptr = _mpi_ptr_to_cvoid(pointer(recvbuf))
    GC.@preserve sendbuf recvbuf begin
        @ccall $(_FN_MPI_ALLGATHER_BYTES[])(
            sptr::Ptr{Cvoid}, rptr::Ptr{Cvoid}, nbytes::Int64
        )::Cvoid
    end
    return recvbuf
end

"""
    set_omp_num_threads!(n::Integer)

Set OpenMP thread count inside AMReX's linked runtime when OpenMP is enabled.
"""
function set_omp_num_threads!(n::Integer)
    n > 0 || throw(ArgumentError("n must be positive, got $n"))
    @ccall $(_FN_SET_OMP_NUM_THREADS[])(Int32(n)::Int32)::Cvoid
    return nothing
end

"""
    amrex_init(; use_parmparse=false, arena_init_size=nothing, arena_release_threshold=nothing,
                 use_gpu_aware_mpi=nothing, managed_arena=false)

Initialize the AMReX runtime and MPI communicator if not already initialized. Optional
keyword arguments configure AMReX's GPU arena and MPI behavior via `ParmParse` before
`amrex::Initialize`:
- `use_parmparse`: enable AMReX command-line `ParmParse` parsing.
- `arena_init_size`: initial bytes reserved in `The_Arena` (`amrex.the_arena_init_size`).
- `arena_release_threshold`: byte threshold for releasing unused arena blocks (`amrex.the_arena_release_threshold`).
- `use_gpu_aware_mpi`: override `amrex.use_gpu_aware_mpi` (`true`/`false`).
- `managed_arena`: prefer managed memory for `The_Arena` (`amrex.the_arena_is_managed=1`).
"""
function amrex_init(;
        use_parmparse::Bool = false,
        arena_init_size::Union{Nothing, Integer} = nothing,
        arena_release_threshold::Union{Nothing, Integer} = nothing,
        use_gpu_aware_mpi::Union{Nothing, Bool} = nothing,
        managed_arena::Bool = false,
    )
    amrex_init_with_options(
        use_parmparse,
        arena_init_size === nothing ? Int64(-1) : Int64(arena_init_size),
        arena_release_threshold === nothing ? Int64(-1) : Int64(arena_release_threshold),
        use_gpu_aware_mpi === nothing ? Int32(-1) : Int32(use_gpu_aware_mpi ? 1 : 0),
        managed_arena,
    )
    bind_cuda_device!()
    return nothing
end

"""
    ensure_amrex_init()

Initialize the AMReX runtime and MPI communicator if not already initialized.
"""
function ensure_amrex_init()
    if !amrex_initialized()
        amrex_init(; use_parmparse = false)
    end
    return nothing
end

"""
    amrex_initialized() -> Bool

Return `true` if the AMReX runtime is currently initialized.
"""
function amrex_initialized end

"""
    amrex_finalize()

Finalize the AMReX runtime and release global AMReX arenas and resources.
"""
function amrex_finalize end

export amrex_init, amrex_init_with_options, ensure_amrex_init, amrex_initialized, amrex_finalize, set_omp_num_threads!
export is_gpu_build, has_hdf5, is_device_accessible, is_host_accessible, AMREX_REAL_TYPE, AMREX_PARTICLE_REAL_TYPE, amrex_real_type, amrex_particle_real_type
export amrex_gpu_device_id, amrex_gpu_aware_mpi, bind_cuda_device!, sync_amrex_gpu_stream!, amrex_gpu_stream_ptr
export set_external_gpu_stream!, reset_external_gpu_stream!, with_external_gpu_stream, arena_free_unused!
export pinned_multifab, pinned_imultifab, copy_mf_to_host!, copy_mf_to_device!
export JlDenseBins, DenseBins, build_particle_bins!, num_bins, num_items, bin_offsets_view, bin_perm_view
export OffsetDeviceArray4, DeviceSoATileViews, FabBatchEntry, BatchedMFDescriptor, batched_mf_descriptor
include("multifab_comm.jl")

export device_array4, device_iarray4, device_soa_views, device_bin_views, sync_julia_stream!, with_julia_stream
export parallel_myproc, parallel_nprocs, parallel_ioprocessor, parallel_barrier
export parallel_reduce_sum_real, parallel_reduce_max_real, parallel_reduce_min_real
export parallel_reduce_sum_long, parallel_reduce_sum_real_vec!
export PARALLEL_ANY_SOURCE, MPIRequestBuffer, ensure_requests!, parallel_irecv!, parallel_isend!, parallel_waitall!, parallel_allgather!
export GenericMPIDistVector, MPIDistVector

export JlBox, JlBoxAllocated, Box, IndexBox, bounds, lo, hi, is_nodal, num_pts, is_empty, contains
export surrounding_nodes, enclosed_cells, grow, coarsen, refine, shift, intersects, intersect
export JlRealBox, JlRealBoxAllocated, RealBox
export JlGeometry, JlGeometryAllocated, Geometry, cell_size, inv_cell_size, prob_lo, prob_hi, domain, prob_domain, is_periodic
export cell_sizes, inv_cell_sizes, prob_lo_tuple, prob_hi_tuple
export JlBoxArray, JlBoxArrayAllocated, BoxArray, max_size!, convert_to_nodal, nodal_box_array, face_box_array, edge_box_array, get_box, contains_cell, coarsenable, uniqify, coarsen_box_array
export JlDistributionMapping, JlDistributionMappingAllocated, DistributionMapping, get_rank, make_knapsack_dmap, make_sfc_dmap

export JlMultiFab, JlMultiFabAllocated, MultiFab, JliMultiFab, JliMultiFabAllocated, iMultiFab
export JlMFIter, JlMFIterAllocated, MFIterHandle, TileHandle, Array4View
export n_comp, n_grow, local_size, box_array, dmap
export allocate_cell_mf, allocate_face_mf, allocate_edge_mf, allocate_node_mf, allocate_cell_imf, allocate_node_imf
export ScratchMultiFabPool, checkout_scratch_mf!, release_scratch_mf!, with_scratch_mf!, invalidate_scratch_pool!
export set_val!, set_val_comp!, plus_val!, mult_val!, add_from!, copy_from!, parallel_copy_from!, parallel_copy!
export ParallelAddPlan, build_parallel_add_plan, parallel_add!, override_sync!
export copy!, plus!, scale!, saxpy!, lincomb!, dot_mf
export fill_boundary!, fill_boundary_comp!, fill_boundary_nowait!, fill_boundary_finish!, sum_boundary!, sum_boundary_comp!
export min_val, max_val, norm0, norm1, norm2, sum_val
export is_valid, next!, close!, index, grid_index, local_tile_index, valid_box, tile_box, fab_box
export fab_lo, fab_hi, ifab_lo, ifab_hi, tfab_lo, tfab_hi, array4, iarray4, tag_array4, each_fab, each_fab_threaded

export JlAmrCore, JlAmrCoreAllocated, AmrCore, build_amrcore, cache_level_geometries, n_levels, cell_center
export InterpType, CellConservativeLinear, NodeBilinear, PiecewiseConstant, CellQuadratic, FaceDivFree
export MathBCType, BCBogus, BCReflectOdd, BCIntDir, BCReflectEven, BCFOExtrap, BCExtDir, BCHOExtrap, BCHOExtrapCC, BCExtDirCC
export JlBCRec, JlBCRecAllocated, BCRec, set_lo!, set_hi!, fill_domain_boundary!
export JlTagBoxArray, JlTagBoxArrayAllocated, TagBoxArray, TagBoxArrayHandle, TagVal, TagClear, TagBuf, TagSet
export add_refine_box!, add_tag_box!, clear_refine_boxes!, set_tag_mask!, set_tag_boxes!, clear_tag_masks!
export on_error_est!, tag_cells_by_value!, tag_cells_by_grad!, init_from_scratch!, regrid_levels!
export finest_level, max_level, geom, geometry, dmap, dist_map, node_box_array, ref_ratio, ref_ratio_tuple
export make_fine_mask, coarsened_multifab
export mpi_rank, parallel_reduce_sum
export set_box_array!, set_dmap!, set_finest_level!
export interp_from_coarse_to_fine!, fill_patch_single_level!, fill_patch_two_levels!
export average_down!, average_down_nodal!, average_down_faces!, average_down_face!, average_down_edges!, sum_fine_to_coarse_nodal!
export JlYAFluxRegister, JlYAFluxRegisterAllocated, YAFluxRegister
export JlEdgeFluxRegister, JlEdgeFluxRegisterAllocated, EdgeFluxRegister
export reset!, crse_add!, fine_add!, reflux!, crse_has_work, fine_has_work

export LinOpBCType, LOInterior, LODirichlet, LONeumann, LOReflectOdd, LOMarshak, LOSanchezPomraning
export LOInflow, LOInhomogNeumann, LORobin, LOSymmetry, LOPeriodic, LOBogus
export BottomSolver, BottomDefault, BottomSmoother, BottomBiCGStab, BottomCG, BottomBiCGCG, BottomCGBiCG, BottomHypre, BottomPETSc
export MLMGLocation, LocFaceCenter, LocFaceCentroid, LocCellCenter, LocCellCentroid
export JlLPInfo, JlLPInfoAllocated, LPInfo
export set_max_coarsening_level!, set_agglomeration!, set_consolidation!, set_agg_grid_size!, set_con_grid_size!, set_metric_term!, set_hidden_direction!
export JlMLPoisson, JlMLPoissonAllocated, MLPoisson
export JlMLABecLaplacian, JlMLABecLaplacianAllocated, MLABecLaplacian
export JlMLNodeLaplacian, JlMLNodeLaplacianAllocated, MLNodeLaplacian
export JlMLMG, JlMLMGAllocated, MLMG
export set_domain_bc!, set_domain_bc_loc!, set_level_bc!, set_level_bc_homog!, set_level_bc_robin!, set_coarse_fine_bc!, set_coarse_fine_bc_homog!
export set_max_order!, get_max_order, set_verbose!, set_enforce_singular_solvable!
export set_scalars!, set_a_coeffs!, set_a_coeffs_scalar!, set_b_coeffs!, set_b_coeffs_scalar!
export set_sigma!, set_gauss_seidel!, set_harmonic_average!, comp_divergence!, update_velocity!
export set_bottom_verbose!, set_max_iter!, set_max_fmg_iter!, set_fixed_iter!, set_pre_smooth!, set_post_smooth!, set_final_smooth!, set_bottom_smooth!
export set_bottom_solver!, set_bottom_max_iter!, set_bottom_tolerance!, set_bottom_tolerance_abs!, set_final_fill_bc!
export num_amr_levels, get_init_residual, get_final_residual, get_init_rhs
export solve!, get_grad_solution!, get_fluxes!, comp_residual!, apply!, solve_cell_poisson_mlmg!

export JlParticleContainer, JlParticleContainerAllocated, ParticleContainer
export JlParIter, JlParIterAllocated, ParIterHandle, PtrVector, SoATileViews
export pack_idcpu, unpack_id, unpack_cpu, is_valid_idcpu, make_invalid_idcpu, make_valid_idcpu
export next_particle_id, reserve_and_resize_data!, ensure_tile!, resize_tile!, tile_num_particles, num_particles
export idcpu_vec, pos_vecs, real_vec, int_vec, soa_views
export tile_idcpu_vec, tile_pos_vecs, tile_real_vec, tile_int_vec, tile_soa_views
export each_particle_tile, each_particle_tile_threaded, redistribute!, total_number_of_particles, number_of_particles_at_level, clear_particles!
export write_plotfile, write_plotfile_hdf5, checkpoint, checkpoint_hdf5, restart!, restart_hdf5!
export vismf_write, vismf_read!, vismf_exist, set_jlamrex_lib!

@setup_workload begin
    @compile_workload begin
        w = pack_idcpu(Int64(42), 0)
        _ = unpack_id(w)
        _ = unpack_cpu(w)
        _ = is_valid_idcpu(w)
        w_inv = make_invalid_idcpu(w)
        _ = make_valid_idcpu(w_inv)

        buf = Vector{AMREX_REAL_TYPE}(undef, 8)
        fill!(buf, one(AMREX_REAL_TYPE))
        GC.@preserve buf begin
            v4 = Array4View{AMREX_REAL_TYPE}(pointer(buf), (0, 0, 0), (2, 2, 2, 1))
            v4[0, 0, 0, 1] = AMREX_REAL_TYPE(2)
            _ = v4[0, 0, 0, 1]
        end
        pbuf = Vector{AMREX_PARTICLE_REAL_TYPE}(undef, 8)
        fill!(pbuf, one(AMREX_PARTICLE_REAL_TYPE))
        GC.@preserve pbuf begin
            pv = PtrVector{AMREX_PARTICLE_REAL_TYPE}(pointer(pbuf), 8)
            pv[1] = AMREX_PARTICLE_REAL_TYPE(3)
            _ = pv[1]
        end
        ibx = IndexBox((0, 0, 0), (1, 1, 1), (false, false, false))
        _ = bounds(ibx)
        pool = ScratchMultiFabPool()
        _ = invalidate_scratch_pool!(pool)
        dv = GenericMPIDistVector(AMREX_REAL_TYPE[1, 2])
        _ = copy(dv)
    end
end

end # module AMReX
