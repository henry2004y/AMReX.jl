module AMReXCUDAExt

using AMReX
using CUDA

@inline function _device_ptrvec(::Type{T}, ptr::Ptr, len::Int) where {T}
    llptr = Core.LLVMPtr{T, CUDA.AS.Global}(UInt(ptr))
    return CUDA.CuDeviceVector{T, CUDA.AS.Global}(llptr, (len,))
end

@inline function _device_array4_typed(::Type{T}, ptr::Ptr, lo::NTuple{3, Int}, dims::NTuple{4, Int}) where {T}
    llptr = Core.LLVMPtr{T, CUDA.AS.Global}(UInt(ptr))
    darr = CUDA.CuDeviceArray{T, 4, CUDA.AS.Global}(llptr, dims)
    return AMReX.OffsetDeviceArray4{T, typeof(darr)}(darr, Int32.(lo))
end

"""
    AMReX.device_array4(mf::AMReX.JlMultiFab, mfi::Union{AMReX.JlMFIter, AMReX.MFIterHandle, AMReX.TileHandle}) -> OffsetDeviceArray4

Wrap the device-resident `FArrayBox` pointer of `mf` at `mfi` as a zero-copy, `isbits`,
0-based `OffsetDeviceArray4` wrapping a `CuDeviceArray` when running against a GPU-enabled
AMReX build (`is_gpu_build() == true`).
"""
@inline function AMReX.device_array4(
        mf::AMReX.JlMultiFab,
        mfi::Union{AMReX.JlMFIter, AMReX.MFIterHandle, AMReX.TileHandle},
    )
    AMReX.is_gpu_build() || throw(ErrorException("AMReX.device_array4 requires a GPU-enabled AMReX build (requires a GPU-enabled jlamrex_jll or custom libjlamrex via AMReX.set_jlamrex_lib!)"))
    v = AMReX.array4(mf, mfi)
    T = AMReX.amrex_real_type()
    return _device_array4_typed(T, v.ptr, v.lo, v.dims)
end

"""
    AMReX.device_iarray4(imf::AMReX.JliMultiFab, mfi::Union{AMReX.JlMFIter, AMReX.MFIterHandle, AMReX.TileHandle}) -> OffsetDeviceArray4{Int32}

Wrap the device-resident `IArrayBox` pointer of `imf` at `mfi` as a zero-copy, `isbits`,
0-based `OffsetDeviceArray4{Int32}` wrapping a `CuDeviceArray`.
"""
@inline function AMReX.device_iarray4(
        imf::AMReX.JliMultiFab,
        mfi::Union{AMReX.JlMFIter, AMReX.MFIterHandle, AMReX.TileHandle},
    )
    AMReX.is_gpu_build() || throw(ErrorException("AMReX.device_iarray4 requires a GPU-enabled AMReX build (requires a GPU-enabled jlamrex_jll or custom libjlamrex via AMReX.set_jlamrex_lib!)"))
    v = AMReX.iarray4(imf, mfi)
    return _device_array4_typed(Int32, v.ptr, v.lo, v.dims)
end

@inline function _to_device_soa(
        ::Type{T}, v::AMReX.SoATileViews{T, NR, NI},
    ) where {T <: AbstractFloat, NR, NI}
    np = v.np
    idcpu = _device_ptrvec(UInt64, v.idcpu.ptr, np)
    px = _device_ptrvec(T, v.px.ptr, np)
    py = _device_ptrvec(T, v.py.ptr, np)
    pz = _device_ptrvec(T, v.pz.ptr, np)
    real_vecs = ntuple(c -> _device_ptrvec(T, v.real[c].ptr, np), Val(NR))
    int_vecs = ntuple(c -> _device_ptrvec(Int32, v.int[c].ptr, np), Val(NI))
    VI = typeof(_device_ptrvec(Int32, C_NULL, 0))
    return AMReX.DeviceSoATileViews{T, NR, NI, typeof(idcpu), typeof(px), VI}(
        np, idcpu, px, py, pz, real_vecs, int_vecs,
    )
end

"""
    AMReX.device_soa_views(pti, ::Val{NR}, ::Val{NI}) -> DeviceSoATileViews
    AMReX.device_soa_views(pc, lev, gid, tid, ::Val{NR}, ::Val{NI}) -> DeviceSoATileViews

Build a zero-copy, `isbits` `DeviceSoATileViews` bundle of `CuDeviceVector` views over particle
positions and runtime real/integer SoA arrays for GPU `KernelAbstractions` kernels.
"""
@inline function AMReX.device_soa_views(
        pti::Union{AMReX.JlParIter, AMReX.ParIterHandle},
        ::Val{NR},
        ::Val{NI},
    ) where {NR, NI}
    AMReX.is_gpu_build() || throw(ErrorException("AMReX.device_soa_views requires a GPU-enabled AMReX build (requires a GPU-enabled jlamrex_jll or custom libjlamrex via AMReX.set_jlamrex_lib!)"))
    v = AMReX.soa_views(pti, Val(NR), Val(NI))
    T = AMReX.amrex_particle_real_type()
    return _to_device_soa(T, v)
end

@inline function AMReX.device_soa_views(
        pc::AMReX.JlParticleContainer,
        lev::Integer,
        gid::Integer,
        tid::Integer,
        ::Val{NR},
        ::Val{NI},
    ) where {NR, NI}
    AMReX.is_gpu_build() || throw(ErrorException("AMReX.device_soa_views requires a GPU-enabled AMReX build (requires a GPU-enabled jlamrex_jll or custom libjlamrex via AMReX.set_jlamrex_lib!)"))
    v = AMReX.tile_soa_views(pc, lev, gid, tid, Val(NR), Val(NI))
    T = AMReX.amrex_particle_real_type()
    return _to_device_soa(T, v)
end

"""
    AMReX.device_bin_views(bins::AMReX.JlDenseBins) -> (offsets::CuDeviceVector{Int32}, perm::CuDeviceVector{Int32})

Return zero-copy `CuDeviceVector{Int32}` views over the `offsets` and `perm` arrays owned by `bins`.
"""
@inline function AMReX.device_bin_views(bins::AMReX.JlDenseBins)
    AMReX.is_gpu_build() || throw(ErrorException("AMReX.device_bin_views requires a GPU-enabled AMReX build (requires a GPU-enabled jlamrex_jll or custom libjlamrex via AMReX.set_jlamrex_lib!)"))
    nb = AMReX.num_bins(bins)
    ni = AMReX.num_items(bins)
    offsets = _device_ptrvec(Int32, AMReX.bin_offsets_ptr(bins), nb > 0 ? nb + 1 : 0)
    perm = _device_ptrvec(Int32, AMReX.bin_perm_ptr(bins), ni)
    return (offsets, perm)
end

function _build_gpu_batched_descriptor(::Type{T}, raw::Vector{AMReX._CFabBatchEntry}) where {T}
    sample = _device_array4_typed(T, Ptr{Cvoid}(C_NULL), (0, 0, 0), (0, 0, 0, 0))
    DArr = typeof(sample)
    Entry = AMReX.FabBatchEntry{T, DArr}
    entries = Vector{Entry}(undef, length(raw))
    mx = Int32(0)
    my = Int32(0)
    mz = Int32(0)
    @inbounds for idx in eachindex(raw)
        e = raw[idx]
        view = _device_array4_typed(
            T, e.ptr,
            (Int(e.fab_lo0), Int(e.fab_lo1), Int(e.fab_lo2)),
            (Int(e.fab_nx), Int(e.fab_ny), Int(e.fab_nz), Int(e.ncomp)),
        )
        entries[idx] = Entry(
            view,
            (e.valid_lo0, e.valid_lo1, e.valid_lo2),
            (e.valid_nx, e.valid_ny, e.valid_nz),
            e.gid,
        )
        e.valid_nx > mx && (mx = e.valid_nx)
        e.valid_ny > my && (my = e.valid_ny)
        e.valid_nz > mz && (mz = e.valid_nz)
    end
    d_entries = CUDA.CuArray(entries)
    return AMReX.BatchedMFDescriptor{T, DArr, typeof(d_entries)}(
        d_entries, (mx, my, mz), length(raw),
    )
end

function _sync_cuda_device_to_amrex!()::Int
    (AMReX.amrex_initialized() && AMReX.is_gpu_build() && CUDA.functional()) || return -1
    dev = Int(AMReX.amrex_gpu_device_id())
    dev < 0 && return -1
    if CUDA.deviceid(CUDA.device()) != dev
        CUDA.device!(dev)
    end
    return dev
end

function AMReX._gpu_batched_mf_descriptor(mf::AMReX.JlMultiFab)
    _sync_cuda_device_to_amrex!()
    T = AMReX.amrex_real_type()
    raw = AMReX._collect_raw_fab_batch(mf)
    return _build_gpu_batched_descriptor(T, raw)
end

function AMReX._gpu_batched_mf_descriptor(imf::AMReX.JliMultiFab)
    _sync_cuda_device_to_amrex!()
    raw = AMReX._collect_raw_fab_batch(imf)
    return _build_gpu_batched_descriptor(Int32, raw)
end

"""
    AMReX.sync_julia_stream!()

Synchronize the active CUDA task stream in `CUDA.jl`.
"""
@inline function AMReX.sync_julia_stream!()
    CUDA.synchronize()
    return nothing
end

"""
    AMReX.with_julia_stream(f; sync_on_exit::Bool = true)

Execute `f()` with AMReX's external GPU stream set to `CUDA.stream()` when running against
a GPU-enabled AMReX build; on CPU builds simply runs `f()`.
"""
function AMReX.with_julia_stream(f; sync_on_exit::Bool = true)
    AMReX.is_gpu_build() || return f()
    _sync_cuda_device_to_amrex!()
    sptr = Ptr{Cvoid}(CUDA.stream().handle)
    return AMReX.with_external_gpu_stream(f, sptr; sync_on_exit = sync_on_exit)
end

function __init__()
    AMReX._SYNC_CUDA_DEVICE_FN[] = _sync_cuda_device_to_amrex!
    _sync_cuda_device_to_amrex!()
    return nothing
end

end # module AMReXCUDAExt
