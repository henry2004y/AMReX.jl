# ============================================================================
# GPU Runtime Coordination, Pinned Staging, DenseBins & Batched Device Views
# ============================================================================

"""
    amrex_real_type()

Return the compile-time floating-point scalar type (`Float64` or `Float32`) matching
`amrex::Real` in the configured AMReX build (`AMREX_REAL_TYPE`).
"""
@inline amrex_real_type() = AMREX_REAL_TYPE

"""
    amrex_particle_real_type()

Return the compile-time particle coordinate/attribute scalar type (`Float64` or `Float32`)
matching `amrex::ParticleReal` in the configured AMReX build (`AMREX_PARTICLE_REAL_TYPE`).
"""
@inline amrex_particle_real_type() = AMREX_PARTICLE_REAL_TYPE

"""
    amrex_gpu_device_id() -> Int32

Return the GPU device ordinal selected by AMReX, or `-1` when running a CPU build.
"""
@inline amrex_gpu_device_id()::Int32 = @ccall $(_FN_GPU_DEVICE_ID[])()::Int32

"""
    amrex_gpu_aware_mpi() -> Bool

Return `true` when AMReX was initialized with GPU-aware MPI enabled on a GPU build.
"""
@inline amrex_gpu_aware_mpi()::Bool = (@ccall $(_FN_GPU_AWARE_MPI[])()::UInt8) != 0

const _SYNC_CUDA_DEVICE_FN = Ref{Any}(nothing)

"""
    bind_cuda_device!() -> Int

Ensure `CUDA.jl`'s active device matches AMReX's selected GPU device (`amrex_gpu_device_id()`).
Returns the zero-based device ordinal, or `-1` on CPU builds or before `amrex_init()`.
"""
function bind_cuda_device!()::Int
    (is_gpu_build() && amrex_initialized()) || return -1
    fn = _SYNC_CUDA_DEVICE_FN[]
    return fn === nothing ? Int(amrex_gpu_device_id()) : Int(fn())
end

"""
    sync_amrex_gpu_stream!()

Synchronize AMReX's active GPU stream (no-op on CPU builds).
"""
@inline function sync_amrex_gpu_stream!()
    @ccall $(_FN_GPU_STREAM_SYNC[])()::Cvoid
    return nothing
end

"""
    amrex_gpu_stream_ptr() -> Ptr{Cvoid}

Return AMReX's active native GPU stream handle (`cudaStream_t`), or `C_NULL` on CPU builds.
"""
@inline amrex_gpu_stream_ptr()::Ptr{Cvoid} = @ccall $(_FN_GPU_STREAM_PTR[])()::Ptr{Cvoid}

"""
    set_external_gpu_stream!(stream_ptr::Ptr{Cvoid})

Push a Julia-owned GPU stream handle onto AMReX's external GPU stream stack so subsequent
AMReX C++ operations execute in FIFO order on the same stream.
"""
@inline function set_external_gpu_stream!(stream_ptr::Ptr{Cvoid})
    @ccall $(_FN_SET_EXTERNAL_GPU_STREAM[])(stream_ptr::Ptr{Cvoid})::Cvoid
    return nothing
end

"""
    reset_external_gpu_stream!(; sync::Bool = true)

Pop the active external GPU stream pushed by [`set_external_gpu_stream!`](@ref).
"""
@inline function reset_external_gpu_stream!(; sync::Bool = true)
    @ccall $(_FN_RESET_EXTERNAL_GPU_STREAM[])(UInt8(sync)::UInt8)::Cvoid
    return nothing
end

"""
    with_external_gpu_stream(f, stream_ptr::Ptr{Cvoid}; sync_on_exit::Bool = true)

Execute `f()` with `stream_ptr` active as AMReX's GPU stream, guaranteeing paired reset on exit.
"""
function with_external_gpu_stream(f, stream_ptr::Ptr{Cvoid}; sync_on_exit::Bool = true)
    set_external_gpu_stream!(stream_ptr)
    try
        return f()
    finally
        reset_external_gpu_stream!(; sync = sync_on_exit)
    end
end

"""
    arena_free_unused!()

Release unused memory blocks cached inside `amrex::The_Arena()`.
"""
@inline function arena_free_unused!()
    @ccall $(_FN_ARENA_FREE_UNUSED[])()::Cvoid
    return nothing
end

@inline is_device_accessible(imf::JliMultiFab)::Bool =
    (@ccall $(_FN_IS_DEVICE_ACCESSIBLE_IMF[])(imf.cpp_object::Ptr{Cvoid})::UInt8) != 0

@inline is_device_accessible(tb::JlTagBoxArray)::Bool =
    (@ccall $(_FN_IS_DEVICE_ACCESSIBLE_TB[])(tb.cpp_object::Ptr{Cvoid})::UInt8) != 0

@inline is_device_accessible(tb::TagBoxArrayHandle)::Bool =
    (@ccall $(_FN_IS_DEVICE_ACCESSIBLE_TB_RAW[])(tb.ptr::Ptr{Cvoid})::UInt8) != 0

@inline is_device_accessible(pc::JlParticleContainer)::Bool =
    (@ccall $(_FN_IS_DEVICE_ACCESSIBLE_PC[])(pc.cpp_object::Ptr{Cvoid})::UInt8) != 0

@inline is_device_accessible(db::JlDenseBins)::Bool =
    (@ccall $(_FN_DENSEBINS_IS_DEVICE[])(db.cpp_object::Ptr{Cvoid})::UInt8) != 0

@inline is_host_accessible(imf::JliMultiFab)::Bool =
    (@ccall $(_FN_IS_HOST_ACCESSIBLE_IMF[])(imf.cpp_object::Ptr{Cvoid})::UInt8) != 0

@inline is_host_accessible(tb::JlTagBoxArray)::Bool =
    (@ccall $(_FN_IS_HOST_ACCESSIBLE_TB[])(tb.cpp_object::Ptr{Cvoid})::UInt8) != 0

@inline is_host_accessible(tb::TagBoxArrayHandle)::Bool =
    (@ccall $(_FN_IS_HOST_ACCESSIBLE_TB_RAW[])(tb.ptr::Ptr{Cvoid})::UInt8) != 0

@inline is_host_accessible(pc::JlParticleContainer)::Bool =
    (@ccall $(_FN_IS_HOST_ACCESSIBLE_PC[])(pc.cpp_object::Ptr{Cvoid})::UInt8) != 0

@inline is_host_accessible(db::JlDenseBins)::Bool =
    (@ccall $(_FN_DENSEBINS_IS_HOST[])(db.cpp_object::Ptr{Cvoid})::UInt8) != 0

# Pinned-host MultiFab / iMultiFab allocation & async D2H/H2D staging
"""
    pinned_multifab(ba::JlBoxArray, dm::JlDistributionMapping, ncomp::Integer, nghost::Union{Integer, NTuple{3, Integer}} = 0) -> JlMultiFabAllocated
    pinned_multifab(mf::JlMultiFab; ncomp = n_comp(mf), nghost = (n_grow(mf, Int32(0)), n_grow(mf, Int32(1)), n_grow(mf, Int32(2))))

Allocate a page-locked host `JlMultiFab` backed by `amrex::The_Pinned_Arena()`.
"""
function pinned_multifab(
        ba::JlBoxArray, dm::JlDistributionMapping,
        ncomp::Integer, nghost::Integer = 0,
    )
    ng = Int32(nghost)
    return make_pinned_multifab(ba, dm, Int32(ncomp), ng, ng, ng)
end

function pinned_multifab(
        ba::JlBoxArray, dm::JlDistributionMapping,
        ncomp::Integer, nghost::NTuple{3, Integer},
    )
    return make_pinned_multifab(ba, dm, Int32(ncomp), Int32(nghost[1]), Int32(nghost[2]), Int32(nghost[3]))
end

function pinned_multifab(
        mf::JlMultiFab;
        ncomp::Integer = Int(n_comp(mf)),
        nghost::Union{Integer, NTuple{3, Integer}} = (
            Int(n_grow(mf, Int32(0))),
            Int(n_grow(mf, Int32(1))),
            Int(n_grow(mf, Int32(2))),
        ),
    )
    return pinned_multifab(box_array(mf), dmap(mf), ncomp, nghost)
end

"""
    pinned_imultifab(ba::JlBoxArray, dm::JlDistributionMapping, ncomp::Integer, nghost::Union{Integer, NTuple{3, Integer}} = 0) -> JliMultiFabAllocated
    pinned_imultifab(imf::JliMultiFab; ncomp = n_comp(imf), nghost = (n_grow(imf, Int32(0)), n_grow(imf, Int32(1)), n_grow(imf, Int32(2))))

Allocate a page-locked host `JliMultiFab` backed by `amrex::The_Pinned_Arena()`.
"""
function pinned_imultifab(
        ba::JlBoxArray, dm::JlDistributionMapping,
        ncomp::Integer, nghost::Integer = 0,
    )
    ng = Int32(nghost)
    return make_pinned_imultifab(ba, dm, Int32(ncomp), ng, ng, ng)
end

function pinned_imultifab(
        ba::JlBoxArray, dm::JlDistributionMapping,
        ncomp::Integer, nghost::NTuple{3, Integer},
    )
    return make_pinned_imultifab(ba, dm, Int32(ncomp), Int32(nghost[1]), Int32(nghost[2]), Int32(nghost[3]))
end

function pinned_imultifab(
        imf::JliMultiFab;
        ncomp::Integer = Int(n_comp(imf)),
        nghost::Union{Integer, NTuple{3, Integer}} = (
            Int(n_grow(imf, Int32(0))),
            Int(n_grow(imf, Int32(1))),
            Int(n_grow(imf, Int32(2))),
        ),
    )
    return pinned_imultifab(box_array(imf), dmap(imf), ncomp, nghost)
end

"""
    copy_mf_to_host!(h_dst, d_src; scomp=0, dcomp=0, ncomp=n_comp(d_src), nghost=0, sync=true)

Copy `ncomp` components from device `d_src` to host `h_dst` (using `amrex::Gpu::copyAsync` on
GPU builds) and optionally synchronize the GPU stream. Pass `nghost < 0` to copy all common
ghost cells (`elemwiseMin(nGrowVect(dst), nGrowVect(src))`), including anisotropic ghost vectors.
"""
function copy_mf_to_host!(
        h_dst::JlMultiFab, d_src::JlMultiFab;
        scomp::Integer = 0, dcomp::Integer = 0,
        ncomp::Integer = Int(n_comp(d_src)),
        nghost::Integer = 0, sync::Bool = true,
    )
    @ccall $(_FN_COPY_MF_D2H[])(
        h_dst.cpp_object::Ptr{Cvoid}, d_src.cpp_object::Ptr{Cvoid},
        Int32(scomp)::Int32, Int32(dcomp)::Int32, Int32(ncomp)::Int32,
        Int32(nghost)::Int32, UInt8(sync)::UInt8,
    )::Cvoid
    return h_dst
end

function copy_mf_to_host!(
        h_dst::JliMultiFab, d_src::JliMultiFab;
        scomp::Integer = 0, dcomp::Integer = 0,
        ncomp::Integer = Int(n_comp(d_src)),
        nghost::Integer = 0, sync::Bool = true,
    )
    @ccall $(_FN_COPY_IMF_D2H[])(
        h_dst.cpp_object::Ptr{Cvoid}, d_src.cpp_object::Ptr{Cvoid},
        Int32(scomp)::Int32, Int32(dcomp)::Int32, Int32(ncomp)::Int32,
        Int32(nghost)::Int32, UInt8(sync)::UInt8,
    )::Cvoid
    return h_dst
end

"""
    copy_mf_to_device!(d_dst, h_src; scomp=0, dcomp=0, ncomp=n_comp(h_src), nghost=0, sync=true)

Copy `ncomp` components from host `h_src` to device `d_dst` (using `amrex::Gpu::copyAsync` on
GPU builds) and optionally synchronize the GPU stream. Pass `nghost < 0` to copy all common
ghost cells (`elemwiseMin(nGrowVect(dst), nGrowVect(src))`), including anisotropic ghost vectors.
"""
function copy_mf_to_device!(
        d_dst::JlMultiFab, h_src::JlMultiFab;
        scomp::Integer = 0, dcomp::Integer = 0,
        ncomp::Integer = Int(n_comp(h_src)),
        nghost::Integer = 0, sync::Bool = true,
    )
    @ccall $(_FN_COPY_MF_H2D[])(
        d_dst.cpp_object::Ptr{Cvoid}, h_src.cpp_object::Ptr{Cvoid},
        Int32(scomp)::Int32, Int32(dcomp)::Int32, Int32(ncomp)::Int32,
        Int32(nghost)::Int32, UInt8(sync)::UInt8,
    )::Cvoid
    return d_dst
end

function copy_mf_to_device!(
        d_dst::JliMultiFab, h_src::JliMultiFab;
        scomp::Integer = 0, dcomp::Integer = 0,
        ncomp::Integer = Int(n_comp(h_src)),
        nghost::Integer = 0, sync::Bool = true,
    )
    @ccall $(_FN_COPY_IMF_H2D[])(
        d_dst.cpp_object::Ptr{Cvoid}, h_src.cpp_object::Ptr{Cvoid},
        Int32(scomp)::Int32, Int32(dcomp)::Int32, Int32(ncomp)::Int32,
        Int32(nghost)::Int32, UInt8(sync)::UInt8,
    )::Cvoid
    return d_dst
end

# DenseBins (cell-sorted particle permutation & offsets)
"""
    DenseBins() -> JlDenseBinsAllocated

Construct an AMReX `DenseBins` container for sorting particle indices by grid cell on CPU or GPU.
"""
DenseBins() = JlDenseBins()

"""
    build_particle_bins!(bins::JlDenseBins, pc::JlParticleContainer, lev::Integer, gid::Integer, tid::Integer, bx, plo, inv_dx)

Sort all particles in tile `(lev, gid, tid)` of `pc` into cells of `bx` using origin `plo`
and inverse cell spacing `inv_dx`.
"""
function build_particle_bins!(
        bins::JlDenseBins, pc::JlParticleContainer,
        lev::Integer, gid::Integer, tid::Integer,
        bx::JlBox, plo::NTuple{3, Real}, inv_dx::NTuple{3, Real},
    )
    build_particle_bins!(
        bins, pc, Int32(lev), Int32(gid), Int32(tid), bx,
        Float64(plo[1]), Float64(plo[2]), Float64(plo[3]),
        Float64(inv_dx[1]), Float64(inv_dx[2]), Float64(inv_dx[3]),
    )
    return bins
end

function build_particle_bins!(
        bins::JlDenseBins, pc::JlParticleContainer,
        lev::Integer, gid::Integer, tid::Integer,
        bx::IndexBox, plo::NTuple{3, Real}, inv_dx::NTuple{3, Real},
    )
    jbx = JlBox(bx.lo[1], bx.lo[2], bx.lo[3], bx.hi[1], bx.hi[2], bx.hi[3])
    return build_particle_bins!(bins, pc, lev, gid, tid, jbx, plo, inv_dx)
end

@inline num_bins(bins::JlDenseBins)::Int =
    Int(@ccall $(_FN_DENSEBINS_NUM_BINS[])(bins.cpp_object::Ptr{Cvoid})::Int64)

@inline num_items(bins::JlDenseBins)::Int =
    Int(@ccall $(_FN_DENSEBINS_NUM_ITEMS[])(bins.cpp_object::Ptr{Cvoid})::Int64)

@inline function bin_offsets_ptr(bins::JlDenseBins)::Ptr{Int32}
    return @ccall $(_FN_DENSEBINS_OFFSETS_PTR[])(bins.cpp_object::Ptr{Cvoid})::Ptr{Int32}
end

@inline function bin_perm_ptr(bins::JlDenseBins)::Ptr{Int32}
    return @ccall $(_FN_DENSEBINS_PERM_PTR[])(bins.cpp_object::Ptr{Cvoid})::Ptr{Int32}
end

"""
    bin_offsets_view(bins::JlDenseBins) -> PtrVector{Int32}

Return a host-accessible 1D view of length `num_bins(bins) + 1` giving cell start offsets
into `bin_perm_view(bins)` (0-based particle indices). Use [`device_bin_views`](@ref) on GPU.
"""
@inline function bin_offsets_view(bins::JlDenseBins)::PtrVector{Int32}
    nb = num_bins(bins)
    ptr = bin_offsets_ptr(bins)
    return PtrVector{Int32}(ptr, nb > 0 ? nb + 1 : 0)
end

"""
    bin_perm_view(bins::JlDenseBins) -> PtrVector{Int32}

Return a host-accessible 1D view of length `num_items(bins)` storing 0-based particle indices
sorted by cell. Use [`device_bin_views`](@ref) on GPU.
"""
@inline function bin_perm_view(bins::JlDenseBins)::PtrVector{Int32}
    return PtrVector{Int32}(bin_perm_ptr(bins), num_items(bins))
end

# Zero-alloc isbits 0-based 4D offset wrapper for GPU & CPU kernels
"""
    OffsetDeviceArray4{T, A <: AbstractArray{T, 4}} <: AbstractArray{T, 4}

Immutable, `isbits` 4D wrapper indexing `data` with 0-based spatial coordinates `(i, j, k)`
starting at `lo::NTuple{3, Int32}` and 1-based component index `n`. Works with `CuDeviceArray`
inside GPU kernels and `Array4View` on CPU.
"""
struct OffsetDeviceArray4{T, A <: AbstractArray{T, 4}} <: AbstractArray{T, 4}
    data::A
    lo::NTuple{3, Int32}
end

@inline Base.IndexStyle(::Type{<:OffsetDeviceArray4}) = IndexCartesian()
@inline Base.size(v::OffsetDeviceArray4) = size(v.data)
@inline Base.axes(v::OffsetDeviceArray4) = (
    Int(v.lo[1]):(Int(v.lo[1]) + size(v.data, 1) - 1),
    Int(v.lo[2]):(Int(v.lo[2]) + size(v.data, 2) - 1),
    Int(v.lo[3]):(Int(v.lo[3]) + size(v.data, 3) - 1),
    Base.OneTo(size(v.data, 4)),
)
@inline Base.elsize(::Type{OffsetDeviceArray4{T, A}}) where {T, A} = sizeof(T)

@inline Base.@propagate_inbounds function Base.getindex(
        v::OffsetDeviceArray4, i::Int, j::Int, k::Int, n::Int,
    )
    return v.data[i - Int(v.lo[1]) + 1, j - Int(v.lo[2]) + 1, k - Int(v.lo[3]) + 1, n]
end

@inline Base.@propagate_inbounds function Base.setindex!(
        v::OffsetDeviceArray4{T}, val, i::Int, j::Int, k::Int, n::Int,
    ) where {T}
    v.data[i - Int(v.lo[1]) + 1, j - Int(v.lo[2]) + 1, k - Int(v.lo[3]) + 1, n] = convert(T, val)
    return val
end

"""
    DeviceSoATileViews{T, NR, NI, VId, VR, VI}

Immutable `isbits` bundle of device-accessible 1D vector views `(np, idcpu, px, py, pz, real, int)`
for GPU `KernelAbstractions` particle kernels.
"""
struct DeviceSoATileViews{T, NR, NI, VId <: AbstractVector{UInt64}, VR <: AbstractVector{T}, VI <: AbstractVector{Int32}}
    np::Int
    idcpu::VId
    px::VR
    py::VR
    pz::VR
    real::NTuple{NR, VR}
    int::NTuple{NI, VI}
end

# Batched MultiFab descriptor for single-launch-per-level GPU kernels
struct _CFabBatchEntry
    ptr::Ptr{Cvoid}
    fab_lo0::Int32
    fab_lo1::Int32
    fab_lo2::Int32
    fab_nx::Int32
    fab_ny::Int32
    fab_nz::Int32
    ncomp::Int32
    valid_lo0::Int32
    valid_lo1::Int32
    valid_lo2::Int32
    valid_nx::Int32
    valid_ny::Int32
    valid_nz::Int32
    gid::Int32
    _pad::Int32
end

"""
    FabBatchEntry{T, A}

`isbits` per-FAB entry inside [`BatchedMFDescriptor`](@ref), pairing a 0-based `OffsetDeviceArray4`
(or `Array4View`) with its valid cell/face box origin `valid_lo`, extent `valid_dims`, and
global box index `gid`.
"""
struct FabBatchEntry{T, A <: AbstractArray{T, 4}}
    arr::A
    valid_lo::NTuple{3, Int32}
    valid_dims::NTuple{3, Int32}
    gid::Int32
end

"""
    BatchedMFDescriptor{T, A, DArr <: AbstractVector{FabBatchEntry{T, A}}}

Per-level batched descriptor over all local FABs of a `JlMultiFab` or `JliMultiFab`, allowing an
entire AMR level to be processed in one GPU kernel launch (`ndrange = (max_nx, max_ny, max_nz * n_fabs)`
or `(total_cells,)`).
"""
struct BatchedMFDescriptor{T, A <: AbstractArray{T, 4}, DArr <: AbstractVector{FabBatchEntry{T, A}}}
    entries::DArr
    max_valid_dims::NTuple{3, Int32}
    n_fabs::Int
end

function _collect_raw_fab_batch(mf::JlMultiFab)::Vector{_CFabBatchEntry}
    nloc = Int(local_size(mf))
    buf = Vector{_CFabBatchEntry}(undef, max(1, nloc))
    n = Int(@ccall $(_FN_MF_BATCH_FILL[])(mf.cpp_object::Ptr{Cvoid}, buf::Ptr{_CFabBatchEntry}, Int32(length(buf))::Int32)::Int32)
    if n > length(buf)
        resize!(buf, n)
        @ccall $(_FN_MF_BATCH_FILL[])(mf.cpp_object::Ptr{Cvoid}, buf::Ptr{_CFabBatchEntry}, Int32(n)::Int32)::Int32
    else
        resize!(buf, n)
    end
    return buf
end

function _collect_raw_fab_batch(imf::JliMultiFab)::Vector{_CFabBatchEntry}
    nloc = Int(local_size(imf))
    buf = Vector{_CFabBatchEntry}(undef, max(1, nloc))
    n = Int(@ccall $(_FN_IMF_BATCH_FILL[])(imf.cpp_object::Ptr{Cvoid}, buf::Ptr{_CFabBatchEntry}, Int32(length(buf))::Int32)::Int32)
    if n > length(buf)
        resize!(buf, n)
        @ccall $(_FN_IMF_BATCH_FILL[])(imf.cpp_object::Ptr{Cvoid}, buf::Ptr{_CFabBatchEntry}, Int32(n)::Int32)::Int32
    else
        resize!(buf, n)
    end
    return buf
end

"""
    batched_mf_descriptor(mf::Union{JlMultiFab, JliMultiFab}) -> BatchedMFDescriptor

Build a [`BatchedMFDescriptor`](@ref) over all local FABs of `mf`. When `is_device_accessible(mf)`
is `true` and `CUDA.jl` is loaded, `entries` is uploaded as a `CuVector` of `OffsetDeviceArray4`
views; on CPU builds, `entries` is a host `Vector` of `Array4View` entries.
"""
function batched_mf_descriptor(mf::JlMultiFab)
    if is_device_accessible(mf)
        return _gpu_batched_mf_descriptor(mf)
    end
    raw = _collect_raw_fab_batch(mf)
    return _host_batched_mf_descriptor(AMREX_REAL_TYPE, raw)
end

function batched_mf_descriptor(imf::JliMultiFab)
    if is_device_accessible(imf)
        return _gpu_batched_mf_descriptor(imf)
    end
    raw = _collect_raw_fab_batch(imf)
    return _host_batched_mf_descriptor(Int32, raw)
end

function _host_batched_mf_descriptor(::Type{T}, raw::Vector{_CFabBatchEntry}) where {T}
    entries = Vector{FabBatchEntry{T, Array4View{T}}}(undef, length(raw))
    mx = Int32(0)
    my = Int32(0)
    mz = Int32(0)
    @inbounds for idx in eachindex(raw)
        e = raw[idx]
        view = Array4View{T}(
            Ptr{T}(e.ptr),
            (Int(e.fab_lo0), Int(e.fab_lo1), Int(e.fab_lo2)),
            (Int(e.fab_nx), Int(e.fab_ny), Int(e.fab_nz), Int(e.ncomp)),
        )
        entries[idx] = FabBatchEntry{T, Array4View{T}}(
            view,
            (e.valid_lo0, e.valid_lo1, e.valid_lo2),
            (e.valid_nx, e.valid_ny, e.valid_nz),
            e.gid,
        )
        e.valid_nx > mx && (mx = e.valid_nx)
        e.valid_ny > my && (my = e.valid_ny)
        e.valid_nz > mz && (mz = e.valid_nz)
    end
    return BatchedMFDescriptor{T, Array4View{T}, Vector{FabBatchEntry{T, Array4View{T}}}}(
        entries, (mx, my, mz), length(entries),
    )
end

# Extension hooks implemented by AMReXCUDAExt when CUDA.jl is loaded
function device_array4 end
function device_iarray4 end
function device_soa_views end
function device_bin_views end
function sync_julia_stream! end
function with_julia_stream end

function _gpu_batched_mf_descriptor(::Any)
    error("Device-accessible MultiFab requires `using CUDA` (AMReXCUDAExt) to construct a GPU BatchedMFDescriptor.")
end
