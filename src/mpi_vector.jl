"""
    GenericMPIDistVector{T <: AbstractFloat, V <: AbstractVector{T}} <: AbstractVector{T}
    MPIDistVector

MPI-distributed floating-point vector adapter for `LinearAlgebra` and `Krylov.jl` (via
`AMReXKrylovExt`). `MPIDistVector` is a concrete alias for
`GenericMPIDistVector{Float64, Vector{Float64}}`. Elementwise operations and fused broadcasts
delegate directly to `v.data` (preserving GPU execution on `CuVector` with zero scalar
indexing), while inner products (`LinearAlgebra.dot`, `LinearAlgebra.norm`, `Krylov.kdot`,
`Krylov.knorm`) accumulate across AMReX's MPI communicator via `parallel_reduce_sum_real`.
"""
struct GenericMPIDistVector{T <: AbstractFloat, V <: AbstractVector{T}} <: AbstractVector{T}
    data::V
end

const MPIDistVector = GenericMPIDistVector{Float64, Vector{Float64}}

function GenericMPIDistVector{T, V}(::UndefInitializer, n::Integer) where {T <: AbstractFloat, V <: AbstractVector{T}}
    return GenericMPIDistVector{T, V}(V(undef, n))
end
GenericMPIDistVector(::UndefInitializer, n::Integer) = GenericMPIDistVector(Vector{Float64}(undef, n))
GenericMPIDistVector{T}(::UndefInitializer, n::Integer) where {T <: AbstractFloat} = GenericMPIDistVector(Vector{T}(undef, n))

Base.size(v::GenericMPIDistVector) = size(v.data)
Base.length(v::GenericMPIDistVector) = length(v.data)
Base.axes(v::GenericMPIDistVector) = axes(v.data)
Base.IndexStyle(::Type{GenericMPIDistVector{T, V}}) where {T, V} = Base.IndexStyle(V)
Base.@propagate_inbounds Base.getindex(v::GenericMPIDistVector, i::Int) = v.data[i]
Base.@propagate_inbounds Base.setindex!(v::GenericMPIDistVector, x, i::Int) = (v.data[i] = x)
Base.similar(v::GenericMPIDistVector, ::Type{S}, dims::Dims{1}) where {S <: AbstractFloat} =
    GenericMPIDistVector(similar(v.data, S, dims))
Base.similar(v::GenericMPIDistVector, ::Type{S}, dims::Dims) where {S} = similar(v.data, S, dims)
Base.copy(v::GenericMPIDistVector) = GenericMPIDistVector(copy(v.data))
Base.copyto!(dst::GenericMPIDistVector, src::GenericMPIDistVector) = (copyto!(dst.data, src.data); dst)
Base.copyto!(dst::GenericMPIDistVector, src::AbstractVector) = (copyto!(dst.data, src); dst)
Base.fill!(v::GenericMPIDistVector, x) = (fill!(v.data, x); v)

struct MPIDistBroadcastStyle{S <: Base.Broadcast.BroadcastStyle} <: Base.Broadcast.AbstractArrayStyle{1} end

Base.Broadcast.BroadcastStyle(::Type{GenericMPIDistVector{T, V}}) where {T, V} =
    MPIDistBroadcastStyle{typeof(Base.Broadcast.BroadcastStyle(V))}()

Base.Broadcast.BroadcastStyle(
    s::MPIDistBroadcastStyle{S}, ::Base.Broadcast.DefaultArrayStyle{0},
) where {S} = s

function Base.Broadcast.BroadcastStyle(
        ::MPIDistBroadcastStyle{S}, other::Base.Broadcast.DefaultArrayStyle{1},
    ) where {S}
    combined = Base.Broadcast.BroadcastStyle(S(), other)
    return MPIDistBroadcastStyle{typeof(combined)}()
end

Base.Broadcast.BroadcastStyle(
    ::MPIDistBroadcastStyle{S1}, ::MPIDistBroadcastStyle{S2},
) where {S1, S2} = MPIDistBroadcastStyle{typeof(Base.Broadcast.BroadcastStyle(S1(), S2()))}()

function Base.Broadcast.BroadcastStyle(
        ::MPIDistBroadcastStyle{S}, other::Base.Broadcast.AbstractArrayStyle{N},
    ) where {S, N}
    combined = Base.Broadcast.BroadcastStyle(S(), other)
    return N <= 1 ? MPIDistBroadcastStyle{typeof(combined)}() : combined
end

@inline _unwrap_mpi_arg(x::GenericMPIDistVector) = x.data
@inline _unwrap_mpi_arg(x) = x
@inline function _unwrap_mpi_arg(bc::Base.Broadcast.Broadcasted{MPIDistBroadcastStyle{S}}) where {S}
    return Base.Broadcast.Broadcasted{S}(bc.f, map(_unwrap_mpi_arg, bc.args), bc.axes)
end
@inline function _unwrap_mpi_arg(bc::Base.Broadcast.Broadcasted{Style}) where {Style}
    return Base.Broadcast.Broadcasted{Style}(bc.f, map(_unwrap_mpi_arg, bc.args), bc.axes)
end

@inline function Base.similar(
        bc::Base.Broadcast.Broadcasted{MPIDistBroadcastStyle{S}},
        ::Type{ElType},
    ) where {S, ElType}
    unwrapped = _unwrap_mpi_arg(bc)
    buf = Base.similar(unwrapped, ElType)
    if ElType <: AbstractFloat && ndims(buf) == 1
        return GenericMPIDistVector(buf)
    end
    return buf
end

@inline function Base.copy(bc::Base.Broadcast.Broadcasted{MPIDistBroadcastStyle{S}}) where {S}
    res = Base.copy(_unwrap_mpi_arg(bc))
    return (eltype(res) <: AbstractFloat && res isa AbstractVector) ? GenericMPIDistVector(res) : res
end

@inline function Base.copyto!(
        dest::GenericMPIDistVector,
        bc::Base.Broadcast.Broadcasted{MPIDistBroadcastStyle{S}},
    ) where {S}
    Base.copyto!(dest.data, _unwrap_mpi_arg(bc))
    return dest
end

@inline function Base.copyto!(
        dest::GenericMPIDistVector,
        bc::Base.Broadcast.Broadcasted{Nothing},
    )
    Base.copyto!(dest.data, _unwrap_mpi_arg(bc))
    return dest
end

@inline function Base.copyto!(
        dest::GenericMPIDistVector,
        bc::Base.Broadcast.Broadcasted,
    )
    Base.copyto!(dest.data, _unwrap_mpi_arg(bc))
    return dest
end

@inline function _mpi_sum(x::T)::T where {T <: AbstractFloat}
    return parallel_nprocs() > 1 ? T(parallel_reduce_sum_real(Float64(x))) : x
end

LinearAlgebra.dot(a::GenericMPIDistVector, b::GenericMPIDistVector) = _mpi_sum(dot(a.data, b.data))
LinearAlgebra.norm(a::GenericMPIDistVector) = sqrt(_mpi_sum(dot(a.data, a.data)))
