module AMReXKrylovExt

using AMReX: GenericMPIDistVector, _mpi_sum
using Krylov: Krylov

Krylov.kdot(n::Integer, x::GenericMPIDistVector{T}, y::GenericMPIDistVector{T}) where {T <: AbstractFloat} =
    _mpi_sum(Krylov.kdot(n, x.data, y.data))
Krylov.knorm(n::Integer, x::GenericMPIDistVector{T}) where {T <: AbstractFloat} =
    sqrt(_mpi_sum(Krylov.kdot(n, x.data, x.data)))
Krylov.kaxpy!(n::Integer, s::T, x::GenericMPIDistVector{T}, y::GenericMPIDistVector{T}) where {T <: AbstractFloat} =
    (Krylov.kaxpy!(n, s, x.data, y.data); y)
Krylov.kaxpby!(n::Integer, s::T, x::GenericMPIDistVector{T}, t::T, y::GenericMPIDistVector{T}) where {T <: AbstractFloat} =
    (Krylov.kaxpby!(n, s, x.data, t, y.data); y)
Krylov.kscal!(n::Integer, s::T, x::GenericMPIDistVector{T}) where {T <: AbstractFloat} =
    (Krylov.kscal!(n, s, x.data); x)
Krylov.kcopy!(n::Integer, y::GenericMPIDistVector{T}, x::GenericMPIDistVector{T}) where {T <: AbstractFloat} =
    (Krylov.kcopy!(n, y.data, x.data); y)
Krylov.kfill!(x::GenericMPIDistVector{T}, val::T) where {T <: AbstractFloat} =
    (Krylov.kfill!(x.data, val); x)
Krylov.kdiv!(n::Integer, x::GenericMPIDistVector{T}, s::T) where {T <: AbstractFloat} =
    (Krylov.kdiv!(n, x.data, s); x)

end # module AMReXKrylovExt
