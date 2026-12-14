# ============================================================================
# Plotfile, HDF5 & VisMF Checkpoint/Restart High-Level Wrappers
# ============================================================================

@inline _amrex_path(p::AbstractString)::String =
    Sys.iswindows() ? replace(String(p), '\\' => '/') : String(p)

function _ensure_plotfile_parent_dir(filename::AbstractString)
    parent = Base.dirname(abspath(String(filename)))
    if amrex_initialized() && parallel_nprocs() > 1
        if parallel_ioprocessor()
            mkpath(parent)
        end
        parallel_barrier()
    else
        mkpath(parent)
    end
    return nothing
end

function _stage_multilevel_plotfile!(
        mfs::AbstractVector{<:JlMultiFab},
        geoms::AbstractVector{<:JlGeometry},
        step::Union{Integer, AbstractVector{<:Integer}},
        ref_ratio::Union{NTuple{3, Integer}, AbstractVector{<:NTuple{3, Integer}}}
    )
    nlevs = length(mfs)
    length(geoms) == nlevs || throw(DimensionMismatch("length(mfs) == $nlevs != length(geoms) == $(length(geoms))"))
    plotfile_stage_clear!()
    for l in 1:nlevs
        st = step isa Integer ? Int32(step) : Int32(step[l])
        if l < nlevs
            rr = ref_ratio isa Tuple ? ref_ratio : ref_ratio[l]
            plotfile_stage_push_level!(mfs[l], geoms[l], st, Int32(rr[1]), Int32(rr[2]), Int32(rr[3]))
        else
            plotfile_stage_push_level!(mfs[l], geoms[l], st, Int32(0), Int32(0), Int32(0))
        end
    end
    return nothing
end

"""
    write_plotfile(filename::AbstractString, mf::JlMultiFab, geom::JlGeometry;
                   varnames::Vector{String}=String[], time::Real=0.0, step::Integer=0)

Write a single-level AMReX plotfile.
"""
function write_plotfile(
        filename::AbstractString, mf::JlMultiFab, geom::JlGeometry;
        varnames::Vector{String} = String[], time::Real = 0.0, step::Integer = 0
    )
    _ensure_plotfile_parent_dir(filename)
    csv = join(varnames, ",")
    write_single_level_plotfile(_amrex_path(filename), mf, csv, geom, Float64(time), Int32(step))
    return filename
end

"""
    write_plotfile(filename::AbstractString,
                   mfs::AbstractVector{<:JlMultiFab},
                   geoms::AbstractVector{<:JlGeometry};
                   varnames::Vector{String}=String[], time::Real=0.0,
                   step::Union{Integer, AbstractVector{<:Integer}}=0,
                   ref_ratio::Union{NTuple{3, Integer}, AbstractVector{<:NTuple{3, Integer}}}=(2, 2, 2))

Write an arbitrary `N`-level (`N >= 1`) AMReX plotfile into a single hierarchy directory `filename`
containing `Level_0` through `Level_{N-1}`.
"""
function write_plotfile(
        filename::AbstractString,
        mfs::AbstractVector{<:JlMultiFab},
        geoms::AbstractVector{<:JlGeometry};
        varnames::Vector{String} = String[], time::Real = 0.0,
        step::Union{Integer, AbstractVector{<:Integer}} = 0,
        ref_ratio::Union{NTuple{3, Integer}, AbstractVector{<:NTuple{3, Integer}}} = (2, 2, 2)
    )
    isempty(mfs) && throw(ArgumentError("mfs must not be empty"))
    _ensure_plotfile_parent_dir(filename)
    csv = join(varnames, ",")
    if length(mfs) == 1
        st = step isa Integer ? Int32(step) : Int32(step[1])
        write_single_level_plotfile(_amrex_path(filename), mfs[1], csv, geoms[1], Float64(time), st)
    else
        _stage_multilevel_plotfile!(mfs, geoms, step, ref_ratio)
        write_staged_multilevel_plotfile(_amrex_path(filename), csv, Float64(time))
    end
    return filename
end

"""
    write_plotfile(filename::AbstractString,
                   mfs::AbstractVector{<:JlMultiFab},
                   amr::JlAmrCore;
                   varnames::AbstractVector{<:AbstractString}=String[],
                   time::Real=0.0,
                   step::Union{Integer, AbstractVector{<:Integer}}=0)

Write a single-level or multi-level AMReX plotfile for `mfs` using geometry and
refinement ratios from `amr`.
"""
function write_plotfile(
        filename::AbstractString,
        mfs::AbstractVector{<:JlMultiFab},
        amr::JlAmrCore;
        varnames::AbstractVector{<:AbstractString} = String[],
        time::Real = 0.0,
        step::Union{Integer, AbstractVector{<:Integer}} = 0,
    )
    nlev = length(mfs)
    geoms = [geometry(amr, lev) for lev in 0:(nlev - 1)]
    vnames = String.(varnames)
    if nlev == 1
        st = step isa Integer ? Int(step) : Int(step[1])
        return write_plotfile(filename, mfs[1], geoms[1]; varnames = vnames, time = time, step = st)
    else
        rrs = [ref_ratio_tuple(amr, lev) for lev in 0:(nlev - 2)]
        return write_plotfile(filename, mfs, geoms; varnames = vnames, time = time, step = step, ref_ratio = rrs)
    end
end

@inline function _require_hdf5()
    has_hdf5() || throw(
        ErrorException(
            "AMReX was built without HDF5 support (`AMREX_USE_HDF5` is disabled on this platform).",
        ),
    )
    return nothing
end

"""
    write_plotfile_hdf5(filename::AbstractString, mf::JlMultiFab, geom::JlGeometry;
                        varnames::Vector{String}=String[], time::Real=0.0, step::Integer=0,
                        compression::AbstractString="None@0")

Write a single-level HDF5-backed AMReX plotfile (`WriteSingleLevelPlotfileHDF5`).
"""
function write_plotfile_hdf5(
        filename::AbstractString, mf::JlMultiFab, geom::JlGeometry;
        varnames::Vector{String} = String[], time::Real = 0.0, step::Integer = 0,
        compression::AbstractString = "None@0"
    )
    _require_hdf5()
    _ensure_plotfile_parent_dir(filename)
    csv = join(varnames, ",")
    write_single_level_plotfile_hdf5(_amrex_path(filename), mf, csv, geom, Float64(time), Int32(step), String(compression))
    return filename
end

"""
    write_plotfile_hdf5(filename::AbstractString,
                        mfs::AbstractVector{<:JlMultiFab},
                        geoms::AbstractVector{<:JlGeometry};
                        varnames::Vector{String}=String[], time::Real=0.0,
                        step::Union{Integer, AbstractVector{<:Integer}}=0,
                        ref_ratio::Union{NTuple{3, Integer}, AbstractVector{<:NTuple{3, Integer}}}=(2, 2, 2),
                        compression::AbstractString="None@0")

Write an arbitrary `N`-level (`N >= 1`) HDF5-backed AMReX plotfile (`WriteMultiLevelPlotfileHDF5`).
"""
function write_plotfile_hdf5(
        filename::AbstractString,
        mfs::AbstractVector{<:JlMultiFab},
        geoms::AbstractVector{<:JlGeometry};
        varnames::Vector{String} = String[], time::Real = 0.0,
        step::Union{Integer, AbstractVector{<:Integer}} = 0,
        ref_ratio::Union{NTuple{3, Integer}, AbstractVector{<:NTuple{3, Integer}}} = (2, 2, 2),
        compression::AbstractString = "None@0"
    )
    _require_hdf5()
    isempty(mfs) && throw(ArgumentError("mfs must not be empty"))
    _ensure_plotfile_parent_dir(filename)
    csv = join(varnames, ",")
    if length(mfs) == 1
        st = step isa Integer ? Int32(step) : Int32(step[1])
        write_single_level_plotfile_hdf5(_amrex_path(filename), mfs[1], csv, geoms[1], Float64(time), st, String(compression))
    else
        _stage_multilevel_plotfile!(mfs, geoms, step, ref_ratio)
        write_staged_multilevel_plotfile_hdf5(_amrex_path(filename), csv, Float64(time), String(compression))
    end
    return filename
end

"""
    write_plotfile_hdf5(pc::JlParticleContainer, dir::AbstractString, name::AbstractString="particles";
                        compression::AbstractString="None@0")

Write particle plotfile data in HDF5 format (`ParticleContainer::WritePlotFileHDF5`).
"""
function write_plotfile_hdf5(
        pc::JlParticleContainer, dir::AbstractString, name::AbstractString = "particles";
        compression::AbstractString = "None@0"
    )
    _require_hdf5()
    write_plotfile_hdf5(pc, _amrex_path(dir), String(name), String(compression))
    return dir
end

"""
    checkpoint_hdf5(pc::JlParticleContainer, dir::AbstractString, name::AbstractString="particles";
                    compression::AbstractString="None@0")

Write a particle checkpoint in HDF5 format (`ParticleContainer::CheckpointHDF5`).
"""
function checkpoint_hdf5(
        pc::JlParticleContainer, dir::AbstractString, name::AbstractString = "particles";
        compression::AbstractString = "None@0"
    )
    _require_hdf5()
    checkpoint_hdf5(pc, _amrex_path(dir), String(name), String(compression))
    return dir
end

function write_plotfile(pc::JlParticleContainer, dir::AbstractString, name::AbstractString)
    sdir = CxxWrap.StdString(_amrex_path(dir))
    sname = CxxWrap.StdString(String(name))
    GC.@preserve sdir sname begin
        return write_plotfile(pc, CxxWrap.ConstCxxRef(sdir), CxxWrap.ConstCxxRef(sname))
    end
end
write_plotfile(pc::JlParticleContainer, dir::AbstractString) = write_plotfile(pc, dir, "particles")

function checkpoint(pc::JlParticleContainer, dir::AbstractString, name::AbstractString)
    sdir = CxxWrap.StdString(_amrex_path(dir))
    sname = CxxWrap.StdString(String(name))
    GC.@preserve sdir sname begin
        return checkpoint(pc, CxxWrap.ConstCxxRef(sdir), CxxWrap.ConstCxxRef(sname))
    end
end
checkpoint(pc::JlParticleContainer, dir::AbstractString) = checkpoint(pc, dir, "particles")

"""
    restart!(pc::JlParticleContainer, dir::AbstractString, name::AbstractString="particles")

Restart particles in `pc` from an AMReX particle checkpoint directory `joinpath(dir, name)`.
"""
function restart!(pc::JlParticleContainer, dir::AbstractString, name::AbstractString)
    sdir = CxxWrap.StdString(_amrex_path(dir))
    sname = CxxWrap.StdString(String(name))
    GC.@preserve sdir sname begin
        return restart!(pc, CxxWrap.ConstCxxRef(sdir), CxxWrap.ConstCxxRef(sname))
    end
end
restart!(pc::JlParticleContainer, dir::AbstractString) = restart!(pc, dir, "particles")

"""
    restart_hdf5!(pc::JlParticleContainer, dir::AbstractString, name::AbstractString="particles")

Restart particles in `pc` from an HDF5 particle checkpoint in `dir`.
"""
function restart_hdf5!(pc::JlParticleContainer, dir::AbstractString, name::AbstractString)
    _require_hdf5()
    sdir = CxxWrap.StdString(_amrex_path(dir))
    sname = CxxWrap.StdString(String(name))
    GC.@preserve sdir sname begin
        return restart_hdf5!(pc, CxxWrap.ConstCxxRef(sdir), CxxWrap.ConstCxxRef(sname))
    end
end
restart_hdf5!(pc::JlParticleContainer, dir::AbstractString) = restart_hdf5!(pc, dir, "particles")

"""
    vismf_write(mf::JlMultiFab, name::AbstractString) -> Int64

Write `mf` to a `VisMF` checkpoint at `name`, creating parent directories if needed.
"""
function vismf_write(mf::JlMultiFab, name::AbstractString)
    _ensure_plotfile_parent_dir(name)
    s = CxxWrap.StdString(_amrex_path(name))
    GC.@preserve s begin
        return vismf_write(mf, CxxWrap.ConstCxxRef(s))
    end
end

"""
    vismf_read!(mf::JlMultiFab, name::AbstractString)

Read a `VisMF` checkpoint from `name` into `mf`.
"""
function vismf_read!(mf::JlMultiFab, name::AbstractString)
    s = CxxWrap.StdString(_amrex_path(name))
    GC.@preserve s begin
        return vismf_read!(mf, CxxWrap.ConstCxxRef(s))
    end
end

"""
    vismf_exist(name::AbstractString) -> Bool

Return `true` if a `VisMF` checkpoint exists at `name`.
"""
function vismf_exist(name::AbstractString)
    s = CxxWrap.StdString(_amrex_path(name))
    GC.@preserve s begin
        return vismf_exist(CxxWrap.ConstCxxRef(s))
    end
end
