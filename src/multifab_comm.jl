# ----------------------------------------------------------------------------
# Pure-Julia ParallelAddPlan, parallel_add!, and override_sync!
# ----------------------------------------------------------------------------

struct _PAddLocalItem
    src_gid::Int32
    dst_gid::Int32
    src_lo::NTuple{3, Int}
    dst_lo::NTuple{3, Int}
    len::NTuple{3, Int}
end

struct _PAddRemoteItem
    gid::Int32
    lo::NTuple{3, Int}
    len::NTuple{3, Int}
end

"""
    ParallelAddPlan

Reusable communication plan for pure-Julia MPI-safe [`parallel_add!`](@ref) between two
`JlMultiFab` layouts (supporting arbitrary overlapping ghost halos and periodic wrap-around).
"""
mutable struct ParallelAddPlan
    const local_items::Vector{_PAddLocalItem}
    const send_ranks::Vector{Int32}
    const send_items::Vector{Vector{_PAddRemoteItem}}
    const send_npts::Vector{Int}
    const recv_ranks::Vector{Int32}
    const recv_items::Vector{Vector{_PAddRemoteItem}}
    const recv_npts::Vector{Int}
    const send_bufs::Vector{Vector{Float64}}
    const recv_bufs::Vector{Vector{Float64}}
    const reqs::MPIRequestBuffer
end

function _box_array_grown_bounds(ba::JlBoxArray, ng::NTuple{3, Int})
    n = Int(size(ba))
    los = Vector{NTuple{3, Int}}(undef, n)
    his = Vector{NTuple{3, Int}}(undef, n)
    for b in 1:n
        bx = get_box(ba, Int32(b - 1))
        binfo = @ccall $(_FN_BOX_BOUNDS[])(bx.cpp_object::Ptr{Cvoid})::_CBoxBounds
        @inbounds begin
            los[b] = (Int(binfo.lo0) - ng[1], Int(binfo.lo1) - ng[2], Int(binfo.lo2) - ng[3])
            his[b] = (Int(binfo.hi0) + ng[1], Int(binfo.hi1) + ng[2], Int(binfo.hi2) + ng[3])
        end
    end
    return los, his
end

"""
    build_parallel_add_plan(dst_ba, dst_dm, src_ba, src_dm, geom; snghost=0, dnghost=0) -> ParallelAddPlan

Precompute the deterministic local and MPI point-to-point intersection schedule for summing
`src` (grown by `snghost`) into `dst` (grown by `dnghost`) with periodic wrap-around from `geom`.
"""
function build_parallel_add_plan(
        dst_ba::JlBoxArray,
        dst_dm::JlDistributionMapping,
        src_ba::JlBoxArray,
        src_dm::JlDistributionMapping,
        geom::JlGeometry;
        snghost::Union{Integer, NTuple{3, Integer}} = 0,
        dnghost::Union{Integer, NTuple{3, Integer}} = 0,
    )::ParallelAddPlan
    sg = snghost isa Integer ? (Int(snghost), Int(snghost), Int(snghost)) : Int.(snghost)
    dg = dnghost isa Integer ? (Int(dnghost), Int(dnghost), Int(dnghost)) : Int.(dnghost)
    nsrc = Int(size(src_ba))
    ndst = Int(size(dst_ba))
    if nsrc == 0 || ndst == 0
        return ParallelAddPlan(
            _PAddLocalItem[], Int32[], Vector{_PAddRemoteItem}[], Int[],
            Int32[], Vector{_PAddRemoteItem}[], Int[],
            Vector{Float64}[], Vector{Float64}[], MPIRequestBuffer(0),
        )
    end

    src_los, src_his = _box_array_grown_bounds(src_ba, sg)
    dst_los, dst_his = _box_array_grown_bounds(dst_ba, dg)
    src_ranks = Int32[Int32(get_rank(src_dm, Int64(b - 1))) for b in 1:nsrc]
    dst_ranks = Int32[Int32(get_rank(dst_dm, Int64(b - 1))) for b in 1:ndst]
    my_rank = Int32(parallel_myproc())

    dom = domain(geom)
    drx, dry, drz = bounds(dom)
    dom_len = (Base.length(drx), Base.length(dry), Base.length(drz))
    smin = (
        minimum(lo -> lo[1], src_los),
        minimum(lo -> lo[2], src_los),
        minimum(lo -> lo[3], src_los),
    )
    smax = (
        maximum(hi -> hi[1], src_his),
        maximum(hi -> hi[2], src_his),
        maximum(hi -> hi[3], src_his),
    )
    dmin = (
        minimum(lo -> lo[1], dst_los),
        minimum(lo -> lo[2], dst_los),
        minimum(lo -> lo[3], dst_los),
    )
    dmax = (
        maximum(hi -> hi[1], dst_his),
        maximum(hi -> hi[2], dst_his),
        maximum(hi -> hi[3], dst_his),
    )
    shifts = ntuple(3) do d
        if Bool(is_periodic(geom, Int32(d - 1))) && dom_len[d] > 0
            m_lo = cld(dmin[d] - smax[d], dom_len[d])
            m_hi = fld(dmax[d] - smin[d], dom_len[d])
            m_lo <= m_hi ? [m * dom_len[d] for m in m_lo:m_hi] : Int[]
        else
            [0]
        end
    end
    shx, shy, shz = shifts

    local_items = _PAddLocalItem[]
    send_by_rank = Dict{Int32, Vector{Tuple{Int, Int, Int, _PAddRemoteItem}}}()
    recv_by_rank = Dict{Int32, Vector{Tuple{Int, Int, Int, _PAddRemoteItem}}}()

    shift_idx = 0
    for sz in shz, sy in shy, sx in shx
        shift_idx += 1
        @inbounds for sb in 1:nsrc
            sr = src_ranks[sb]
            s_lo1 = src_los[sb][1] + sx; s_hi1 = src_his[sb][1] + sx
            s_lo2 = src_los[sb][2] + sy; s_hi2 = src_his[sb][2] + sy
            s_lo3 = src_los[sb][3] + sz; s_hi3 = src_his[sb][3] + sz
            for db in 1:ndst
                dr = dst_ranks[db]
                (sr == my_rank || dr == my_rank) || continue
                ilo = max(s_lo1, dst_los[db][1]); ihi = min(s_hi1, dst_his[db][1])
                ilo > ihi && continue
                jlo = max(s_lo2, dst_los[db][2]); jhi = min(s_hi2, dst_his[db][2])
                jlo > jhi && continue
                klo = max(s_lo3, dst_los[db][3]); khi = min(s_hi3, dst_his[db][3])
                klo > khi && continue

                lx = ihi - ilo + 1
                ly = jhi - jlo + 1
                lz = khi - klo + 1
                if sr == my_rank && dr == my_rank
                    push!(
                        local_items,
                        _PAddLocalItem(
                            Int32(sb - 1), Int32(db - 1),
                            (ilo - sx, jlo - sy, klo - sz),
                            (ilo, jlo, klo),
                            (lx, ly, lz),
                        ),
                    )
                elseif sr == my_rank
                    list = get!(() -> Tuple{Int, Int, Int, _PAddRemoteItem}[], send_by_rank, dr)
                    push!(list, (sb, db, shift_idx, _PAddRemoteItem(Int32(sb - 1), (ilo - sx, jlo - sy, klo - sz), (lx, ly, lz))))
                else
                    list = get!(() -> Tuple{Int, Int, Int, _PAddRemoteItem}[], recv_by_rank, sr)
                    push!(list, (sb, db, shift_idx, _PAddRemoteItem(Int32(db - 1), (ilo, jlo, klo), (lx, ly, lz))))
                end
            end
        end
    end

    send_ranks = sort!(collect(keys(send_by_rank)))
    send_items = Vector{Vector{_PAddRemoteItem}}(undef, Base.length(send_ranks))
    send_npts = Vector{Int}(undef, Base.length(send_ranks))
    send_bufs = Vector{Vector{Float64}}(undef, Base.length(send_ranks))
    for (idx, r) in enumerate(send_ranks)
        entries = send_by_rank[r]
        sort!(entries; by = t -> (t[1], t[2], t[3]))
        items = _PAddRemoteItem[e[4] for e in entries]
        send_items[idx] = items
        npts = 0
        for it in items
            npts += it.len[1] * it.len[2] * it.len[3]
        end
        send_npts[idx] = npts
        send_bufs[idx] = Float64[]
    end

    recv_ranks = sort!(collect(keys(recv_by_rank)))
    recv_items = Vector{Vector{_PAddRemoteItem}}(undef, Base.length(recv_ranks))
    recv_npts = Vector{Int}(undef, Base.length(recv_ranks))
    recv_bufs = Vector{Vector{Float64}}(undef, Base.length(recv_ranks))
    for (idx, r) in enumerate(recv_ranks)
        entries = recv_by_rank[r]
        sort!(entries; by = t -> (t[1], t[2], t[3]))
        items = _PAddRemoteItem[e[4] for e in entries]
        recv_items[idx] = items
        npts = 0
        for it in items
            npts += it.len[1] * it.len[2] * it.len[3]
        end
        recv_npts[idx] = npts
        recv_bufs[idx] = Float64[]
    end

    nreq = Base.length(send_ranks) + Base.length(recv_ranks)
    return ParallelAddPlan(
        local_items, send_ranks, send_items, send_npts,
        recv_ranks, recv_items, recv_npts, send_bufs, recv_bufs,
        MPIRequestBuffer(nreq),
    )
end

function _build_local_view_map(mf::JlMultiFab)
    views = Dict{Int32, Array4View{AMREX_REAL_TYPE}}()
    each_fab(mf) do mfi, _, arr
        views[index(mfi)] = arr
    end
    return views
end

function _validate_padd_rect(
        views::Dict{Int32, Array4View{AMREX_REAL_TYPE}},
        gid::Int32,
        lo::NTuple{3, Int},
        len::NTuple{3, Int},
    )::Bool
    haskey(views, gid) || return false
    arr = views[gid]
    @inbounds for d in 1:3
        ax = axes(arr, d)
        (lo[d] >= first(ax) && lo[d] + len[d] - 1 <= last(ax)) || return false
    end
    return true
end

function _validate_padd_plan_bounds(
        src_views::Dict{Int32, Array4View{AMREX_REAL_TYPE}},
        dst_views::Dict{Int32, Array4View{AMREX_REAL_TYPE}},
        plan::ParallelAddPlan,
    )
    local_bad = Int64(0)
    for it in plan.local_items
        if !_validate_padd_rect(src_views, it.src_gid, it.src_lo, it.len) ||
                !_validate_padd_rect(dst_views, it.dst_gid, it.dst_lo, it.len)
            local_bad = Int64(1)
            break
        end
    end
    if local_bad == 0
        for items in plan.send_items, it in items
            if !_validate_padd_rect(src_views, it.gid, it.lo, it.len)
                local_bad = Int64(1)
                break
            end
            local_bad != 0 && break
        end
    end
    if local_bad == 0
        for items in plan.recv_items, it in items
            if !_validate_padd_rect(dst_views, it.gid, it.lo, it.len)
                local_bad = Int64(1)
                break
            end
            local_bad != 0 && break
        end
    end
    global_bad = parallel_nprocs() > 1 ? parallel_reduce_sum_long(local_bad) : local_bad
    if global_bad > 0
        throw(BoundsError("parallel_add! plan rectangle out of bounds for supplied MultiFab FAB axes"))
    end
    return nothing
end

function _parallel_add_host!(
        dst::JlMultiFab,
        src::JlMultiFab,
        plan::ParallelAddPlan,
        sc::Int,
        dc::Int,
        nc::Int,
        tag::Integer,
    )
    nrecv = Base.length(plan.recv_ranks)
    nsend = Base.length(plan.send_ranks)
    do_mpi = (parallel_nprocs() > 1) && (nrecv > 0 || nsend > 0)
    req_idx = 0

    GC.@preserve dst src begin
        src_views = _build_local_view_map(src)
        dst_views = _build_local_view_map(dst)
        _validate_padd_plan_bounds(src_views, dst_views, plan)

        if do_mpi
            ensure_requests!(plan.reqs, nrecv + nsend)
            for r in 1:nrecv
                buf = plan.recv_bufs[r]
                need = plan.recv_npts[r] * nc
                Base.length(buf) == need || resize!(buf, need)
                req_idx += 1
                parallel_irecv!(buf, plan.recv_ranks[r], tag, plan.reqs, req_idx; n = need)
            end
            for r in 1:nsend
                buf = plan.send_bufs[r]
                need = plan.send_npts[r] * nc
                Base.length(buf) == need || resize!(buf, need)
                pos = 0
                @inbounds for it in plan.send_items[r]
                    s_arr = src_views[it.gid]
                    slo1, slo2, slo3 = it.lo
                    lx, ly, lz = it.len
                    for c in 1:nc
                        cs = sc + c
                        for dk in 0:(lz - 1), dj in 0:(ly - 1), di in 0:(lx - 1)
                            pos += 1
                            buf[pos] = Float64(s_arr[slo1 + di, slo2 + dj, slo3 + dk, cs])
                        end
                    end
                end
                req_idx += 1
                parallel_isend!(buf, plan.send_ranks[r], tag, plan.reqs, req_idx; n = need)
            end
        end

        @inbounds for it in plan.local_items
            s_arr = src_views[it.src_gid]
            d_arr = dst_views[it.dst_gid]
            slo1, slo2, slo3 = it.src_lo
            dlo1, dlo2, dlo3 = it.dst_lo
            lx, ly, lz = it.len
            for c in 1:nc
                cs = sc + c
                cd = dc + c
                for dk in 0:(lz - 1), dj in 0:(ly - 1), di in 0:(lx - 1)
                    d_arr[dlo1 + di, dlo2 + dj, dlo3 + dk, cd] += s_arr[slo1 + di, slo2 + dj, slo3 + dk, cs]
                end
            end
        end

        if do_mpi
            parallel_waitall!(plan.reqs, req_idx)
            for r in 1:nrecv
                buf = plan.recv_bufs[r]
                pos = 0
                @inbounds for it in plan.recv_items[r]
                    d_arr = dst_views[it.gid]
                    dlo1, dlo2, dlo3 = it.lo
                    lx, ly, lz = it.len
                    for c in 1:nc
                        cd = dc + c
                        for dk in 0:(lz - 1), dj in 0:(ly - 1), di in 0:(lx - 1)
                            pos += 1
                            d_arr[dlo1 + di, dlo2 + dj, dlo3 + dk, cd] += AMREX_REAL_TYPE(buf[pos])
                        end
                    end
                end
            end
        end
    end
    return dst
end

"""
    parallel_add!(dst::JlMultiFab, src::JlMultiFab, plan::ParallelAddPlan;
                  scomp=0, dcomp=0, ncomp=n_comp(dst), tag=9100)
    parallel_add!(dst::JlMultiFab, src::JlMultiFab, geom::JlGeometry;
                  scomp=0, dcomp=0, ncomp=n_comp(dst), snghost=0, dnghost=0, tag=9100)

MPI-safe additive accumulation `dst += src` across arbitrary `BoxArray` and `DistributionMapping`
layouts with overlapping source/destination ghost halos and periodic wrap-around (mirrors
AMReX `MultiFab::ParallelAdd`). On non-host-accessible GPU MultiFabs, automatically stages
through pinned host memory.
"""
function parallel_add!(
        dst::JlMultiFab,
        src::JlMultiFab,
        plan::ParallelAddPlan;
        scomp::Integer = 0,
        dcomp::Integer = 0,
        ncomp::Integer = Int(n_comp(dst)),
        tag::Integer = 9100,
    )
    sc = Int(scomp)
    dc = Int(dcomp)
    nc = Int(ncomp)
    (0 <= sc && sc + nc <= Int(n_comp(src))) ||
        throw(BoundsError("parallel_add! scomp=$sc, ncomp=$nc out of bounds for src with $(n_comp(src)) components"))
    (0 <= dc && dc + nc <= Int(n_comp(dst))) ||
        throw(BoundsError("parallel_add! dcomp=$dc, ncomp=$nc out of bounds for dst with $(n_comp(dst)) components"))
    nc == 0 && return dst

    src_host = is_host_accessible(src)
    dst_host = is_host_accessible(dst)
    if src_host && dst_host
        is_gpu_build() && sync_amrex_gpu_stream!()
        return _parallel_add_host!(dst, src, plan, sc, dc, nc, tag)
    end

    h_src = if src_host
        src
    else
        hs = pinned_multifab(src; ncomp = nc)
        copy_mf_to_host!(hs, src; scomp = sc, dcomp = 0, ncomp = nc, nghost = -1, sync = true)
        hs
    end
    h_dst = if dst_host
        dst
    else
        hd = pinned_multifab(dst; ncomp = nc)
        copy_mf_to_host!(hd, dst; scomp = dc, dcomp = 0, ncomp = nc, nghost = -1, sync = true)
        hd
    end
    sc_eff = src_host ? sc : 0
    dc_eff = dst_host ? dc : 0
    if src_host && is_gpu_build()
        sync_amrex_gpu_stream!()
    end
    if dst_host && is_gpu_build()
        sync_amrex_gpu_stream!()
    end
    _parallel_add_host!(h_dst, h_src, plan, sc_eff, dc_eff, nc, tag)
    if !dst_host
        copy_mf_to_device!(dst, h_dst; scomp = 0, dcomp = dc, ncomp = nc, nghost = -1, sync = true)
    end
    return dst
end

function parallel_add!(
        dst::JlMultiFab,
        src::JlMultiFab,
        geom::JlGeometry;
        scomp::Integer = 0,
        dcomp::Integer = 0,
        ncomp::Integer = Int(n_comp(dst)),
        snghost::Union{Integer, NTuple{3, Integer}} = 0,
        dnghost::Union{Integer, NTuple{3, Integer}} = 0,
        tag::Integer = 9100,
    )
    plan = build_parallel_add_plan(
        box_array(dst), dmap(dst), box_array(src), dmap(src), geom;
        snghost = snghost, dnghost = dnghost,
    )
    return parallel_add!(dst, src, plan; scomp = scomp, dcomp = dcomp, ncomp = ncomp, tag = tag)
end

"""
    override_sync!(mf::JlMultiFab, geom::JlGeometry; icomp=0, ncomp=n_comp(mf))
    override_sync!(mf::JlMultiFab, status_imf::JliMultiFab, is_owner_fn, geom::JlGeometry;
                   icomp=0, ncomp=n_comp(mf))

Synchronize shared nodal values across boxes and periodic boundaries so every box receives the
unique owner's value (mirrors AMReX `MultiFab::OverrideSync`), followed by `fill_boundary!`.
For cell-centered `MultiFab`s, delegates to `fill_boundary!`.
"""
function override_sync!(
        mf::JlMultiFab,
        status_imf::JliMultiFab,
        is_owner_fn::F,
        geom::JlGeometry;
        icomp::Integer = 0,
        ncomp::Integer = Int(n_comp(mf)),
    ) where {F}
    sc = Int(icomp)
    nc = Int(ncomp)
    (0 <= sc && sc + nc <= Int(n_comp(mf))) ||
        throw(BoundsError("override_sync! icomp=$sc, ncomp=$nc out of bounds for mf with $(n_comp(mf)) components"))
    ba = box_array(mf)
    if Int(size(ba)) == 0
        return mf
    end
    bx0 = get_box(ba, Int32(0))
    if !(Bool(is_nodal(bx0, Int32(0))) || Bool(is_nodal(bx0, Int32(1))) || Bool(is_nodal(bx0, Int32(2))))
        fill_boundary_comp!(mf, Int32(sc), Int32(nc), geom)
        return mf
    end
    mf_host = is_host_accessible(mf)
    st_host = is_host_accessible(status_imf)
    if mf_host && st_host
        is_gpu_build() && sync_amrex_gpu_stream!()
        GC.@preserve mf status_imf begin
            each_fab(mf) do mfi, vbx, arr
                st_arr = iarray4(status_imf, mfi)
                rx, ry, rz = bounds(vbx)
                @inbounds for c in (sc + 1):(sc + nc), k in rz, j in ry, i in rx
                    if !is_owner_fn(st_arr[i, j, k, 1])
                        arr[i, j, k, c] = zero(AMREX_REAL_TYPE)
                    end
                end
            end
        end
    else
        h_mf = if mf_host
            mf
        else
            hm = pinned_multifab(mf; ncomp = nc, nghost = 0)
            copy_mf_to_host!(hm, mf; scomp = sc, dcomp = 0, ncomp = nc, nghost = 0, sync = true)
            hm
        end
        h_st = if st_host
            status_imf
        else
            hs = pinned_imultifab(status_imf; ncomp = 1, nghost = 0)
            copy_mf_to_host!(hs, status_imf; scomp = 0, dcomp = 0, ncomp = 1, nghost = 0, sync = true)
            hs
        end
        if (mf_host || st_host) && is_gpu_build()
            sync_amrex_gpu_stream!()
        end
        sc_eff = mf_host ? sc : 0
        GC.@preserve h_mf h_st begin
            each_fab(h_mf) do mfi, vbx, arr
                st_arr = iarray4(h_st, mfi)
                rx, ry, rz = bounds(vbx)
                @inbounds for c in (sc_eff + 1):(sc_eff + nc), k in rz, j in ry, i in rx
                    if !is_owner_fn(st_arr[i, j, k, 1])
                        arr[i, j, k, c] = zero(AMREX_REAL_TYPE)
                    end
                end
            end
        end
        if !mf_host
            copy_mf_to_device!(mf, h_mf; scomp = 0, dcomp = sc, ncomp = nc, nghost = 0, sync = true)
        end
    end
    sum_boundary_comp!(mf, Int32(sc), Int32(nc), Int32(0), Int32(0), geom)
    fill_boundary_comp!(mf, Int32(sc), Int32(nc), geom)
    return mf
end

function override_sync!(
        mf::JlMultiFab,
        geom::JlGeometry;
        icomp::Integer = 0,
        ncomp::Integer = Int(n_comp(mf)),
    )
    sc = Int(icomp)
    nc = Int(ncomp)
    (0 <= sc && sc + nc <= Int(n_comp(mf))) ||
        throw(BoundsError("override_sync! icomp=$sc, ncomp=$nc out of bounds for mf with $(n_comp(mf)) components"))
    ba = box_array(mf)
    nboxes = Int(size(ba))
    nboxes == 0 && return mf
    bx0 = get_box(ba, Int32(0))
    nodal = (
        Bool(is_nodal(bx0, Int32(0))),
        Bool(is_nodal(bx0, Int32(1))),
        Bool(is_nodal(bx0, Int32(2))),
    )
    if !(nodal[1] || nodal[2] || nodal[3])
        fill_boundary_comp!(mf, Int32(sc), Int32(nc), geom)
        return mf
    end

    los, his = _box_array_grown_bounds(ba, (0, 0, 0))
    dom = domain(geom)
    drx, dry, drz = bounds(dom)
    dom_len = (Base.length(drx), Base.length(dry), Base.length(drz))
    bmin = (
        minimum(lo -> lo[1], los),
        minimum(lo -> lo[2], los),
        minimum(lo -> lo[3], los),
    )
    bmax = (
        maximum(hi -> hi[1], his),
        maximum(hi -> hi[2], his),
        maximum(hi -> hi[3], his),
    )
    shifts = ntuple(3) do d
        if Bool(is_periodic(geom, Int32(d - 1))) && dom_len[d] > 0
            m_lo = cld(bmin[d] - bmax[d], dom_len[d])
            m_hi = fld(bmax[d] - bmin[d], dom_len[d])
            m_lo <= m_hi ? [m * dom_len[d] for m in m_lo:m_hi] : Int[]
        else
            [0]
        end
    end
    shx, shy, shz = shifts

    # First-box canonical ownership across all boxes and periodic images.
    mf_host = is_host_accessible(mf)
    h_mf = if mf_host
        is_gpu_build() && sync_amrex_gpu_stream!()
        mf
    else
        hm = pinned_multifab(mf; ncomp = nc, nghost = 0)
        copy_mf_to_host!(hm, mf; scomp = sc, dcomp = 0, ncomp = nc, nghost = 0, sync = true)
        hm
    end
    sc_eff = mf_host ? sc : 0
    GC.@preserve h_mf begin
        each_fab(h_mf) do mfi, vbx, arr
            b = Int(index(mfi)) + 1
            rx, ry, rz = bounds(vbx)
            ilo, ihi = first(rx), last(rx)
            jlo, jhi = first(ry), last(ry)
            klo, khi = first(rz), last(rz)
            # Exclude periodic high-face duplicates on the same box.
            @inbounds for d in 1:3
                Bool(is_periodic(geom, Int32(d - 1))) || continue
                dhi_n = d == 1 ? last(drx) + 1 : (d == 2 ? last(dry) + 1 : last(drz) + 1)
                dlo_n = d == 1 ? first(drx) : (d == 2 ? first(dry) : first(drz))
                if (d == 1 ? (ihi == dhi_n && ilo == dlo_n) : d == 2 ? (jhi == dhi_n && jlo == dlo_n) : (khi == dhi_n && klo == dlo_n))
                    ir = d == 1 ? (dhi_n:dhi_n) : rx
                    jr = d == 2 ? (dhi_n:dhi_n) : ry
                    kr = d == 3 ? (dhi_n:dhi_n) : rz
                    for c in (sc_eff + 1):(sc_eff + nc), k in kr, j in jr, i in ir
                        arr[i, j, k, c] = zero(AMREX_REAL_TYPE)
                    end
                end
            end
            # Zero intersections with any earlier box b2 < b (including periodic images).
            @inbounds for b2 in 1:(b - 1)
                lo2 = los[b2]
                hi2 = his[b2]
                for sz in shz, sy in shy, sx in shx
                    oi0 = max(ilo, lo2[1] + sx); oi1 = min(ihi, hi2[1] + sx)
                    oi0 > oi1 && continue
                    oj0 = max(jlo, lo2[2] + sy); oj1 = min(jhi, hi2[2] + sy)
                    oj0 > oj1 && continue
                    ok0 = max(klo, lo2[3] + sz); ok1 = min(khi, hi2[3] + sz)
                    ok0 > ok1 && continue
                    for c in (sc_eff + 1):(sc_eff + nc), k in ok0:ok1, j in oj0:oj1, i in oi0:oi1
                        arr[i, j, k, c] = zero(AMREX_REAL_TYPE)
                    end
                end
            end
            # Also zero periodic image self-overlaps on box b where the shifted high face hits low face (keep lower coordinate).
            @inbounds for d in 1:3
                Bool(is_periodic(geom, Int32(d - 1))) || continue
                dlen = dom_len[d]
                if d == 1 && (ihi - ilo) >= dlen
                    for c in (sc_eff + 1):(sc_eff + nc), k in rz, j in ry, i in (ilo + dlen):ihi
                        arr[i, j, k, c] = zero(AMREX_REAL_TYPE)
                    end
                elseif d == 2 && (jhi - jlo) >= dlen
                    for c in (sc_eff + 1):(sc_eff + nc), k in rz, j in (jlo + dlen):jhi, i in rx
                        arr[i, j, k, c] = zero(AMREX_REAL_TYPE)
                    end
                elseif d == 3 && (khi - klo) >= dlen
                    for c in (sc_eff + 1):(sc_eff + nc), k in (klo + dlen):khi, j in ry, i in rx
                        arr[i, j, k, c] = zero(AMREX_REAL_TYPE)
                    end
                end
            end
        end
    end
    if !mf_host
        copy_mf_to_device!(mf, h_mf; scomp = 0, dcomp = sc, ncomp = nc, nghost = 0, sync = true)
    end
    sum_boundary_comp!(mf, Int32(sc), Int32(nc), Int32(0), Int32(0), geom)
    fill_boundary_comp!(mf, Int32(sc), Int32(nc), geom)
    return mf
end
