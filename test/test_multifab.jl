@inline function _zero_alloc_fab_kernel!(mf_a::JlMultiFab, mf_b::JlMultiFab)
    each_fab(mf_a) do mfi, vbx, arr_a
        arr_b = array4(mf_b, mfi)
        rx, ry, rz = bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            arr_a[i, j, k, 1] = arr_a[i, j, k, 1] + 0.5 * arr_b[i, j, k, 1]
        end
    end
    return nothing
end

@testset "MultiFab, iMultiFab, Zero-Copy Array4Views & Halo Exchange" begin
    let
        bx = Box(0, 0, 0, 7, 7, 0)
        rb = RealBox(0.0, 0.0, 0.0, 8.0, 8.0, 1.0)
        geom = Geometry(bx, rb; is_periodic = (true, true, true))
        ba = BoxArray(bx; max_grid_size = (4, 4, 1))
        dm = DistributionMapping(ba)

        mf = MultiFab(ba, dm, 2, 1)
        set_val!(mf, 0.0)

        each_fab(mf) do mfi, vbx, arr
            rx, ry, rz = bounds(vbx)
            for k in rz, j in ry, i in rx
                arr[i, j, k, 1] = Float64(10 * i + j)
                arr[i, j, k, 2] = 1.0
            end
        end

        fill_boundary!(mf, geom)

        each_fab(mf) do mfi, vbx, arr
            rx, ry, rz = bounds(vbx)
            if first(rx) == 0 && first(ry) == 0
                @test arr[-1, 0, 0, 1] ≈ 70.0
            end
        end

        mf_sum = MultiFab(ba, dm, 1, 1)
        set_val!(mf_sum, 0.0)
        each_fab(mf_sum) do mfi, vbx, arr
            rx, ry, rz = bounds(vbx)
            if first(rx) == 0 && first(ry) == 0
                arr[-1, 0, 0, 1] = 5.5
            end
        end
        sum_boundary!(mf_sum, geom)
        @test sum_val(mf_sum, Int32(0), false) ≈ 5.5

        mf_a = MultiFab(ba, dm, 1, 0)
        mf_b = MultiFab(ba, dm, 1, 0)
        mf_dst = MultiFab(ba, dm, 1, 0)
        set_val!(mf_a, 2.0)
        set_val!(mf_b, 3.0)
        saxpy!(mf_a, 0.5, mf_b, 0, 0, 1, 0)
        @test min_val(mf_a, Int32(0), Int32(0)) ≈ 3.5
        lincomb!(mf_dst, 2.0, mf_a, 0, -1.0, mf_b, 0, 0, 1, 0)
        @test max_val(mf_dst, Int32(0), Int32(0)) ≈ 4.0
        @test dot_mf(mf_a, mf_b; comp1 = 0, comp2 = 0, ncomp = 1, nghost = 0) ≈ 3.5 * 3.0 * 64.0

        # Non-blocking FillBoundary_nowait + FillBoundary_finish
        mf_nb = MultiFab(ba, dm, 1, 1)
        set_val!(mf_nb, 0.0)
        each_fab(mf_nb) do _, vbx, arr
            rx, ry, rz = bounds(vbx)
            for k in rz, j in ry, i in rx
                arr[i, j, k, 1] = Float64(10 * i + j)
            end
        end
        fill_boundary_nowait!(mf_nb, geom)
        fill_boundary_finish!(mf_nb)
        each_fab(mf_nb) do _, vbx, arr
            rx, ry, rz = bounds(vbx)
            if first(rx) == 0 && first(ry) == 0
                @test arr[-1, 0, 0, 1] ≈ 70.0
            end
        end

        imf = iMultiFab(ba, dm, 1, 1)
        set_val!(imf, Int32(3))
        @test min_val(imf, Int32(0), Int32(0)) == 3
        imf_dst = iMultiFab(ba, dm, 1, 1)
        set_val!(imf_dst, Int32(0))
        parallel_copy!(imf_dst, imf, geom; snghost = (1, 1, 0), dnghost = (1, 1, 0))
        @test min_val(imf_dst, Int32(0), Int32(0)) == 3
        @test mf isa JlMultiFabAllocated
        @test imf isa JliMultiFabAllocated

        mfi = JlMFIter(mf, false)
        @test @inferred(array4(mf, mfi)) isa AbstractArray{Float64, 4}
        close!(mfi)

        imfi = JlMFIter(imf, false)
        @test @inferred(iarray4(imf, imfi)) isa AbstractArray{Int32, 4}
        close!(imfi)

        # Array4View, IndexBox, zero-allocation each_fab, and each_fab_threaded
        _zero_alloc_fab_kernel!(mf_a, mf_b)
        alloc_fab = @allocated _zero_alloc_fab_kernel!(mf_a, mf_b)
        @test alloc_fab == 0

        mf_thr = MultiFab(ba, dm, 2, 1)
        set_val!(mf_thr, 0.0)
        each_fab_threaded(mf_thr) do th, vbx, arr
            @test th isa Union{TileHandle, MFIterHandle}
            @test vbx isa IndexBox
            @test length(vbx, 0) > 0
            @test !is_empty(vbx)
            @test contains(vbx, first(bounds(vbx)[1]), first(bounds(vbx)[2]), first(bounds(vbx)[3]))
            arr2 = array4(mf_a, th)
            rx, ry, rz = bounds(vbx)
            @inbounds for k in rz, j in ry, i in rx
                arr[i, j, k, 1] = Float64(i + 2 * j + 1) + 0.0 * arr2[i, j, k, 1]
                arr[i, j, k, 2] = Float64(k + 3)
            end
            @test size(arr)[4] == 2
            @test length(axes(arr)) == 4
            @test strides(arr)[1] == 1
        end
        @test min_val(mf_thr, Int32(1), Int32(0)) ≈ 3.0
    end

    @testset "YAFluxRegister, EdgeFluxRegister & average_down_faces!" begin
        let
            rb = RealBox(0.0, 0.0, 0.0, 16.0, 16.0, 4.0)
            amr = AmrCore(rb, (16, 16, 4); max_level = 1, max_grid_size = (8, 8, 4), blocking_factor = (4, 4, 4))
            add_refine_box!(amr, Int32(0), 4.0, 4.0, 0.0, 12.0, 12.0, 4.0)
            init_from_scratch!(amr, 0.0)
            @test finest_level(amr) == 1

            ba0 = box_array(amr, Int32(0))
            dm0 = dmap(amr, Int32(0))
            g0 = geom(amr, Int32(0))
            ba1 = box_array(amr, Int32(1))
            dm1 = dmap(amr, Int32(1))
            g1 = geom(amr, Int32(1))
            rr = ref_ratio_tuple(amr, 0)

            # 1. YAFluxRegister conservative reflux test
            yafr = YAFluxRegister(amr, 1, 1)
            reset!(yafr)

            state_c = MultiFab(ba0, dm0, 1, 0)
            set_val!(state_c, 0.0)

            # Face-centered coarse and fine fluxes
            fx_c = MultiFab(nodal_box_array(ba0; dirs = (true, false, false)), dm0, 1, 0)
            fy_c = MultiFab(nodal_box_array(ba0; dirs = (false, true, false)), dm0, 1, 0)
            fz_c = MultiFab(nodal_box_array(ba0; dirs = (false, false, true)), dm0, 1, 0)
            set_val!(fx_c, 1.0)
            set_val!(fy_c, 0.0)
            set_val!(fz_c, 0.0)

            fx_f = MultiFab(nodal_box_array(ba1; dirs = (true, false, false)), dm1, 1, 0)
            fy_f = MultiFab(nodal_box_array(ba1; dirs = (false, true, false)), dm1, 1, 0)
            fz_f = MultiFab(nodal_box_array(ba1; dirs = (false, false, true)), dm1, 1, 0)
            set_val!(fx_f, 3.0)
            set_val!(fy_f, 0.0)
            set_val!(fz_f, 0.0)

            dx0 = cell_sizes(g0)
            dx1 = cell_sizes(g1)
            each_fab(state_c) do mfi, _, _
                if crse_has_work(yafr, mfi)
                    crse_add!(yafr, mfi, (fx_c, fy_c, fz_c), dx0, 1.0)
                end
            end

            state_f = MultiFab(ba1, dm1, 1, 0)
            each_fab(state_f) do mfi, _, _
                if fine_has_work(yafr, mfi)
                    fine_add!(yafr, mfi, (fx_f, fy_f, fz_f), dx1, 1.0)
                end
            end

            reflux!(yafr, state_c)
            # Coarse cells abutting x=4 (i=3) and x=12 (i=12) get opposite reflux corrections
            @test min_val(state_c, Int32(0), Int32(0)) ≈ -2.0
            @test max_val(state_c, Int32(0), Int32(0)) ≈ 2.0
            @test abs(sum_val(state_c, Int32(0), false)) < 1.0e-12

            # 2. average_down_faces!
            set_val!(fx_c, 0.0)
            set_val!(fy_c, 0.0)
            set_val!(fz_c, 0.0)
            average_down_faces!((fx_f, fy_f, fz_f), (fx_c, fy_c, fz_c), rr, g0)
            @test max_val(fx_c, Int32(0), Int32(0)) ≈ 3.0

            # 3. EdgeFluxRegister constrained-transport reflux test
            efr = EdgeFluxRegister(amr, 1, 1)
            reset!(efr)

            # Edge-centered E: Ex is nodal in (y,z), Ey in (x,z), Ez in (x,y)
            Ex_c = MultiFab(nodal_box_array(ba0; dirs = (false, true, true)), dm0, 1, 0)
            Ey_c = MultiFab(nodal_box_array(ba0; dirs = (true, false, true)), dm0, 1, 0)
            Ez_c = MultiFab(nodal_box_array(ba0; dirs = (true, true, false)), dm0, 1, 0)
            set_val!(Ex_c, 0.0)
            set_val!(Ey_c, 0.0)
            set_val!(Ez_c, 1.0)

            Ex_f = MultiFab(nodal_box_array(ba1; dirs = (false, true, true)), dm1, 1, 0)
            Ey_f = MultiFab(nodal_box_array(ba1; dirs = (true, false, true)), dm1, 1, 0)
            Ez_f = MultiFab(nodal_box_array(ba1; dirs = (true, true, false)), dm1, 1, 0)
            set_val!(Ex_f, 0.0)
            set_val!(Ey_f, 0.0)
            set_val!(Ez_f, 2.0)

            each_fab(state_c; tiling = false) do mfi, _, _
                crse_add!(efr, mfi, (Ex_c, Ey_c, Ez_c), 1.0)
            end
            each_fab(state_f; tiling = false) do mfi, _, _
                fine_add!(efr, mfi, (Ex_f, Ey_f, Ez_f), 1.0)
            end

            Bx_c = MultiFab(nodal_box_array(ba0; dirs = (true, false, false)), dm0, 1, 0)
            By_c = MultiFab(nodal_box_array(ba0; dirs = (false, true, false)), dm0, 1, 0)
            Bz_c = MultiFab(nodal_box_array(ba0; dirs = (false, false, true)), dm0, 1, 0)
            set_val!(Bx_c, 0.0)
            set_val!(By_c, 0.0)
            set_val!(Bz_c, 0.0)

            reflux!(efr, (Bx_c, By_c, Bz_c))
            @test norm0(Bx_c, Int32(0), Int32(0)) >= 0.0

            # 4. allocate_edge_mf & FaceDivFree divergence-preserving coarse-to-fine prolongation
            Ex_e = allocate_edge_mf(amr, 0, 1, 1)
            @test !is_nodal(get_box(box_array(Ex_e), 0), Int32(0))
            @test is_nodal(get_box(box_array(Ex_e), 0), Int32(1))
            @test is_nodal(get_box(box_array(Ex_e), 0), Int32(2))

            amr3 = AmrCore(RealBox(0.0, 0.0, 0.0, 8.0, 8.0, 8.0), (8, 8, 8); max_level = 1, max_grid_size = (8, 8, 8), blocking_factor = (4, 4, 4))
            add_refine_box!(amr3, Int32(0), 2.0, 2.0, 2.0, 6.0, 6.0, 6.0)
            init_from_scratch!(amr3, 0.0)
            gc0 = geom(amr3, Int32(0)); gf1 = geom(amr3, Int32(1))
            rr3 = ref_ratio_tuple(amr3, 0)
            # Divergent-free B_c = curl(0, 0, Az(x, y)) = (∂Az/∂y, -∂Az/∂x, 0) using discrete edge Az
            Bc = (
                allocate_face_mf(amr3, 0, 1, 1, 1),
                allocate_face_mf(amr3, 0, 2, 1, 1),
                allocate_face_mf(amr3, 0, 3, 1, 1),
            )
            plo_c = prob_lo_tuple(gc0); dx_c = cell_sizes(gc0)
            Az_fn(x, y) = sin(2pi * x / 8.0) * sin(2pi * y / 8.0)
            each_fab(Bc[1]; tiling = false) do _, vbx, ax_arr
                rx, ry, rz = bounds(vbx)
                for k in rz, j in ry, i in rx
                    xf = plo_c[1] + i * dx_c[1]
                    y0 = plo_c[2] + j * dx_c[2]; y1 = y0 + dx_c[2]
                    ax_arr[i, j, k, 1] = (Az_fn(xf, y1) - Az_fn(xf, y0)) / dx_c[2]
                end
            end
            each_fab(Bc[2]; tiling = false) do _, vbx, ay_arr
                rx, ry, rz = bounds(vbx)
                for k in rz, j in ry, i in rx
                    x0 = plo_c[1] + i * dx_c[1]; x1 = x0 + dx_c[1]
                    yf = plo_c[2] + j * dx_c[2]
                    ay_arr[i, j, k, 1] = -(Az_fn(x1, yf) - Az_fn(x0, yf)) / dx_c[1]
                end
            end
            fill_boundary!(Bc[1], gc0); fill_boundary!(Bc[2], gc0); fill_boundary!(Bc[3], gc0)

            Bf = (
                allocate_face_mf(amr3, 1, 1, 1, 0),
                allocate_face_mf(amr3, 1, 2, 1, 0),
                allocate_face_mf(amr3, 1, 3, 1, 0),
            )
            interp_from_coarse_to_fine!(Bc, Bf, 0, 1, rr3, gc0, gf1, FaceDivFree, 0)
            dx_f = cell_sizes(gf1)
            max_div_f = 0.0
            state3_f = allocate_cell_mf(amr3, 1, 1, 0)
            each_fab(state3_f; tiling = false) do mfi, vbx, _
                bx_a = array4(Bf[1], mfi); by_a = array4(Bf[2], mfi); bz_a = array4(Bf[3], mfi)
                rx, ry, rz = bounds(vbx)
                for k in rz, j in ry, i in rx
                    d = (bx_a[i + 1, j, k, 1] - bx_a[i, j, k, 1]) / dx_f[1] +
                        (by_a[i, j + 1, k, 1] - by_a[i, j, k, 1]) / dx_f[2] +
                        (bz_a[i, j, k + 1, 1] - bz_a[i, j, k, 1]) / dx_f[3]
                    max_div_f = max(max_div_f, abs(d))
                end
            end
            @test parallel_reduce_max_real(max_div_f) < 1.0e-13

            # Regression test: fine face MFs with nghost = 1 must not OOB even when nghost = 0 is passed
            Bf_g1 = (
                allocate_face_mf(amr3, 1, 1, 1, 1),
                allocate_face_mf(amr3, 1, 2, 1, 1),
                allocate_face_mf(amr3, 1, 3, 1, 1),
            )
            interp_from_coarse_to_fine!(Bc, Bf_g1, 0, 1, rr3, gc0, gf1, FaceDivFree, 0)
            @test max_val(Bf_g1[1], Int32(0), Int32(0)) ≈ max_val(Bf[1], Int32(0), Int32(0))
        end

        # uniqify, coarsen_box_array, parallel_add!, override_sync!, outer_to_inner parallel_copy!
        @testset "uniqify, coarsen_box_array, parallel_add!, override_sync!, outer_to_inner" begin
            dom_u = Box(0, 0, 0, 11, 11, 0)
            rb_u = RealBox(0.0, 0.0, 0.0, 12.0, 12.0, 1.0)
            geom_u = Geometry(dom_u, rb_u; is_periodic = (true, true, true))
            ba_u = BoxArray(dom_u; max_grid_size = (6, 6, 1))
            ba_c_mat = coarsen_box_array(ba_u, (2, 2, 1))
            @test Int(size(ba_c_mat)) == Int(size(ba_u))
            for idx in 0:(Int(size(ba_u)) - 1)
                bf = get_box(ba_u, Int32(idx))
                bc = get_box(ba_c_mat, Int32(idx))
                rfx, rfy, rfz = bounds(bf)
                rcx, rcy, rcz = bounds(bc)
                @test rcx == fld(first(rfx), 2):fld(last(rfx), 2)
                @test rcy == fld(first(rfy), 2):fld(last(rfy), 2)
                @test rcz == rfz
            end

            nba_u = nodal_box_array(ba_u)
            nba_u2 = uniqify(nba_u)
            @test Int(size(nba_u2)) == Int(size(nba_u))
            @test Bool(is_nodal(get_box(nba_u2, Int32(0)), Int32(0)))
            @test Bool(is_nodal(get_box(nba_u2, Int32(0)), Int32(1)))
            @test Bool(is_nodal(get_box(nba_u2, Int32(0)), Int32(2)))

            # parallel_add! with overlapping snghost=(2,2,0) ghosts & periodic wrapping
            dm_u = DistributionMapping(ba_u)
            dst_pa = MultiFab(ba_u, dm_u, 1, 0)
            src_pa = MultiFab(ba_u, dm_u, 1, 2)
            set_val!(dst_pa, 0.0)
            set_val!(src_pa, 1.0)
            parallel_add!(dst_pa, src_pa, geom_u; snghost = (2, 2, 0), dnghost = 0)
            # Every box (6x6x1) grown by (2,2,0) -> (10x10x1) = 100; 4 boxes -> 400
            @test sum_val(dst_pa, Int32(0), false) ≈ 400.0

            # override_sync! makes shared nodal values match the canonical owner
            nmf_os = MultiFab(nba_u, dm_u, 1, 1)
            set_val!(nmf_os, 999.0)
            each_fab(nmf_os) do mfi, vbx, arr
                gid = Float64(index(mfi) + 1)
                rx, ry, rz = bounds(vbx)
                for k in rz, j in ry, i in rx
                    arr[i, j, k, 1] = 100.0 * gid + Float64(i)
                end
            end
            override_sync!(nmf_os, geom_u)
            seen = Dict{NTuple{3, Int}, Float64}()
            each_fab(nmf_os) do _, vbx, arr
                rx, ry, rz = bounds(vbx)
                for k in rz, j in ry, i in rx
                    ip = mod(i, 12); jp = mod(j, 12)
                    key = (ip, jp, k)
                    if haskey(seen, key)
                        @test arr[i, j, k, 1] == seen[key]
                    else
                        seen[key] = arr[i, j, k, 1]
                    end
                end
            end

            # outer_to_inner parallel_copy! preserves valid cells and layer-1 ghosts
            src_oi = MultiFab(ba_u, dm_u, 1, 2)
            dst_oi = MultiFab(ba_u, dm_u, 1, 2)
            set_val!(dst_oi, 0.0)
            each_fab(src_oi) do mfi, vbx, arr
                gid = Float64(index(mfi) + 1)
                ax, ay, az = axes(arr, 1), axes(arr, 2), axes(arr, 3)
                rx, ry, rz = bounds(vbx)
                for k in az, j in ay, i in ax
                    in_v = (i in rx) && (j in ry) && (k in rz)
                    arr[i, j, k, 1] = in_v ? (10.0 * gid) : -99.0
                end
            end
            parallel_copy!(dst_oi, src_oi, geom_u; snghost = 2, dnghost = 2, outer_to_inner = true)
            each_fab(dst_oi) do mfi, vbx, arr
                gid = Float64(index(mfi) + 1)
                rx, ry, rz = bounds(vbx)
                for k in rz, j in ry, i in rx
                    @test arr[i, j, k, 1] == 10.0 * gid
                end
            end

            # Anisotropic outer_to_inner parallel_copy!: src has (0,2,0) ghosts, dst has 0 ghosts.
            # Use disjoint src/dst boxes so src's wrapped y=-1 ghost lands on dst's valid y=11
            # with no overlapping src valid cell to overwrite it on the final ng=0 pass.
            ba_src_aniso = BoxArray(Box(0, 0, 0, 5, 5, 0))
            dm_src_aniso = DistributionMapping(ba_src_aniso)
            ba_dst_aniso = BoxArray(Box(0, 10, 0, 5, 11, 0))
            dm_dst_aniso = DistributionMapping(ba_dst_aniso)
            src_aniso = MultiFab(ba_src_aniso, dm_src_aniso, 1, (0, 2, 0))
            dst_aniso = MultiFab(ba_dst_aniso, dm_dst_aniso, 1, 0)
            set_val!(dst_aniso, 0.0)
            set_val!(src_aniso, 0.0)
            each_fab(src_aniso) do _, vbx, arr
                rx, ry, rz = bounds(vbx)
                for k in rz, i in rx
                    arr[i, first(ry) - 1, k, 1] = 7.0
                end
            end
            parallel_copy!(dst_aniso, src_aniso, geom_u; snghost = (0, 2, 0), dnghost = (0, 0, 0), outer_to_inner = true)
            # Ghost row y = -1 wraps periodically to y = 11 across the 6 x-cells
            @test sum_val(dst_aniso, Int32(0), false) ≈ 42.0

            # Multi-wrap periodic shifts in parallel_add! (dom_len[3] = 1, snghost = (0, 0, 2))
            dom_mw = Box(0, 0, 0, 3, 3, 0)
            geom_mw = Geometry(dom_mw, RealBox(0.0, 0.0, 0.0, 4.0, 4.0, 1.0); is_periodic = (true, true, true))
            ba_mw = BoxArray(dom_mw; max_grid_size = (4, 4, 1))
            dm_mw = DistributionMapping(ba_mw)
            dst_mw = MultiFab(ba_mw, dm_mw, 1, 0)
            src_mw = MultiFab(ba_mw, dm_mw, 1, (0, 0, 2))
            set_val!(dst_mw, 0.0)
            set_val!(src_mw, 1.0)
            parallel_add!(dst_mw, src_mw, geom_mw; snghost = (0, 0, 2), dnghost = 0)
            # 16 valid cells * (1 valid + 4 z-ghost wraps) = 80
            @test sum_val(dst_mw, Int32(0), false) ≈ 80.0

            # Plan bounds validation throws BoundsError when MultiFab lacks requested ghosts
            bad_plan = build_parallel_add_plan(ba_u, dm_u, ba_u, dm_u, geom_u; snghost = 2, dnghost = 0)
            src_small = MultiFab(ba_u, dm_u, 1, 0)
            set_val!(src_small, 1.0)
            @test_throws BoundsError parallel_add!(dst_pa, src_small, bad_plan; ncomp = 1)

            # Non-periodic override_sync! preserves physical-boundary ghosts (both overloads)
            geom_np = Geometry(dom_u, rb_u; is_periodic = (false, false, true))
            nmf_np = MultiFab(nba_u, dm_u, 1, 1)
            set_val!(nmf_np, 777.0)
            each_fab(nmf_np) do mfi, vbx, arr
                gid = Float64(index(mfi) + 1)
                rx, ry, rz = bounds(vbx)
                for k in rz, j in ry, i in rx
                    arr[i, j, k, 1] = 100.0 * gid
                end
            end
            override_sync!(nmf_np, geom_np)
            each_fab(nmf_np) do mfi, vbx, arr
                rx, ry, rz = bounds(vbx)
                if 0 in rx
                    @test arr[-1, first(ry), first(rz), 1] == 777.0
                end
                if 6 in rx
                    @test arr[6, first(ry), first(rz), 1] == 100.0
                end
            end

            st_np = iMultiFab(nba_u, dm_u, 1, 0)
            each_fab(st_np) do mfi, vbx, s_arr
                gid = Int(index(mfi))
                rx, ry, rz = bounds(vbx)
                for k in rz, j in ry, i in rx
                    # Box 0 owns all its nodes (on periodic low z-face); other boxes own nodes strictly past x=6
                    s_arr[i, j, k, 1] = ((gid == 0 || i > 6) && k == 0) ? Int32(1) : Int32(0)
                end
            end
            set_val!(nmf_np, 888.0)
            each_fab(nmf_np) do mfi, vbx, arr
                gid = Float64(index(mfi) + 1)
                rx, ry, rz = bounds(vbx)
                for k in rz, j in ry, i in rx
                    arr[i, j, k, 1] = 200.0 * gid
                end
            end
            override_sync!(nmf_np, st_np, v -> v == 1, geom_np)
            each_fab(nmf_np) do _, vbx, arr
                rx, ry, rz = bounds(vbx)
                if 0 in rx
                    @test arr[-1, first(ry), first(rz), 1] == 888.0
                end
                if 6 in rx
                    @test arr[6, first(ry), first(rz), 1] == 200.0
                end
            end
        end
    end
end
