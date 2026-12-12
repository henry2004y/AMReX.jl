using Krylov: Krylov
using LinearAlgebra: dot, mul!, norm
using LinearOperators: LinearOperator

@testset "GPU Foundation, Pinned Staging, DenseBins, BatchedMF & C++ Tagging" begin
    ensure_amrex_init()
    @test amrex_initialized()

    # 1. Runtime & type introspection (CPU and GPU builds)
    @test AMREX_REAL_TYPE === amrex_real_type()
    @test AMREX_PARTICLE_REAL_TYPE === amrex_particle_real_type()
    @test amrex_real_type() === Float64
    @test amrex_particle_real_type() === Float64
    gpu = is_gpu_build()
    if gpu
        @test amrex_gpu_device_id() >= Int32(0)
        @test bind_cuda_device!() >= 0
        @test amrex_gpu_aware_mpi() == false
        @test amrex_gpu_stream_ptr() isa Ptr{Cvoid}
        @test with_external_gpu_stream(() -> 42, amrex_gpu_stream_ptr()) == 42
    else
        @test amrex_gpu_device_id() == Int32(-1)
        @test bind_cuda_device!() == -1
        @test amrex_gpu_aware_mpi() == false
        @test amrex_gpu_stream_ptr() == C_NULL
        @test with_external_gpu_stream(() -> 42, C_NULL) == 42
    end
    @test sync_amrex_gpu_stream!() === nothing
    @test arena_free_unused!() === nothing

    # 2. Device accessibility queries & pinned staging round-trip (valid-only and anisotropic ghosts)
    amr = build_amrcore(
        (8, 8, 1), (0.0, 0.0, 0.0), (8.0, 8.0, 1.0);
        is_periodic = (true, true, true), max_level = 0, max_grid_size = (4, 4, 1),
    )
    ba0 = box_array(amr, 0)
    dm0 = dmap(amr, 0)
    g0 = geom(amr, 0)

    mf = MultiFab(ba0, dm0, 2, (1, 1, 0))
    imf = iMultiFab(ba0, dm0, 1, (1, 1, 0))
    tb = TagBoxArray(ba0, dm0, 0)
    @test is_device_accessible(mf) == gpu
    @test is_device_accessible(imf) == gpu
    @test is_device_accessible(tb) == gpu
    @test is_host_accessible(mf) == true
    @test is_host_accessible(imf) == true
    @test is_host_accessible(tb) == true

    each_fab(mf; tiling = false) do mfi, _vbx, arr
        arr_inf = @inferred array4(mf, mfi)
        @test arr_inf isa Array4View{AMREX_REAL_TYPE}
        @test arr === arr_inf
        frx, fry, frz, _ = axes(arr)
        @inbounds for k in frz, j in fry, i in frx
            arr[i, j, k, 1] = 10.0 * i + j + 0.25
            arr[i, j, k, 2] = -5.0 * j + i - 0.5
        end
    end
    each_fab(imf; tiling = false) do _mfi, _vbx, arr
        frx, fry, frz, _ = axes(arr)
        @inbounds for k in frz, j in fry, i in frx
            arr[i, j, k, 1] = Int32(100 * i + j)
        end
    end

    pmf = pinned_multifab(mf)
    pimf = pinned_imultifab(imf)
    @test Tuple(n_grow(pmf, Int32(d)) for d in 0:2) == (1, 1, 0)
    @test Tuple(n_grow(pimf, Int32(d)) for d in 0:2) == (1, 1, 0)
    @test is_host_accessible(pmf) == true
    @test is_host_accessible(pimf) == true

    # Valid-only copy (nghost = 0) vs full-ghost copy (nghost = -1)
    set_val!(pmf, -999.0)
    copy_mf_to_host!(pmf, mf; nghost = 0)
    each_fab(pmf; tiling = false) do _mfi, vbx, arr
        vx, vy, vz = bounds(vbx)
        frx, fry, frz, _ = axes(arr)
        for k in frz, j in fry, i in frx
            if i in vx && j in vy && k in vz
                @test arr[i, j, k, 1] == 10.0 * i + j + 0.25
                @test arr[i, j, k, 2] == -5.0 * j + i - 0.5
            else
                @test arr[i, j, k, 1] == -999.0
            end
        end
    end

    copy_mf_to_host!(pmf, mf; nghost = -1)
    each_fab(pmf; tiling = false) do _mfi, _vbx, arr
        frx, fry, frz, _ = axes(arr)
        for k in frz, j in fry, i in frx
            @test arr[i, j, k, 1] == 10.0 * i + j + 0.25
            @test arr[i, j, k, 2] == -5.0 * j + i - 0.5
            arr[i, j, k, 1] += 1.0
        end
    end
    copy_mf_to_device!(mf, pmf; nghost = -1)
    each_fab(mf; tiling = false) do _mfi, _vbx, arr
        frx, fry, frz, _ = axes(arr)
        for k in frz, j in fry, i in frx
            @test arr[i, j, k, 1] == 10.0 * i + j + 1.25
        end
    end

    set_val!(pimf, Int32(-777))
    copy_mf_to_host!(pimf, imf; nghost = -1)
    each_fab(pimf; tiling = false) do _mfi, _vbx, arr
        frx, fry, frz, _ = axes(arr)
        for k in frz, j in fry, i in frx
            @test arr[i, j, k, 1] == Int32(100 * i + j)
            arr[i, j, k, 1] += Int32(1)
        end
    end
    copy_mf_to_device!(imf, pimf; nghost = -1)
    each_fab(imf; tiling = false) do _mfi, _vbx, arr
        frx, fry, frz, _ = axes(arr)
        for k in frz, j in fry, i in frx
            @test arr[i, j, k, 1] == Int32(100 * i + j + 1)
        end
    end

    # 3. DenseBins particle cell sorting
    amr_p = build_amrcore(
        (4, 4, 2), (0.0, 0.0, 0.0), (4.0, 4.0, 2.0);
        max_level = 0, max_grid_size = (4, 4, 2),
    )
    pc = ParticleContainer(amr_p; n_real = 1, n_int = 0)
    @test is_device_accessible(pc) == gpu
    @test is_host_accessible(pc) == true
    g_p = geom(amr_p, 0)
    plo_p = prob_lo_tuple(g_p)
    inv_dx_p = inv_cell_sizes(g_p)
    my_cpu = parallel_myproc()

    mf_p = allocate_cell_mf(amr_p, 0, 1, 0)
    bins = DenseBins()
    @test is_device_accessible(bins) == gpu
    @test is_host_accessible(bins) == !gpu
    if parallel_ioprocessor() || local_size(mf_p) > 0
        # Target cells (0-based): p1 -> (0, 0, 0), p2 -> (2, 1, 1), p3 -> (0, 0, 0), p4 -> (3, 3, 1)
        pts = (
            (0.25, 0.25, 0.25),
            (2.5, 1.5, 1.5),
            (0.75, 0.75, 0.75),
            (3.25, 3.75, 1.25),
        )
        expected_bins = Dict(
            (0 * 4 + 0) * 4 + 0 + 1 => [0, 2],
            (1 * 4 + 1) * 4 + 2 + 1 => [1],
            (1 * 4 + 3) * 4 + 3 + 1 => [3],
        )
        each_fab(mf_p; tiling = false) do mfi, vbx, _
            gid = index(mfi)
            tid = local_tile_index(mfi)
            resize_tile!(pc, Int32(0), gid, tid, Int64(length(pts)))
            idcpus = tile_idcpu_vec(pc, 0, gid, tid)
            px, py, pz = tile_pos_vecs(pc, 0, gid, tid)
            for (idx, p) in enumerate(pts)
                idcpus[idx] = pack_idcpu(next_particle_id(), my_cpu)
                px[idx] = p[1]
                py[idx] = p[2]
                pz[idx] = p[3]
            end
            build_particle_bins!(bins, pc, 0, gid, tid, vbx, plo_p, inv_dx_p)
            sync_amrex_gpu_stream!()
            @test num_bins(bins) == 4 * 4 * 2
            @test num_items(bins) == length(pts)
            offs = bin_offsets_view(bins)
            perm = bin_perm_view(bins)
            @test length(offs) == num_bins(bins) + 1
            @test length(perm) == length(pts)
            if is_host_accessible(bins)
                @test offs[1] == 0
                @test offs[end] == length(pts)
                for b in 1:num_bins(bins)
                    slice = sort(Int[perm[k + 1] for k in offs[b]:(offs[b + 1] - 1)])
                    @test slice == get(expected_bins, b, Int[])
                end
            else
                @test AMReX.bin_offsets_ptr(bins) != C_NULL
                @test AMReX.bin_perm_ptr(bins) != C_NULL
            end
        end
        each_particle_tile(pc, 0) do pti
            sv_inf = @inferred soa_views(pti, Val(1), Val(0))
            @test sv_inf isa SoATileViews{AMREX_PARTICLE_REAL_TYPE, 1, 0}
        end
    end

    # 4. BatchedMFDescriptor + OffsetDeviceArray4
    if is_device_accessible(mf) && Base.get_extension(AMReX, :AMReXCUDAExt) === nothing
        @test_throws ErrorException batched_mf_descriptor(mf)
        @test_throws ErrorException batched_mf_descriptor(imf)
        desc_mf = AMReX._host_batched_mf_descriptor(
            AMREX_REAL_TYPE, AMReX._collect_raw_fab_batch(mf),
        )
        desc_imf = AMReX._host_batched_mf_descriptor(
            Int32, AMReX._collect_raw_fab_batch(imf),
        )
    else
        desc_mf = batched_mf_descriptor(mf)
        desc_imf = batched_mf_descriptor(imf)
    end
    @test desc_mf.n_fabs == Int(local_size(mf))
    @test length(desc_mf.entries) == desc_mf.n_fabs
    if desc_mf.n_fabs > 0
        @test desc_mf.max_valid_dims == (Int32(4), Int32(4), Int32(1))
        e1 = desc_mf.entries[1]
        vbx0 = e1.valid_lo
        @test e1.arr[Int(vbx0[1]), Int(vbx0[2]), Int(vbx0[3]), 1] ==
            10.0 * vbx0[1] + vbx0[2] + 1.25
    end
    @test desc_imf.n_fabs == Int(local_size(imf))

    raw_host = zeros(Float32, 3, 2, 1, 2)
    off_arr = OffsetDeviceArray4{Float32, typeof(raw_host)}(raw_host, (Int32(-1), Int32(2), Int32(0)))
    @test isbits(
        OffsetDeviceArray4{Float32, Array4View{Float32}}(
            Array4View{Float32}(pointer(raw_host), (-1, 2, 0), (3, 2, 1, 2)),
            (Int32(-1), Int32(2), Int32(0)),
        ),
    )
    @test axes(off_arr) == (-1:1, 2:3, 0:0, Base.OneTo(2))
    off_arr[-1, 3, 0, 2] = 7.5
    @test raw_host[1, 2, 1, 2] == 7.5f0
    @test off_arr[-1, 3, 0, 2] === 7.5f0

    # 5. GenericMPIDistVector{Float32} + concrete MPIDistVector + Krylov
    @test isconcretetype(MPIDistVector)
    xf = GenericMPIDistVector(Float32[1, 2, 3, 4])
    yf = @. 2.0f0 * xf + 1.0f0
    @test yf isa GenericMPIDistVector{Float32, Vector{Float32}}
    @test yf.data == Float32[3, 5, 7, 9]
    @. yf = 0.5f0 * xf
    @test dot(xf, yf) ≈ 15.0f0
    @test norm(yf) ≈ sqrt(7.5f0)

    if parallel_nprocs() == 1
        A32 = Float32[4 1 0 0; 1 4 1 0; 0 1 4 1; 0 0 1 4]
        b32 = GenericMPIDistVector(Float32[1, 2, 3, 4])
        x32_exact = A32 \ b32.data
        op32 = LinearOperator(Float32, 4, 4, true, true, (out, v) -> (mul!(out.data, A32, v.data); out))
        sol32, stats32 = Krylov.gmres(op32, b32; rtol = 1.0f-5, atol = 1.0f-5)
        @test stats32.solved
        @test sol32 isa GenericMPIDistVector{Float32, Vector{Float32}}
        @test norm(sol32.data - x32_exact) < 1.0f-4
    end

    # 6. C++ tag_cells_by_value_cpp! & tag_cells_by_grad_cpp! parity (including 0-based comp - 1)
    set_val!(mf, 0.0)
    each_fab(mf; tiling = false) do _mfi, vbx, arr
        rx, ry, rz = bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            arr[i, j, k, 1] = 0.0
            arr[i, j, k, 2] = Float64(i - 3)
        end
    end
    m_val_jl = tag_cells_by_value!(amr, 0, mf, 2.0; comp = 2, abs_val = true)
    m_val_cpp = AMReX.tag_cells_by_value_cpp!(amr, Int32(0), mf, 2.0, Int32(1), true)
    sync_amrex_gpu_stream!()
    each_fab(m_val_jl; tiling = false) do mfi, vbx, jl_arr
        cpp_arr = iarray4(m_val_cpp, mfi)
        rx, ry, rz = bounds(vbx)
        for k in rz, j in ry, i in rx
            @test jl_arr[i, j, k, 1] == cpp_arr[i, j, k, 1]
        end
    end

    m_grad_jl = tag_cells_by_grad!(amr, 0, mf, 0.5; comp = 2)
    m_grad_cpp = AMReX.tag_cells_by_grad_cpp!(amr, Int32(0), mf, 0.5, Int32(1))
    sync_amrex_gpu_stream!()
    each_fab(m_grad_jl; tiling = false) do mfi, vbx, jl_arr
        cpp_arr = iarray4(m_grad_cpp, mfi)
        rx, ry, rz = bounds(vbx)
        for k in rz, j in ry, i in rx
            @test jl_arr[i, j, k, 1] == cpp_arr[i, j, k, 1]
        end
    end
end
