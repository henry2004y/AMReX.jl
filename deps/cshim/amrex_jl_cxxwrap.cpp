#include <jlcxx/jlcxx.hpp>
#include <jlcxx/stl.hpp>

#include "amrex_jl_core.hpp"

JLCXX_MODULE define_julia_module(jlcxx::Module& mod) {
    // Lifecycle & ParallelDescriptor
    mod.method("amrex_init", [](bool use_parmparse) {
        amrex_jl::init(use_parmparse);
    });
    mod.method("amrex_init_with_options", [](bool use_parmparse,
                                             int64_t arena_init_size,
                                             int64_t arena_release_threshold,
                                             int32_t use_gpu_aware_mpi,
                                             bool managed_arena) {
        amrex_jl::init_with_options(use_parmparse, arena_init_size,
                                    arena_release_threshold, use_gpu_aware_mpi,
                                    managed_arena);
    });
    mod.method("amrex_initialized", []() { return amrex_jl::initialized(); });
    mod.method("amrex_finalize", []() { amrex_jl::finalize(); });

    mod.method("parallel_myproc", []() { return amrex_jl::parallel_myproc(); });
    mod.method("parallel_nprocs", []() { return amrex_jl::parallel_nprocs(); });
    mod.method("parallel_ioprocessor", []() { return amrex_jl::parallel_ioprocessor(); });
    mod.method("parallel_barrier", []() { amrex_jl::parallel_barrier(); });

    mod.method("parallel_reduce_sum_real", [](double val) {
        return amrex_jl::parallel_reduce_sum_real(val);
    });
    mod.method("parallel_reduce_max_real", [](double val) {
        return amrex_jl::parallel_reduce_max_real(val);
    });
    mod.method("parallel_reduce_min_real", [](double val) {
        return amrex_jl::parallel_reduce_min_real(val);
    });
    mod.method("parallel_reduce_sum_long", [](int64_t val) {
        return amrex_jl::parallel_reduce_sum_long(val);
    });
    mod.method("parallel_reduce_sum_real_vec!", [](jlcxx::ArrayRef<double> arr) {
        amrex_jl::parallel_reduce_sum_real_vec(arr.data(), static_cast<int64_t>(arr.size()));
    });

    // JlBox
    mod.add_type<JlBox>("JlBox")
        .constructor<>()
        .constructor<int, int, int, int, int, int>()
        .constructor<int, int, int, int, int, int, int, int, int>()
        .method("lo", &JlBox::lo)
        .method("hi", &JlBox::hi)
        .method("length", &JlBox::length)
        .method("is_nodal", &JlBox::is_nodal)
        .method("num_pts", &JlBox::num_pts)
        .method("is_empty", &JlBox::is_empty)
        .method("contains", &JlBox::contains)
        .method("surrounding_nodes", &JlBox::surrounding_nodes)
        .method("surrounding_nodes_dir", &JlBox::surrounding_nodes_dir)
        .method("enclosed_cells", &JlBox::enclosed_cells)
        .method("enclosed_cells_dir", &JlBox::enclosed_cells_dir)
        .method("grow", &JlBox::grow)
        .method("grow_aniso", &JlBox::grow_aniso)
        .method("coarsen", &JlBox::coarsen)
        .method("refine", &JlBox::refine)
        .method("shift", &JlBox::shift)
        .method("intersects", &JlBox::intersects)
        .method("intersect", &JlBox::intersect)
        .method("fill_bounds!", &JlBox::fill_bounds);

    // JlRealBox
    mod.add_type<JlRealBox>("JlRealBox")
        .constructor<>()
        .constructor<double, double, double, double, double, double>()
        .method("lo", &JlRealBox::lo)
        .method("hi", &JlRealBox::hi)
        .method("length", &JlRealBox::length)
        .method("contains", &JlRealBox::contains);

    // JlGeometry
    mod.add_type<JlGeometry>("JlGeometry")
        .constructor<>()
        .constructor<const JlBox&, const JlRealBox&, int, bool, bool, bool>()
        .method("cell_size", &JlGeometry::cell_size)
        .method("inv_cell_size", &JlGeometry::inv_cell_size)
        .method("prob_lo", &JlGeometry::prob_lo)
        .method("prob_hi", &JlGeometry::prob_hi)
        .method("domain", &JlGeometry::domain)
        .method("prob_domain", &JlGeometry::prob_domain)
        .method("is_periodic", &JlGeometry::is_periodic);

    // JlBoxArray
    mod.add_type<JlBoxArray>("JlBoxArray")
        .constructor<>()
        .constructor<const JlBox&>()
        .method("max_size!", &JlBoxArray::max_size)
        .method("convert_to_nodal", &JlBoxArray::convert_to_nodal)
        .method("coarsen", &JlBoxArray::coarsen)
        .method("refine", &JlBoxArray::refine)
        .method("grow", &JlBoxArray::grow)
        .method("coarsenable", &JlBoxArray::coarsenable)
        .method("num_pts", &JlBoxArray::num_pts)
        .method("intersects_box", &JlBoxArray::intersects_box)
        .method("size", &JlBoxArray::size)
        .method("empty", &JlBoxArray::empty)
        .method("get_box", &JlBoxArray::get_box)
        .method("contains_cell", &JlBoxArray::contains_cell);

    mod.method("make_box_array_from_bounds", [](const int32_t* bounds6, int64_t nboxes) {
        return amrex_jl::make_box_array_from_bounds(bounds6, nboxes);
    });

    // JlDistributionMapping
    mod.add_type<JlDistributionMapping>("JlDistributionMapping")
        .constructor<>()
        .constructor<const JlBoxArray&>()
        .method("size", &JlDistributionMapping::size)
        .method("get_rank", &JlDistributionMapping::get_rank);

    mod.method("make_knapsack_dmap_raw", [](const double* costs, int64_t nboxes) {
        return amrex_jl::make_knapsack_dmap_raw(costs, nboxes);
    });

    mod.method("make_sfc_dmap_raw", [](const double* costs, int64_t nboxes,
                                       const JlBoxArray& ba, bool sort) {
        return amrex_jl::make_sfc_dmap_raw(costs, nboxes, ba, sort);
    });

    // JlMultiFab
    mod.add_type<JlMultiFab>("JlMultiFab")
        .constructor<>()
        .constructor<const JlBoxArray&, const JlDistributionMapping&, int, int>()
        .constructor<const JlBoxArray&, const JlDistributionMapping&, int, int, int, int>()
        .method("n_comp", &JlMultiFab::n_comp)
        .method("n_grow", &JlMultiFab::n_grow)
        .method("size", &JlMultiFab::size)
        .method("local_size", &JlMultiFab::local_size)
        .method("box_array", &JlMultiFab::box_array)
        .method("dmap", &JlMultiFab::dmap)
        .method("set_val!", &JlMultiFab::set_val)
        .method("set_val_comp!", &JlMultiFab::set_val_comp)
        .method("plus_val!", &JlMultiFab::plus_val)
        .method("mult_val!", &JlMultiFab::mult_val)
        .method("add_from!", &JlMultiFab::add_from)
        .method("copy_from!", &JlMultiFab::copy_from)
        .method("parallel_copy_from!", &JlMultiFab::parallel_copy_from)
        .method("parallel_copy_from_aniso!", &JlMultiFab::parallel_copy_from_aniso)
        .method("saxpy_from!", &JlMultiFab::saxpy_from)
        .method("lincomb_from!", &JlMultiFab::lincomb_from)
        .method("dot_with", &JlMultiFab::dot_with)
        .method("fill_boundary!", &JlMultiFab::fill_boundary)
        .method("fill_boundary_comp!", &JlMultiFab::fill_boundary_comp)
        .method("fill_boundary_nowait!", &JlMultiFab::fill_boundary_nowait)
        .method("fill_boundary_comp_nowait!", &JlMultiFab::fill_boundary_comp_nowait)
        .method("fill_boundary_finish!", &JlMultiFab::fill_boundary_finish)
        .method("sum_boundary!", &JlMultiFab::sum_boundary)
        .method("sum_boundary_comp!", &JlMultiFab::sum_boundary_comp)
        .method("min_val", &JlMultiFab::min_val)
        .method("max_val", &JlMultiFab::max_val)
        .method("norm0", &JlMultiFab::norm0)
        .method("norm1", &JlMultiFab::norm1)
        .method("norm2", &JlMultiFab::norm2)
        .method("sum_val", &JlMultiFab::sum_val);

    mod.method("make_pinned_multifab", [](const JlBoxArray& ba, const JlDistributionMapping& dm,
                                          int ncomp, int ngx, int ngy, int ngz) {
        return JlMultiFab::make_pinned(ba, dm, ncomp, ngx, ngy, ngz);
    });

    // JliMultiFab
    mod.add_type<JliMultiFab>("JliMultiFab")
        .constructor<>()
        .constructor<const JlBoxArray&, const JlDistributionMapping&, int, int>()
        .constructor<const JlBoxArray&, const JlDistributionMapping&, int, int, int, int>()
        .method("n_comp", &JliMultiFab::n_comp)
        .method("n_grow", &JliMultiFab::n_grow)
        .method("size", &JliMultiFab::size)
        .method("local_size", &JliMultiFab::local_size)
        .method("box_array", &JliMultiFab::box_array)
        .method("dmap", &JliMultiFab::dmap)
        .method("set_val!", &JliMultiFab::set_val)
        .method("copy_from!", &JliMultiFab::copy_from)
        .method("parallel_copy_from!", &JliMultiFab::parallel_copy_from)
        .method("parallel_copy_from_aniso!", &JliMultiFab::parallel_copy_from_aniso)
        .method("fill_boundary!", &JliMultiFab::fill_boundary)
        .method("sum_boundary!", &JliMultiFab::sum_boundary)
        .method("min_val", &JliMultiFab::min_val)
        .method("max_val", &JliMultiFab::max_val);

    mod.method("make_pinned_imultifab", [](const JlBoxArray& ba, const JlDistributionMapping& dm,
                                           int ncomp, int ngx, int ngy, int ngz) {
        return JliMultiFab::make_pinned(ba, dm, ncomp, ngx, ngy, ngz);
    });

    // JlTagBoxArray & JlBCRec
    mod.add_type<JlTagBoxArray>("JlTagBoxArray")
        .constructor<>()
        .constructor<const JlBoxArray&, const JlDistributionMapping&, int>()
        .method("size", &JlTagBoxArray::size)
        .method("local_size", &JlTagBoxArray::local_size)
        .method("box_array", &JlTagBoxArray::box_array)
        .method("dmap", &JlTagBoxArray::dmap)
        .method("set_val!", &JlTagBoxArray::set_val);

    mod.add_type<JlBCRec>("JlBCRec")
        .constructor<>()
        .constructor<int, int, int, int, int, int>()
        .method("lo", &JlBCRec::lo)
        .method("hi", &JlBCRec::hi)
        .method("set_lo!", &JlBCRec::set_lo)
        .method("set_hi!", &JlBCRec::set_hi);

    // JlMFIter
    mod.add_type<JlMFIter>("JlMFIter")
        .constructor<const JlMultiFab&, bool>()
        .constructor<const JliMultiFab&, bool>()
        .constructor<const JlTagBoxArray&, bool>()
        .method("is_valid", &JlMFIter::is_valid)
        .method("next!", &JlMFIter::next)
        .method("close!", &JlMFIter::close)
        .method("index", &JlMFIter::index)
        .method("local_tile_index", &JlMFIter::local_tile_index)
        .method("valid_box", &JlMFIter::valid_box)
        .method("tile_box", &JlMFIter::tile_box)
        .method("fab_box", &JlMFIter::fab_box)
        .method("fab_lo", &JlMFIter::fab_lo)
        .method("fab_hi", &JlMFIter::fab_hi)
        .method("ifab_lo", &JlMFIter::ifab_lo)
        .method("ifab_hi", &JlMFIter::ifab_hi)
        .method("tfab_lo", &JlMFIter::tfab_lo)
        .method("tfab_hi", &JlMFIter::tfab_hi)
        .method("data_ptr", &JlMFIter::data_ptr)
        .method("idata_ptr", &JlMFIter::idata_ptr)
        .method("tdata_ptr", &JlMFIter::tdata_ptr)
        .method("fab_info!", &JlMFIter::fab_info)
        .method("ifab_info!", &JlMFIter::ifab_info)
        .method("tfab_info!", &JlMFIter::tfab_info);

    // JlAmrCore
    mod.add_type<JlAmrCore>("JlAmrCore")
        .constructor<const JlRealBox&, int, int, int, int, int,
                     bool, bool, bool, int, int, int, int, int, int, double>()
        .constructor<const JlRealBox&, int, int, int, int, int,
                     bool, bool, bool, int, int, int, int, int, int, double,
                     int, int, int, int>()
        .method("add_refine_box!", &JlAmrCore::add_refine_box)
        .method("clear_refine_boxes!", &JlAmrCore::clear_refine_boxes)
        .method("set_tag_mask!", &JlAmrCore::set_tag_mask)
        .method("set_tag_boxes!", &JlAmrCore::set_tag_boxes)
        .method("clear_tag_masks!", &JlAmrCore::clear_tag_masks)
        .method("set_error_cb!", &JlAmrCore::set_error_cb)
        .method("core_key", &JlAmrCore::core_key)
        .method("ensure_base_grids!", &JlAmrCore::ensure_base_grids)
        .method("_init_from_scratch!", &JlAmrCore::init_from_scratch)
        .method("_regrid_levels!", &JlAmrCore::regrid_levels)
        .method("finest_level", &JlAmrCore::get_finest_level)
        .method("max_level", &JlAmrCore::get_max_level)
        .method("geom", &JlAmrCore::get_geom)
        .method("box_array", &JlAmrCore::get_box_array)
        .method("node_box_array", &JlAmrCore::get_node_box_array)
        .method("dmap", &JlAmrCore::get_dmap)
        .method("ref_ratio", &JlAmrCore::get_ref_ratio)
        .method("set_box_array!", &JlAmrCore::set_box_array)
        .method("set_dmap!", &JlAmrCore::set_dmap)
        .method("set_finest_level!", &JlAmrCore::set_finest_level);

    mod.method("tag_cells_by_value_cpp!", [](JlAmrCore& amr, int lev, const JlMultiFab& mf,
                                             double threshold, int comp0, bool abs_val) {
        return amrex_jl::tag_cells_by_value(amr, lev, mf, threshold, comp0, abs_val);
    });
    mod.method("tag_cells_by_grad_cpp!", [](JlAmrCore& amr, int lev, const JlMultiFab& mf,
                                            double grad_threshold, int comp0) {
        return amrex_jl::tag_cells_by_grad(amr, lev, mf, grad_threshold, comp0);
    });

    // Physical Boundary Conditions & Coarse-Fine Interpolation Utilities
    mod.method("fill_domain_boundary!", [](JlMultiFab& mf, const JlGeometry& geom,
                                           const JlBCRec& bc) {
        amrex_jl::fill_domain_boundary(mf, geom, bc);
    });
    mod.method("fill_domain_boundary_val!", [](JlMultiFab& mf, const JlGeometry& geom,
                                               const JlBCRec& bc, double time,
                                               double vlo_x, double vlo_y, double vlo_z,
                                               double vhi_x, double vhi_y, double vhi_z) {
        amrex_jl::fill_domain_boundary_val(mf, geom, bc, time,
                                           vlo_x, vlo_y, vlo_z, vhi_x, vhi_y, vhi_z);
    });
    mod.method("interp_from_coarse_to_fine!", [](JlMultiFab& coarse, JlMultiFab& fine,
                                                 int icomp, int ncomp,
                                                 int rx, int ry, int rz,
                                                 const JlGeometry& cgeom, const JlGeometry& fgeom,
                                                 int interp_type, int nghost) {
        amrex_jl::interp_from_coarse_to_fine(coarse, fine, icomp, ncomp,
                                             rx, ry, rz, cgeom, fgeom, interp_type, nghost);
    });
    mod.method("interp_from_coarse_to_fine_bc!", [](JlMultiFab& coarse, JlMultiFab& fine,
                                                    int icomp, int ncomp,
                                                    int rx, int ry, int rz,
                                                    const JlGeometry& cgeom, const JlGeometry& fgeom,
                                                    int interp_type, int nghost,
                                                    const JlBCRec& bc,
                                                    double vlo_x, double vlo_y, double vlo_z,
                                                    double vhi_x, double vhi_y, double vhi_z) {
        amrex_jl::interp_from_coarse_to_fine_bc(coarse, fine, icomp, ncomp,
                                                rx, ry, rz, cgeom, fgeom, interp_type, nghost,
                                                bc, vlo_x, vlo_y, vlo_z, vhi_x, vhi_y, vhi_z);
    });
    mod.method("fill_patch_single_level!", [](JlMultiFab& dst, double time,
                                              JlMultiFab& src, int scomp, int dcomp, int ncomp,
                                              const JlGeometry& geom) {
        amrex_jl::fill_patch_single_level(dst, time, src, scomp, dcomp, ncomp, geom);
    });
    mod.method("fill_patch_single_level_bc!", [](JlMultiFab& dst, double time,
                                                 JlMultiFab& src, int scomp, int dcomp, int ncomp,
                                                 const JlGeometry& geom, const JlBCRec& bc,
                                                 double vlo_x, double vlo_y, double vlo_z,
                                                 double vhi_x, double vhi_y, double vhi_z) {
        amrex_jl::fill_patch_single_level_bc(dst, time, src, scomp, dcomp, ncomp, geom, bc,
                                             vlo_x, vlo_y, vlo_z, vhi_x, vhi_y, vhi_z);
    });
    mod.method("fill_patch_two_levels!", [](JlMultiFab& dst, double time,
                                            JlMultiFab& cmf, JlMultiFab& fmf,
                                            int scomp, int dcomp, int ncomp,
                                            const JlGeometry& cgeom, const JlGeometry& fgeom,
                                            int rx, int ry, int rz, int interp_type) {
        amrex_jl::fill_patch_two_levels(dst, time, cmf, fmf, scomp, dcomp, ncomp,
                                        cgeom, fgeom, rx, ry, rz, interp_type);
    });
    mod.method("fill_patch_two_levels_bc!", [](JlMultiFab& dst, double time,
                                               JlMultiFab& cmf, JlMultiFab& fmf,
                                               int scomp, int dcomp, int ncomp,
                                               const JlGeometry& cgeom, const JlGeometry& fgeom,
                                               int rx, int ry, int rz, int interp_type,
                                               const JlBCRec& bc,
                                               double vlo_x, double vlo_y, double vlo_z,
                                               double vhi_x, double vhi_y, double vhi_z) {
        amrex_jl::fill_patch_two_levels_bc(dst, time, cmf, fmf, scomp, dcomp, ncomp,
                                           cgeom, fgeom, rx, ry, rz, interp_type,
                                           bc, vlo_x, vlo_y, vlo_z, vhi_x, vhi_y, vhi_z);
    });
    mod.method("fill_patch_two_levels_time!", [](JlMultiFab& dst, double time,
                                                 JlMultiFab& cmf_old, double t_old,
                                                 JlMultiFab& cmf_new, double t_new,
                                                 JlMultiFab& fmf, double ft,
                                                 int scomp, int dcomp, int ncomp,
                                                 const JlGeometry& cgeom, const JlGeometry& fgeom,
                                                 int rx, int ry, int rz, int interp_type) {
        amrex_jl::fill_patch_two_levels_time(dst, time, cmf_old, t_old, cmf_new, t_new,
                                             fmf, ft, scomp, dcomp, ncomp,
                                             cgeom, fgeom, rx, ry, rz, interp_type);
    });
    mod.method("fill_patch_two_levels_time_bc!", [](JlMultiFab& dst, double time,
                                                    JlMultiFab& cmf_old, double t_old,
                                                    JlMultiFab& cmf_new, double t_new,
                                                    JlMultiFab& fmf, double ft,
                                                    int scomp, int dcomp, int ncomp,
                                                    const JlGeometry& cgeom, const JlGeometry& fgeom,
                                                    int rx, int ry, int rz, int interp_type,
                                                    const JlBCRec& bc,
                                                    double vlo_x, double vlo_y, double vlo_z,
                                                    double vhi_x, double vhi_y, double vhi_z) {
        amrex_jl::fill_patch_two_levels_time_bc(dst, time, cmf_old, t_old, cmf_new, t_new,
                                                fmf, ft, scomp, dcomp, ncomp,
                                                cgeom, fgeom, rx, ry, rz, interp_type,
                                                bc, vlo_x, vlo_y, vlo_z, vhi_x, vhi_y, vhi_z);
    });
    mod.method("interp_faces_from_coarse_to_fine!", [](JlMultiFab& cx, JlMultiFab& cy, JlMultiFab& cz,
                                                       JlMultiFab& fx, JlMultiFab& fy, JlMultiFab& fz,
                                                       int icomp, int ncomp,
                                                       int rx, int ry, int rz,
                                                       const JlGeometry& cgeom, const JlGeometry& fgeom,
                                                       int interp_type, int nghost) {
        amrex_jl::interp_faces_from_coarse_to_fine(cx, cy, cz, fx, fy, fz, icomp, ncomp,
                                                   rx, ry, rz, cgeom, fgeom, interp_type, nghost);
    });
    mod.method("fill_patch_faces_two_levels!", [](JlMultiFab& dx_mf, JlMultiFab& dy_mf, JlMultiFab& dz_mf,
                                                   double time,
                                                   JlMultiFab& cx, JlMultiFab& cy, JlMultiFab& cz,
                                                   JlMultiFab& fx, JlMultiFab& fy, JlMultiFab& fz,
                                                   int scomp, int dcomp, int ncomp,
                                                   const JlGeometry& cgeom, const JlGeometry& fgeom,
                                                   int rx, int ry, int rz, int interp_type) {
        amrex_jl::fill_patch_faces_two_levels(dx_mf, dy_mf, dz_mf, time, cx, cy, cz,
                                              fx, fy, fz, scomp, dcomp, ncomp,
                                              cgeom, fgeom, rx, ry, rz, interp_type);
    });
    mod.method("define_fine_mask!", [](JliMultiFab& out,
                                       const JlBoxArray& cba, const JlDistributionMapping& cdm,
                                       int ngx, int ngy, int ngz,
                                       const JlBoxArray& fba,
                                       int rx, int ry, int rz,
                                       const JlGeometry& cgeom,
                                       int crse_val, int fine_val) {
        amrex_jl::define_fine_mask(out, cba, cdm, ngx, ngy, ngz, fba,
                                   rx, ry, rz, cgeom, crse_val, fine_val);
    });
    mod.method("average_down!", [](const JlMultiFab& fine, JlMultiFab& coarse,
                                   const JlGeometry& fgeom, const JlGeometry& cgeom,
                                   int scomp, int ncomp, int rx, int ry, int rz) {
        amrex_jl::average_down(fine, coarse, fgeom, cgeom, scomp, ncomp, rx, ry, rz);
    });
    mod.method("average_down_nodal!", [](const JlMultiFab& fine, JlMultiFab& coarse,
                                         int rx, int ry, int rz, int nghost) {
        amrex_jl::average_down_nodal(fine, coarse, rx, ry, rz, nghost);
    });
    mod.method("average_down_faces!", [](const JlMultiFab& fx_fine, const JlMultiFab& fy_fine,
                                         const JlMultiFab& fz_fine,
                                         JlMultiFab& fx_crse, JlMultiFab& fy_crse,
                                         JlMultiFab& fz_crse,
                                         int rx, int ry, int rz, const JlGeometry& cgeom) {
        amrex_jl::average_down_faces(fx_fine, fy_fine, fz_fine, fx_crse, fy_crse, fz_crse,
                                     rx, ry, rz, cgeom);
    });
    mod.method("average_down_face!", [](const JlMultiFab& fine, JlMultiFab& crse,
                                        int rx, int ry, int rz, const JlGeometry& cgeom) {
        amrex_jl::average_down_face(fine, crse, rx, ry, rz, cgeom);
    });
    mod.method("average_down_edges!", [](const JlMultiFab& ex_fine, const JlMultiFab& ey_fine,
                                         const JlMultiFab& ez_fine,
                                         JlMultiFab& ex_crse, JlMultiFab& ey_crse,
                                         JlMultiFab& ez_crse,
                                         int rx, int ry, int rz, int ngcrse) {
        amrex_jl::average_down_edges(ex_fine, ey_fine, ez_fine, ex_crse, ey_crse, ez_crse,
                                     rx, ry, rz, ngcrse);
    });

    // Flux Registers
    mod.add_type<JlYAFluxRegister>("JlYAFluxRegister")
        .constructor<>()
        .constructor<const JlBoxArray&, const JlBoxArray&,
                     const JlDistributionMapping&, const JlDistributionMapping&,
                     const JlGeometry&, const JlGeometry&,
                     int, int, int, int, int>()
        .method("reset!", &JlYAFluxRegister::reset)
        .method("crse_add!", &JlYAFluxRegister::crse_add)
        .method("fine_add!", &JlYAFluxRegister::fine_add)
        .method("reflux!", &JlYAFluxRegister::reflux)
        .method("crse_has_work", &JlYAFluxRegister::crse_has_work)
        .method("fine_has_work", &JlYAFluxRegister::fine_has_work);

    mod.add_type<JlEdgeFluxRegister>("JlEdgeFluxRegister")
        .constructor<>()
        .constructor<const JlBoxArray&, const JlBoxArray&,
                     const JlDistributionMapping&, const JlDistributionMapping&,
                     const JlGeometry&, const JlGeometry&, int>()
        .method("reset!", &JlEdgeFluxRegister::reset)
        .method("crse_add!", &JlEdgeFluxRegister::crse_add)
        .method("fine_add!", &JlEdgeFluxRegister::fine_add)
        .method("reflux!", &JlEdgeFluxRegister::reflux);

    // Linear Solvers
    mod.add_type<JlLPInfo>("JlLPInfo")
        .constructor<>()
        .constructor<int, bool, bool, int, int, bool, int>()
        .method("set_max_coarsening_level!", &JlLPInfo::set_max_coarsening_level)
        .method("set_agglomeration!", &JlLPInfo::set_agglomeration)
        .method("set_consolidation!", &JlLPInfo::set_consolidation)
        .method("set_agg_grid_size!", &JlLPInfo::set_agg_grid_size)
        .method("set_con_grid_size!", &JlLPInfo::set_con_grid_size)
        .method("set_metric_term!", &JlLPInfo::set_metric_term)
        .method("set_hidden_direction!", &JlLPInfo::set_hidden_direction);

    mod.add_type<JlMLPoisson>("JlMLPoisson")
        .constructor<>()
        .constructor<const JlGeometry&, const JlBoxArray&, const JlDistributionMapping&, const JlLPInfo&>()
        .method("stage_clear!", &JlMLPoisson::stage_clear)
        .method("stage_push_level!", &JlMLPoisson::stage_push_level)
        .method("define_staged!", &JlMLPoisson::define_staged)
        .method("set_domain_bc!", &JlMLPoisson::set_domain_bc)
        .method("set_domain_bc_loc!", &JlMLPoisson::set_domain_bc_loc)
        .method("set_level_bc_homog!", &JlMLPoisson::set_level_bc_homog)
        .method("set_level_bc!", &JlMLPoisson::set_level_bc)
        .method("set_level_bc_robin!", &JlMLPoisson::set_level_bc_robin)
        .method("set_coarse_fine_bc!", &JlMLPoisson::set_coarse_fine_bc)
        .method("set_coarse_fine_bc_homog!", &JlMLPoisson::set_coarse_fine_bc_homog)
        .method("set_max_order!", &JlMLPoisson::set_max_order)
        .method("get_max_order", &JlMLPoisson::get_max_order)
        .method("set_verbose!", &JlMLPoisson::set_verbose)
        .method("set_enforce_singular_solvable!", &JlMLPoisson::set_enforce_singular_solvable);

    mod.add_type<JlMLABecLaplacian>("JlMLABecLaplacian")
        .constructor<>()
        .constructor<const JlGeometry&, const JlBoxArray&, const JlDistributionMapping&, const JlLPInfo&, int>()
        .method("stage_clear!", &JlMLABecLaplacian::stage_clear)
        .method("stage_push_level!", &JlMLABecLaplacian::stage_push_level)
        .method("define_staged!", &JlMLABecLaplacian::define_staged)
        .method("set_domain_bc!", &JlMLABecLaplacian::set_domain_bc)
        .method("set_domain_bc_loc!", &JlMLABecLaplacian::set_domain_bc_loc)
        .method("set_level_bc_homog!", &JlMLABecLaplacian::set_level_bc_homog)
        .method("set_level_bc!", &JlMLABecLaplacian::set_level_bc)
        .method("set_level_bc_robin!", &JlMLABecLaplacian::set_level_bc_robin)
        .method("set_coarse_fine_bc!", &JlMLABecLaplacian::set_coarse_fine_bc)
        .method("set_coarse_fine_bc_homog!", &JlMLABecLaplacian::set_coarse_fine_bc_homog)
        .method("set_max_order!", &JlMLABecLaplacian::set_max_order)
        .method("get_max_order", &JlMLABecLaplacian::get_max_order)
        .method("set_verbose!", &JlMLABecLaplacian::set_verbose)
        .method("set_enforce_singular_solvable!", &JlMLABecLaplacian::set_enforce_singular_solvable)
        .method("set_scalars!", &JlMLABecLaplacian::set_scalars)
        .method("set_a_coeffs_scalar!", &JlMLABecLaplacian::set_a_coeffs_scalar)
        .method("set_a_coeffs!", &JlMLABecLaplacian::set_a_coeffs)
        .method("set_b_coeffs_scalar!", &JlMLABecLaplacian::set_b_coeffs_scalar)
        .method("set_b_coeffs!", &JlMLABecLaplacian::set_b_coeffs);

    mod.add_type<JlMLNodeLaplacian>("JlMLNodeLaplacian")
        .constructor<>()
        .constructor<const JlGeometry&, const JlBoxArray&, const JlDistributionMapping&, const JlLPInfo&, double>()
        .method("stage_clear!", &JlMLNodeLaplacian::stage_clear)
        .method("stage_push_level!", &JlMLNodeLaplacian::stage_push_level)
        .method("define_staged!", &JlMLNodeLaplacian::define_staged)
        .method("set_domain_bc!", &JlMLNodeLaplacian::set_domain_bc)
        .method("set_max_order!", &JlMLNodeLaplacian::set_max_order)
        .method("get_max_order", &JlMLNodeLaplacian::get_max_order)
        .method("set_verbose!", &JlMLNodeLaplacian::set_verbose)
        .method("set_enforce_singular_solvable!", &JlMLNodeLaplacian::set_enforce_singular_solvable)
        .method("set_sigma!", &JlMLNodeLaplacian::set_sigma)
        .method("set_gauss_seidel!", &JlMLNodeLaplacian::set_gauss_seidel)
        .method("set_harmonic_average!", &JlMLNodeLaplacian::set_harmonic_average)
        .method("comp_divergence_1!", &JlMLNodeLaplacian::comp_divergence_1)
        .method("update_velocity_1!", &JlMLNodeLaplacian::update_velocity_1);

    mod.add_type<JlMLMG>("JlMLMG")
        .constructor<JlMLPoisson&>()
        .constructor<JlMLABecLaplacian&>()
        .constructor<JlMLNodeLaplacian&>()
        .method("set_verbose!", &JlMLMG::set_verbose)
        .method("set_bottom_verbose!", &JlMLMG::set_bottom_verbose)
        .method("set_max_iter!", &JlMLMG::set_max_iter)
        .method("set_max_fmg_iter!", &JlMLMG::set_max_fmg_iter)
        .method("set_fixed_iter!", &JlMLMG::set_fixed_iter)
        .method("set_pre_smooth!", &JlMLMG::set_pre_smooth)
        .method("set_post_smooth!", &JlMLMG::set_post_smooth)
        .method("set_final_smooth!", &JlMLMG::set_final_smooth)
        .method("set_bottom_smooth!", &JlMLMG::set_bottom_smooth)
        .method("set_bottom_solver!", &JlMLMG::set_bottom_solver)
        .method("set_bottom_max_iter!", &JlMLMG::set_bottom_max_iter)
        .method("set_bottom_tolerance!", &JlMLMG::set_bottom_tolerance)
        .method("set_bottom_tolerance_abs!", &JlMLMG::set_bottom_tolerance_abs)
        .method("set_final_fill_bc!", &JlMLMG::set_final_fill_bc)
        .method("num_amr_levels", &JlMLMG::num_amr_levels)
        .method("get_init_residual", &JlMLMG::get_init_residual)
        .method("get_final_residual", &JlMLMG::get_final_residual)
        .method("get_init_rhs", &JlMLMG::get_init_rhs)
        .method("stage_clear!", &JlMLMG::stage_clear)
        .method("stage_push_sol_rhs!", &JlMLMG::stage_push_sol_rhs)
        .method("stage_push_out_sol_rhs!", &JlMLMG::stage_push_out_sol_rhs)
        .method("stage_push_out_in!", &JlMLMG::stage_push_out_in)
        .method("stage_push_face_vec!", &JlMLMG::stage_push_face_vec)
        .method("stage_push_out!", &JlMLMG::stage_push_out)
        .method("solve_staged!", &JlMLMG::solve_staged)
        .method("get_grad_solution_staged!", &JlMLMG::get_grad_solution_staged)
        .method("get_fluxes_face_staged!", &JlMLMG::get_fluxes_face_staged)
        .method("get_fluxes_cc_staged!", &JlMLMG::get_fluxes_cc_staged)
        .method("comp_residual_staged!", &JlMLMG::comp_residual_staged)
        .method("apply_staged!", &JlMLMG::apply_staged);

    mod.method("sum_fine_to_coarse_nodal!", [](JlMultiFab& coarse, const JlMultiFab& fine,
                                               int icomp, int ncomp,
                                               int rx, int ry, int rz) {
        amrex_jl::sum_fine_to_coarse_nodal(coarse, fine, icomp, ncomp, rx, ry, rz);
    });

    // JlParticleContainer, JlParIter & JlDenseBins
    mod.add_type<JlParticleContainer>("JlParticleContainer")
        .constructor<JlAmrCore&, int, int>()
        .constructor<const JlGeometry&, const JlDistributionMapping&, const JlBoxArray&, int, int>()
        .method("reserve_and_resize_data!", &JlParticleContainer::reserve_and_resize_data)
        .method("ensure_tile!", &JlParticleContainer::ensure_tile)
        .method("resize_tile!", &JlParticleContainer::resize_tile)
        .method("tile_num_particles", &JlParticleContainer::tile_num_particles)
        .method("tile_idcpu_ptr", &JlParticleContainer::tile_idcpu_ptr)
        .method("tile_pos_ptr", &JlParticleContainer::tile_pos_ptr)
        .method("tile_real_ptr", &JlParticleContainer::tile_real_ptr)
        .method("tile_int_ptr", &JlParticleContainer::tile_int_ptr)
        .method("redistribute!", &JlParticleContainer::redistribute)
        .method("total_number_of_particles", &JlParticleContainer::total_number_of_particles)
        .method("number_of_particles_at_level", &JlParticleContainer::number_of_particles_at_level)
        .method("clear_particles!", &JlParticleContainer::clear_particles)
        .method("write_plotfile", &JlParticleContainer::write_plotfile)
        .method("checkpoint", &JlParticleContainer::checkpoint)
        .method("restart!", &JlParticleContainer::restart)
        .method("write_plotfile_hdf5", &JlParticleContainer::write_plotfile_hdf5)
        .method("checkpoint_hdf5", &JlParticleContainer::checkpoint_hdf5)
        .method("restart_hdf5!", &JlParticleContainer::restart_hdf5);

    mod.add_type<JlParIter>("JlParIter")
        .constructor<JlParticleContainer&, int>()
        .method("is_valid", &JlParIter::is_valid)
        .method("next!", &JlParIter::next)
        .method("close!", &JlParIter::close)
        .method("index", &JlParIter::index)
        .method("local_tile_index", &JlParIter::local_tile_index)
        .method("valid_box", &JlParIter::valid_box)
        .method("tile_box", &JlParIter::tile_box)
        .method("num_particles", &JlParIter::num_particles)
        .method("resize_tile!", &JlParIter::resize_tile)
        .method("idcpu_ptr", &JlParIter::idcpu_ptr)
        .method("pos_ptr", &JlParIter::pos_ptr)
        .method("real_ptr", &JlParIter::real_ptr)
        .method("int_ptr", &JlParIter::int_ptr);

    mod.add_type<JlDenseBins>("JlDenseBins")
        .constructor<>()
        .method("build_particle_bins!", &JlDenseBins::build_particle_bins);

    mod.method("next_particle_id", []() { return amrex_jl::next_particle_id(); });

    // Plotfile & VisMF I/O
    mod.method("write_single_level_plotfile", [](const std::string& plotfilename,
                                                 const JlMultiFab& mf,
                                                 const std::string& varnames_csv,
                                                 const JlGeometry& geom,
                                                 double time, int level_step) {
        amrex_jl::write_single_level_plotfile(plotfilename, mf, varnames_csv,
                                              geom, time, level_step);
    });
    mod.method("write_two_level_plotfile", [](const std::string& plotfilename,
                                              const JlMultiFab& mf0,
                                              const JlMultiFab& mf1,
                                              const std::string& varnames_csv,
                                              const JlGeometry& geom0,
                                              const JlGeometry& geom1,
                                              double time, int step,
                                              int rx, int ry, int rz) {
        amrex_jl::write_two_level_plotfile(plotfilename, mf0, mf1, varnames_csv,
                                           geom0, geom1, time, step, rx, ry, rz);
    });
    mod.method("plotfile_stage_clear!", []() { amrex_jl::plotfile_stage_clear(); });
    mod.method("plotfile_stage_push_level!", [](const JlMultiFab& mf,
                                                const JlGeometry& geom,
                                                int step,
                                                int rx, int ry, int rz) {
        amrex_jl::plotfile_stage_push_level(mf, geom, step, rx, ry, rz);
    });
    mod.method("write_staged_multilevel_plotfile", [](const std::string& plotfilename,
                                                      const std::string& varnames_csv,
                                                      double time) {
        amrex_jl::write_staged_multilevel_plotfile(plotfilename, varnames_csv, time);
    });
    mod.method("write_single_level_plotfile_hdf5", [](const std::string& plotfilename,
                                                      const JlMultiFab& mf,
                                                      const std::string& varnames_csv,
                                                      const JlGeometry& geom,
                                                      double time, int level_step,
                                                      const std::string& compression) {
        amrex_jl::write_single_level_plotfile_hdf5(plotfilename, mf, varnames_csv,
                                                   geom, time, level_step, compression);
    });
    mod.method("write_staged_multilevel_plotfile_hdf5", [](const std::string& plotfilename,
                                                           const std::string& varnames_csv,
                                                           double time,
                                                           const std::string& compression) {
        amrex_jl::write_staged_multilevel_plotfile_hdf5(plotfilename, varnames_csv,
                                                        time, compression);
    });
    mod.method("vismf_write", [](const JlMultiFab& mf, const std::string& name) {
        return amrex_jl::vismf_write(mf, name);
    });
    mod.method("vismf_read!", [](JlMultiFab& mf, const std::string& name) {
        amrex_jl::vismf_read(mf, name);
    });
    mod.method("vismf_exist", [](const std::string& name) {
        return amrex_jl::vismf_exist(name);
    });
}
