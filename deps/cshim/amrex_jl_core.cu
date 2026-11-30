#include "amrex_jl_core.hpp"

#include <AMReX.H>
#if __has_include(<AMReX_Version.H>)
#include <AMReX_Version.H>
#endif
#include <AMReX_AmrCore.H>
#include <AMReX_AmrParticles.H>
#include <AMReX_BCRec.H>
#include <AMReX_BCUtil.H>
#include <AMReX_BC_TYPES.H>
#include <AMReX_Box.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DenseBins.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_EdgeFluxRegister.H>
#include <AMReX_FillPatchUtil.H>
#include <AMReX_Geometry.H>
#include <AMReX_Gpu.H>
#include <AMReX_Interpolater.H>
#include <AMReX_MFIter.H>
#include <AMReX_MLABecLaplacian.H>
#include <AMReX_MLMG.H>
#include <AMReX_MLNodeLaplacian.H>
#include <AMReX_MLPoisson.H>
#include <AMReX_Math.H>
#include <AMReX_MultiFab.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Particle.H>
#include <AMReX_ParticleTile.H>
#include <AMReX_PhysBCFunct.H>
#include <AMReX_PlotFileUtil.H>
#ifdef AMREX_USE_HDF5
#include <AMReX_PlotFileUtilHDF5.H>
#endif
#include <AMReX_RealBox.H>
#include <AMReX_TagBox.H>
#include <AMReX_Utility.H>
#include <AMReX_VisMF.H>
#include <AMReX_YAFluxRegister.H>
#include <AMReX_iMultiFab.H>

#include <algorithm>
#include <array>
#include <climits>
#include <csignal>
#include <cstring>
#include <sstream>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef AMREX_USE_MPI
#include <mpi.h>
#endif

// ============================================================================
// Internal AMReX Helpers
// ============================================================================

namespace amrex_jl_detail {

template <class FAB>
class PhysBCFunctNoOpFab {
public:
    void operator()(amrex::FabArray<FAB>& /*mf*/, int /*dcomp*/, int /*ncomp*/,
                    amrex::IntVect const& /*nghost*/, amrex::Real /*time*/,
                    int /*bccomp*/) {}
};

struct ExtDirFillOp {
    amrex::Real val_lo[3] = {amrex::Real(0), amrex::Real(0), amrex::Real(0)};
    amrex::Real val_hi[3] = {amrex::Real(0), amrex::Real(0), amrex::Real(0)};

    AMREX_GPU_HOST_DEVICE
    void operator()(const amrex::IntVect& iv, amrex::Array4<amrex::Real> const& dest,
                    int dcomp, int numcomp, amrex::GeometryData const& geom,
                    amrex::Real /*time*/, const amrex::BCRec* bcr,
                    int bcomp, int /*orig_comp*/) const noexcept {
        const auto& dom = geom.Domain();
        const int* dlo = dom.loVect();
        const int* dhi = dom.hiVect();
        for (int n = 0; n < numcomp; ++n) {
            const amrex::BCRec& bc = bcr[bcomp + n];
            for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
                if (iv[dir] < dlo[dir] &&
                    (bc.lo(dir) == amrex::BCType::ext_dir ||
                     bc.lo(dir) == amrex::BCType::ext_dir_cc)) {
                    dest(iv, dcomp + n) = val_lo[dir];
                } else if (iv[dir] > dhi[dir] &&
                           (bc.hi(dir) == amrex::BCType::ext_dir ||
                            bc.hi(dir) == amrex::BCType::ext_dir_cc)) {
                    dest(iv, dcomp + n) = val_hi[dir];
                }
            }
        }
    }
};

std::vector<std::string> split_varnames(const std::string& joined, int ncomp) {
    std::vector<std::string> res;
    if (!joined.empty()) {
        std::stringstream ss(joined);
        std::string item;
        while (std::getline(ss, item, ',')) {
            res.push_back(item);
        }
    }
    while (static_cast<int>(res.size()) < ncomp) {
        res.push_back("var_" + std::to_string(res.size() + 1));
    }
    return res;
}

amrex::Interpolater* get_interpolater(int interp_type) {
    switch (interp_type) {
        case 0: return &amrex::cell_cons_interp;
        case 1: return &amrex::node_bilinear_interp;
        case 2: return &amrex::pc_interp;
        case 3: return &amrex::quadratic_interp;
        case 4: return &amrex::face_divfree_interp;
        default: return &amrex::cell_cons_interp;
    }
}

using PureSoAParticleContainer =
    amrex::AmrParticleContainer_impl<amrex::SoAParticle<AMREX_SPACEDIM, 0>,
                                     AMREX_SPACEDIM, 0>;
using PureSoAParIter = amrex::ParIterSoA<AMREX_SPACEDIM, 0>;
using PureSoAConstPTD = PureSoAParticleContainer::ParticleTileType::ConstParticleTileDataType;

using ErrorEstCallbackFn = void (*)(uint64_t, int, uint64_t, double);

class AmrCoreImpl : public amrex::AmrCore {
private:
    static amrex::Geometry make_base_geom(const amrex::RealBox& rb, int nx, int ny, int nz,
                                          int coord, bool px, bool py, bool pz) {
        amrex::Box dom(amrex::IntVect(0, 0, 0), amrex::IntVect(nx - 1, ny - 1, nz - 1));
        amrex::Array<int, AMREX_SPACEDIM> is_per{int(px), int(py), int(pz)};
        return amrex::Geometry(dom, rb, coord, is_per);
    }

    static amrex::AmrInfo make_amr_info(int max_level_in, int ny, int nz,
                                        int max_grid_x, int max_grid_y, int max_grid_z,
                                        int block_x, int block_y, int block_z,
                                        double grid_eff,
                                        int rrx = 2, int rry = 2, int rrz = 2,
                                        int n_err_buf = 1) {
        amrex::AmrInfo info;
        info.max_level = max_level_in;
        info.ref_ratio.assign(std::max(1, max_level_in),
                              amrex::IntVect(rrx, (ny == 1) ? 1 : rry, (nz == 1) ? 1 : rrz));
        info.blocking_factor.assign(max_level_in + 1,
                                    amrex::IntVect(block_x, (ny == 1) ? 1 : block_y, (nz == 1) ? 1 : block_z));
        info.max_grid_size.assign(max_level_in + 1,
                                  amrex::IntVect(max_grid_x, max_grid_y, max_grid_z));
        info.n_error_buf.assign(std::max(1, max_level_in), amrex::IntVect(n_err_buf));
        info.grid_eff = static_cast<amrex::Real>(grid_eff);
        return info;
    }

public:
    std::vector<std::vector<amrex::RealBox>> refine_boxes;
    std::vector<std::unique_ptr<amrex::iMultiFab>> tag_masks;
    std::vector<std::unique_ptr<amrex::TagBoxArray>> tag_boxes;
    ErrorEstCallbackFn error_cb = nullptr;

    AmrCoreImpl(const amrex::RealBox& rb, int max_level_in,
                int nx, int ny, int nz, int coord,
                bool px, bool py, bool pz,
                int max_grid_x, int max_grid_y, int max_grid_z,
                int block_x, int block_y, int block_z,
                double grid_eff,
                int rrx = 2, int rry = 2, int rrz = 2,
                int n_err_buf = 1)
        : amrex::AmrCore(
              make_base_geom(rb, nx, ny, nz, coord, px, py, pz),
              make_amr_info(max_level_in, ny, nz, max_grid_x, max_grid_y, max_grid_z,
                            block_x, block_y, block_z, grid_eff,
                            rrx, rry, rrz, n_err_buf)) {
        refine_boxes.resize(std::max(1, max_level_in));
        tag_masks.resize(std::max(1, max_level_in));
        tag_boxes.resize(std::max(1, max_level_in));
    }

    ~AmrCoreImpl() override {
        for (auto& m : tag_masks) {
            if (!amrex::Initialized()) {
                m.release();
            } else {
                m.reset();
            }
        }
        for (auto& t : tag_boxes) {
            if (!amrex::Initialized()) {
                t.release();
            } else {
                t.reset();
            }
        }
    }

    void set_box_array_pub(int lev, const amrex::BoxArray& ba) { SetBoxArray(lev, ba); }
    void set_dmap_pub(int lev, const amrex::DistributionMapping& dm) { SetDistributionMap(lev, dm); }
    void set_finest_level_pub(int lev) { SetFinestLevel(lev); }

    void MakeNewLevelFromScratch(int lev, amrex::Real /*time*/,
                                 const amrex::BoxArray& ba,
                                 const amrex::DistributionMapping& dm) override {
        SetBoxArray(lev, ba);
        SetDistributionMap(lev, dm);
    }

    void MakeNewLevelFromCoarse(int lev, amrex::Real /*time*/,
                                const amrex::BoxArray& ba,
                                const amrex::DistributionMapping& dm) override {
        SetBoxArray(lev, ba);
        SetDistributionMap(lev, dm);
    }

    void RemakeLevel(int lev, amrex::Real /*time*/,
                     const amrex::BoxArray& ba,
                     const amrex::DistributionMapping& dm) override {
        SetBoxArray(lev, ba);
        SetDistributionMap(lev, dm);
    }

    void ClearLevel(int lev) override {
        ClearBoxArray(lev);
        ClearDistributionMap(lev);
    }

    void ErrorEst(int lev, amrex::TagBoxArray& tags, amrex::Real time,
                  int /*ngrow*/) override {
        if (error_cb != nullptr) {
            error_cb(reinterpret_cast<uint64_t>(this), lev,
                     reinterpret_cast<uint64_t>(&tags), static_cast<double>(time));
        }

        if (lev >= 0 && lev < static_cast<int>(refine_boxes.size())) {
            amrex::Vector<amrex::RealBox> host_rboxes;
            for (int rlev = lev; rlev < static_cast<int>(refine_boxes.size()); ++rlev) {
                for (const auto& rbox : refine_boxes[rlev]) {
                    host_rboxes.push_back(rbox);
                }
            }
            if (!host_rboxes.empty()) {
                amrex::Gpu::DeviceVector<amrex::RealBox> dev_rboxes(host_rboxes.size());
                amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice,
                                      host_rboxes.begin(), host_rboxes.end(),
                                      dev_rboxes.begin());
                amrex::Gpu::streamSynchronize();
                const amrex::RealBox* rbox_ptr = dev_rboxes.data();
                const int n_rboxes = static_cast<int>(dev_rboxes.size());
                const auto geomdata = Geom(lev).data();
                const auto tag_val = amrex::TagBox::SET;

                for (amrex::MFIter mfi(tags); mfi.isValid(); ++mfi) {
                    const amrex::Box& bx = mfi.validbox();
                    auto tag_arr = tags.array(mfi);
                    amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                        const amrex::Real x = geomdata.ProbLo(0) + (i + amrex::Real(0.5)) * geomdata.CellSize(0);
                        const amrex::Real y = geomdata.ProbLo(1) + (j + amrex::Real(0.5)) * geomdata.CellSize(1);
                        const amrex::Real z = geomdata.ProbLo(2) + (k + amrex::Real(0.5)) * geomdata.CellSize(2);
                        for (int r = 0; r < n_rboxes; ++r) {
                            const amrex::RealBox& rb = rbox_ptr[r];
                            if (x >= rb.lo(0) && x <= rb.hi(0) &&
                                y >= rb.lo(1) && y <= rb.hi(1) &&
                                z >= rb.lo(2) && z <= rb.hi(2)) {
                                tag_arr(i, j, k) = tag_val;
                                break;
                            }
                        }
                    });
                }
                amrex::Gpu::streamSynchronize();
            }
        }

        if (lev >= 0 && lev < static_cast<int>(tag_masks.size()) && tag_masks[lev] != nullptr) {
            const auto& mask = *tag_masks[lev];
            const auto tag_set = amrex::TagBox::SET;
            const auto tag_clear = amrex::TagBox::CLEAR;
            for (amrex::MFIter mfi(tags); mfi.isValid(); ++mfi) {
                const amrex::Box& bx = mfi.validbox() & mask[mfi].box();
                if (bx.ok()) {
                    auto tag_arr = tags.array(mfi);
                    auto m_arr = mask.const_array(mfi);
                    amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                        const int v = m_arr(i, j, k);
                        if (v > 0) {
                            tag_arr(i, j, k) = tag_set;
                        } else if (v < 0) {
                            tag_arr(i, j, k) = tag_clear;
                        }
                    });
                }
            }
        }

        if (lev >= 0 && lev < static_cast<int>(tag_boxes.size()) && tag_boxes[lev] != nullptr) {
            const auto& tb = *tag_boxes[lev];
            const auto tag_set = amrex::TagBox::SET;
            for (amrex::MFIter mfi(tags); mfi.isValid(); ++mfi) {
                const amrex::Box& bx = mfi.validbox() & tb[mfi].box();
                if (bx.ok()) {
                    auto tag_arr = tags.array(mfi);
                    auto src_arr = tb.const_array(mfi);
                    amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                        if (src_arr(i, j, k) == tag_set) {
                            tag_arr(i, j, k) = tag_set;
                        }
                    });
                }
            }
        }
    }
};

struct PlotfileStage {
    std::vector<const amrex::MultiFab*> mfs;
    std::vector<amrex::Geometry> geoms;
    std::vector<int> steps;
    std::vector<amrex::IntVect> ref_ratios;

    void clear() {
        mfs.clear();
        geoms.clear();
        steps.clear();
        ref_ratios.clear();
    }
};

PlotfileStage g_plotfile_stage;

struct NodalScratchCache {
    std::unique_ptr<amrex::MultiFab> mf;
    amrex::BoxArray ba;
    amrex::DistributionMapping dm;
    int ncomp = -1;

    amrex::MultiFab& get(const amrex::MultiFab& target, int nc) {
        if (!mf || ncomp != nc || ba != target.boxArray() || dm != target.DistributionMap()) {
            ba = target.boxArray();
            dm = target.DistributionMap();
            ncomp = nc;
            mf = std::make_unique<amrex::MultiFab>(ba, dm, nc, 0);
        }
        return *mf;
    }

    void reset() {
        mf.reset();
        ba = amrex::BoxArray();
        dm = amrex::DistributionMapping();
        ncomp = -1;
    }
};

NodalScratchCache g_nodal_scratch;

} // namespace amrex_jl_detail

using namespace amrex_jl_detail;

// ============================================================================
// PIMPL Struct Impl Definitions
// ============================================================================

struct JlBox::Impl {
    amrex::Box box;
    Impl() = default;
    explicit Impl(const amrex::Box& b) : box(b) {}
};

struct JlRealBox::Impl {
    amrex::RealBox rbox;
    Impl() = default;
    explicit Impl(const amrex::RealBox& rb) : rbox(rb) {}
};

struct JlGeometry::Impl {
    amrex::Geometry geom;
    Impl() = default;
    explicit Impl(const amrex::Geometry& g) : geom(g) {}
};

struct JlBoxArray::Impl {
    amrex::BoxArray ba;
    Impl() = default;
    explicit Impl(const amrex::BoxArray& b) : ba(b) {}
    explicit Impl(const amrex::Box& bx) : ba(bx) {}
    ~Impl() {
        if (!amrex::Initialized()) {
            new (&ba) amrex::BoxArray();
        }
    }
};

struct JlDistributionMapping::Impl {
    amrex::DistributionMapping dm;
    Impl() = default;
    explicit Impl(const amrex::DistributionMapping& d) : dm(d) {}
    explicit Impl(const amrex::BoxArray& ba) : dm(ba) {}
    ~Impl() {
        if (!amrex::Initialized()) {
            new (&dm) amrex::DistributionMapping();
        }
    }
};

struct JlMultiFab::Impl {
    std::unique_ptr<amrex::MultiFab> mf;
    Impl() : mf(std::make_unique<amrex::MultiFab>()) {}
    explicit Impl(std::unique_ptr<amrex::MultiFab> ptr) : mf(std::move(ptr)) {}
    ~Impl() {
        if (!amrex::Initialized()) {
            mf.release();
        }
    }
};

struct JliMultiFab::Impl {
    std::unique_ptr<amrex::iMultiFab> imf;
    Impl() : imf(std::make_unique<amrex::iMultiFab>()) {}
    explicit Impl(std::unique_ptr<amrex::iMultiFab> ptr) : imf(std::move(ptr)) {}
    ~Impl() {
        if (!amrex::Initialized()) {
            imf.release();
        }
    }
};

struct JlTagBoxArray::Impl {
    std::unique_ptr<amrex::TagBoxArray> tags;
    Impl() : tags(nullptr) {}
    explicit Impl(std::unique_ptr<amrex::TagBoxArray> ptr) : tags(std::move(ptr)) {}
    ~Impl() {
        if (!amrex::Initialized()) {
            tags.release();
        }
    }
};

struct JlBCRec::Impl {
    amrex::BCRec bcr;
    Impl()
        : bcr(amrex::BCType::int_dir, amrex::BCType::int_dir, amrex::BCType::int_dir,
              amrex::BCType::int_dir, amrex::BCType::int_dir, amrex::BCType::int_dir) {}
    explicit Impl(const amrex::BCRec& b) : bcr(b) {}
    Impl(int lox, int loy, int loz, int hix, int hiy, int hiz)
        : bcr(lox, loy, loz, hix, hiy, hiz) {}
};

struct JlMFIter::Impl {
    std::unique_ptr<amrex::MFIter> mfi;
    explicit Impl(std::unique_ptr<amrex::MFIter> ptr) : mfi(std::move(ptr)) {}
    ~Impl() {
        if (!amrex::Initialized()) {
            mfi.release();
        }
    }
};

struct JlAmrCore::Impl {
    std::shared_ptr<AmrCoreImpl> core;
    explicit Impl(std::shared_ptr<AmrCoreImpl> ptr) : core(std::move(ptr)) {}
    ~Impl() {
        if (!amrex::Initialized()) {
            new (&core) std::shared_ptr<AmrCoreImpl>();
        }
    }
};

struct JlParticleContainer::Impl {
    std::shared_ptr<AmrCoreImpl> amr_ref;
    std::unique_ptr<PureSoAParticleContainer> pc;
    int num_runtime_real = 0;
    int num_runtime_int = 0;

    Impl(std::shared_ptr<AmrCoreImpl> ref,
         std::unique_ptr<PureSoAParticleContainer> ptr,
         int nr, int ni)
        : amr_ref(std::move(ref)), pc(std::move(ptr)),
          num_runtime_real(nr), num_runtime_int(ni) {}

    ~Impl() {
        if (!amrex::Initialized()) {
            pc.release();
            new (&amr_ref) std::shared_ptr<AmrCoreImpl>();
        } else {
            pc.reset();
            amr_ref.reset();
        }
    }
};

struct JlParIter::Impl {
    std::unique_ptr<PureSoAParIter> pti;
    explicit Impl(std::unique_ptr<PureSoAParIter> ptr) : pti(std::move(ptr)) {}
    ~Impl() {
        if (!amrex::Initialized()) {
            pti.release();
        }
    }
};

struct JlDenseBins::Impl {
    amrex::DenseBins<PureSoAConstPTD> bins;
};

struct JlYAFluxRegister::Impl {
    std::unique_ptr<amrex::YAFluxRegister> fr;
    Impl() : fr(std::make_unique<amrex::YAFluxRegister>()) {}
    explicit Impl(std::unique_ptr<amrex::YAFluxRegister> ptr) : fr(std::move(ptr)) {}
    ~Impl() {
        if (!amrex::Initialized()) {
            fr.release();
        }
    }
};

struct JlEdgeFluxRegister::Impl {
    std::unique_ptr<amrex::EdgeFluxRegister> efr;
    Impl() : efr(std::make_unique<amrex::EdgeFluxRegister>()) {}
    explicit Impl(std::unique_ptr<amrex::EdgeFluxRegister> ptr) : efr(std::move(ptr)) {}
    ~Impl() {
        if (!amrex::Initialized()) {
            efr.release();
        }
    }
};

struct JlLPInfo::Impl {
    amrex::LPInfo info;
    Impl() = default;
    explicit Impl(const amrex::LPInfo& i) : info(i) {}
};

struct JlMLPoisson::Impl {
    std::unique_ptr<amrex::MLPoisson> op;
    amrex::Vector<amrex::Geometry> staged_geom;
    amrex::Vector<amrex::BoxArray> staged_ba;
    amrex::Vector<amrex::DistributionMapping> staged_dm;

    Impl() : op(std::make_unique<amrex::MLPoisson>()) {}
    explicit Impl(std::unique_ptr<amrex::MLPoisson> ptr) : op(std::move(ptr)) {}
    ~Impl() {
        if (!amrex::Initialized()) {
            op.release();
            new (&staged_geom) amrex::Vector<amrex::Geometry>();
            new (&staged_ba) amrex::Vector<amrex::BoxArray>();
            new (&staged_dm) amrex::Vector<amrex::DistributionMapping>();
        }
    }
};

struct JlMLABecLaplacian::Impl {
    std::unique_ptr<amrex::MLABecLaplacian> op;
    amrex::Vector<amrex::Geometry> staged_geom;
    amrex::Vector<amrex::BoxArray> staged_ba;
    amrex::Vector<amrex::DistributionMapping> staged_dm;

    Impl() : op(std::make_unique<amrex::MLABecLaplacian>()) {}
    explicit Impl(std::unique_ptr<amrex::MLABecLaplacian> ptr) : op(std::move(ptr)) {}
    ~Impl() {
        if (!amrex::Initialized()) {
            op.release();
            new (&staged_geom) amrex::Vector<amrex::Geometry>();
            new (&staged_ba) amrex::Vector<amrex::BoxArray>();
            new (&staged_dm) amrex::Vector<amrex::DistributionMapping>();
        }
    }
};

struct JlMLNodeLaplacian::Impl {
    std::unique_ptr<amrex::MLNodeLaplacian> op;
    amrex::Vector<amrex::Geometry> staged_geom;
    amrex::Vector<amrex::BoxArray> staged_ba;
    amrex::Vector<amrex::DistributionMapping> staged_dm;

    Impl() : op(std::make_unique<amrex::MLNodeLaplacian>()) {}
    explicit Impl(std::unique_ptr<amrex::MLNodeLaplacian> ptr) : op(std::move(ptr)) {}
    ~Impl() {
        if (!amrex::Initialized()) {
            op.release();
            new (&staged_geom) amrex::Vector<amrex::Geometry>();
            new (&staged_ba) amrex::Vector<amrex::BoxArray>();
            new (&staged_dm) amrex::Vector<amrex::DistributionMapping>();
        }
    }
};

struct JlMLMG::Impl {
    std::unique_ptr<amrex::MLMG> mlmg;
    amrex::Vector<amrex::MultiFab*> staged_sol;
    amrex::Vector<amrex::MultiFab const*> staged_rhs;
    amrex::Vector<amrex::MultiFab*> staged_out;
    amrex::Vector<amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>> staged_face_vec;

    explicit Impl(std::unique_ptr<amrex::MLMG> ptr) : mlmg(std::move(ptr)) {}
    ~Impl() {
        if (!amrex::Initialized()) {
            mlmg.release();
            new (&staged_sol) amrex::Vector<amrex::MultiFab*>();
            new (&staged_rhs) amrex::Vector<amrex::MultiFab const*>();
            new (&staged_out) amrex::Vector<amrex::MultiFab*>();
            new (&staged_face_vec) amrex::Vector<amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>>();
        }
    }
};

// ============================================================================
// JlBox
// ============================================================================

JlBox::JlBox() : impl(std::make_unique<Impl>()) {}
JlBox::JlBox(const JlBox& other) : impl(std::make_unique<Impl>(other.impl->box)) {}
JlBox& JlBox::operator=(const JlBox& other) {
    if (this != &other) {
        impl = std::make_unique<Impl>(other.impl->box);
    }
    return *this;
}
JlBox::JlBox(JlBox&& other) noexcept = default;
JlBox& JlBox::operator=(JlBox&& other) noexcept = default;
JlBox::~JlBox() = default;

JlBox::JlBox(int lox, int loy, int loz, int hix, int hiy, int hiz)
    : impl(std::make_unique<Impl>(amrex::Box(amrex::IntVect(lox, loy, loz),
                                             amrex::IntVect(hix, hiy, hiz)))) {}
JlBox::JlBox(int lox, int loy, int loz, int hix, int hiy, int hiz,
             int tx, int ty, int tz)
    : impl(std::make_unique<Impl>(amrex::Box(amrex::IntVect(lox, loy, loz),
                                             amrex::IntVect(hix, hiy, hiz),
                                             amrex::IntVect(tx, ty, tz)))) {}

static inline JlBox wrap_box(const amrex::Box& b) {
    JlBox out;
    out.impl->box = b;
    return out;
}

int JlBox::lo(int dir) const { return impl->box.smallEnd(dir); }
int JlBox::hi(int dir) const { return impl->box.bigEnd(dir); }
int JlBox::length(int dir) const { return impl->box.length(dir); }
bool JlBox::is_nodal(int dir) const { return impl->box.type(dir) == amrex::IndexType::NODE; }
int64_t JlBox::num_pts() const { return impl->box.numPts(); }
bool JlBox::is_empty() const { return !impl->box.ok(); }
bool JlBox::contains(int i, int j, int k) const {
    return impl->box.contains(amrex::IntVect(i, j, k));
}
JlBox JlBox::surrounding_nodes() const { return wrap_box(amrex::surroundingNodes(impl->box)); }
JlBox JlBox::surrounding_nodes_dir(int dir) const {
    return wrap_box(amrex::surroundingNodes(impl->box, dir));
}
JlBox JlBox::enclosed_cells() const { return wrap_box(amrex::enclosedCells(impl->box)); }
JlBox JlBox::enclosed_cells_dir(int dir) const {
    return wrap_box(amrex::enclosedCells(impl->box, dir));
}
JlBox JlBox::grow(int n) const {
    amrex::Box b = impl->box;
    b.grow(n);
    return wrap_box(b);
}
JlBox JlBox::grow_aniso(int nx, int ny, int nz) const {
    amrex::Box b = impl->box;
    b.grow(amrex::IntVect(nx, ny, nz));
    return wrap_box(b);
}
JlBox JlBox::coarsen(int rx, int ry, int rz) const {
    return wrap_box(amrex::coarsen(impl->box, amrex::IntVect(rx, ry, rz)));
}
JlBox JlBox::refine(int rx, int ry, int rz) const {
    return wrap_box(amrex::refine(impl->box, amrex::IntVect(rx, ry, rz)));
}
JlBox JlBox::shift(int sx, int sy, int sz) const {
    return wrap_box(amrex::shift(impl->box, amrex::IntVect(sx, sy, sz)));
}
bool JlBox::intersects(const JlBox& other) const {
    return impl->box.intersects(other.impl->box);
}
JlBox JlBox::intersect(const JlBox& other) const {
    return wrap_box(impl->box & other.impl->box);
}
void JlBox::fill_bounds(int32_t* out6) const {
    const auto l = impl->box.smallEnd();
    const auto h = impl->box.bigEnd();
    out6[0] = l[0]; out6[1] = l[1]; out6[2] = l[2];
    out6[3] = h[0]; out6[4] = h[1]; out6[5] = h[2];
}

// ============================================================================
// JlRealBox
// ============================================================================

JlRealBox::JlRealBox() : impl(std::make_unique<Impl>()) {}
JlRealBox::JlRealBox(const JlRealBox& other) : impl(std::make_unique<Impl>(other.impl->rbox)) {}
JlRealBox& JlRealBox::operator=(const JlRealBox& other) {
    if (this != &other) {
        impl = std::make_unique<Impl>(other.impl->rbox);
    }
    return *this;
}
JlRealBox::JlRealBox(JlRealBox&& other) noexcept = default;
JlRealBox& JlRealBox::operator=(JlRealBox&& other) noexcept = default;
JlRealBox::~JlRealBox() = default;

JlRealBox::JlRealBox(double xlo, double ylo, double zlo, double xhi, double yhi, double zhi)
    : impl(std::make_unique<Impl>(amrex::RealBox(
          {static_cast<amrex::Real>(xlo), static_cast<amrex::Real>(ylo), static_cast<amrex::Real>(zlo)},
          {static_cast<amrex::Real>(xhi), static_cast<amrex::Real>(yhi), static_cast<amrex::Real>(zhi)}))) {}

static inline JlRealBox wrap_realbox(const amrex::RealBox& rb) {
    JlRealBox out;
    out.impl->rbox = rb;
    return out;
}

double JlRealBox::lo(int dir) const { return static_cast<double>(impl->rbox.lo(dir)); }
double JlRealBox::hi(int dir) const { return static_cast<double>(impl->rbox.hi(dir)); }
double JlRealBox::length(int dir) const { return static_cast<double>(impl->rbox.length(dir)); }
bool JlRealBox::contains(double x, double y, double z) const {
    amrex::Real pt[3] = {static_cast<amrex::Real>(x), static_cast<amrex::Real>(y), static_cast<amrex::Real>(z)};
    return impl->rbox.contains(pt);
}

// ============================================================================
// JlGeometry
// ============================================================================

JlGeometry::JlGeometry() : impl(std::make_unique<Impl>()) {}
JlGeometry::JlGeometry(const JlGeometry& other) : impl(std::make_unique<Impl>(other.impl->geom)) {}
JlGeometry& JlGeometry::operator=(const JlGeometry& other) {
    if (this != &other) {
        impl = std::make_unique<Impl>(other.impl->geom);
    }
    return *this;
}
JlGeometry::JlGeometry(JlGeometry&& other) noexcept = default;
JlGeometry& JlGeometry::operator=(JlGeometry&& other) noexcept = default;
JlGeometry::~JlGeometry() = default;

JlGeometry::JlGeometry(const JlBox& dom, const JlRealBox& rb, int coord,
                       bool px, bool py, bool pz)
    : impl(std::make_unique<Impl>()) {
    amrex::Array<int, AMREX_SPACEDIM> is_per{int(px), int(py), int(pz)};
    impl->geom = amrex::Geometry(dom.impl->box, rb.impl->rbox, coord, is_per);
}

static inline JlGeometry wrap_geom(const amrex::Geometry& g) {
    JlGeometry out;
    out.impl->geom = g;
    return out;
}

double JlGeometry::cell_size(int dir) const { return static_cast<double>(impl->geom.CellSize(dir)); }
double JlGeometry::inv_cell_size(int dir) const { return static_cast<double>(impl->geom.InvCellSize(dir)); }
double JlGeometry::prob_lo(int dir) const { return static_cast<double>(impl->geom.ProbLo(dir)); }
double JlGeometry::prob_hi(int dir) const { return static_cast<double>(impl->geom.ProbHi(dir)); }
JlBox JlGeometry::domain() const { return wrap_box(impl->geom.Domain()); }
JlRealBox JlGeometry::prob_domain() const { return wrap_realbox(impl->geom.ProbDomain()); }
bool JlGeometry::is_periodic(int dir) const { return impl->geom.isPeriodic(dir); }

// ============================================================================
// JlBoxArray
// ============================================================================

JlBoxArray::JlBoxArray() : impl(std::make_unique<Impl>()) {}
JlBoxArray::JlBoxArray(const JlBoxArray& other) : impl(std::make_unique<Impl>(other.impl->ba)) {}
JlBoxArray& JlBoxArray::operator=(const JlBoxArray& other) {
    if (this != &other) {
        impl = std::make_unique<Impl>(other.impl->ba);
    }
    return *this;
}
JlBoxArray::JlBoxArray(JlBoxArray&& other) noexcept = default;
JlBoxArray& JlBoxArray::operator=(JlBoxArray&& other) noexcept = default;
JlBoxArray::~JlBoxArray() = default;

JlBoxArray::JlBoxArray(const JlBox& bx) : impl(std::make_unique<Impl>(bx.impl->box)) {}

static inline JlBoxArray wrap_ba(const amrex::BoxArray& ba) {
    JlBoxArray out;
    out.impl->ba = ba;
    return out;
}

void JlBoxArray::max_size(int mx, int my, int mz) {
    impl->ba.maxSize(amrex::IntVect(mx, my, mz));
}
JlBoxArray JlBoxArray::convert_to_nodal(int nx, int ny, int nz) const {
    return wrap_ba(amrex::convert(impl->ba, amrex::IntVect(nx, ny, nz)));
}
JlBoxArray JlBoxArray::coarsen(int rx, int ry, int rz) const {
    amrex::BoxArray out = impl->ba;
    out.coarsen(amrex::IntVect(rx, ry, rz));
    return wrap_ba(out);
}
JlBoxArray JlBoxArray::refine(int rx, int ry, int rz) const {
    amrex::BoxArray out = impl->ba;
    out.refine(amrex::IntVect(rx, ry, rz));
    return wrap_ba(out);
}
JlBoxArray JlBoxArray::grow(int nx, int ny, int nz) const {
    amrex::BoxArray out = impl->ba;
    out.grow(amrex::IntVect(nx, ny, nz));
    return wrap_ba(out);
}
bool JlBoxArray::coarsenable(int rx, int ry, int rz) const {
    return impl->ba.coarsenable(amrex::IntVect(rx, ry, rz));
}
int64_t JlBoxArray::num_pts() const { return impl->ba.numPts(); }
bool JlBoxArray::intersects_box(const JlBox& bx) const {
    return impl->ba.intersects(bx.impl->box);
}
int64_t JlBoxArray::size() const { return impl->ba.size(); }
bool JlBoxArray::empty() const { return impl->ba.empty(); }
JlBox JlBoxArray::get_box(int64_t i) const { return wrap_box(impl->ba[i]); }
bool JlBoxArray::contains_cell(int i, int j, int k) const {
    return impl->ba.contains(amrex::IntVect(i, j, k));
}

// ============================================================================
// JlDistributionMapping
// ============================================================================

JlDistributionMapping::JlDistributionMapping() : impl(std::make_unique<Impl>()) {}
JlDistributionMapping::JlDistributionMapping(const JlDistributionMapping& other)
    : impl(std::make_unique<Impl>(other.impl->dm)) {}
JlDistributionMapping& JlDistributionMapping::operator=(const JlDistributionMapping& other) {
    if (this != &other) {
        impl = std::make_unique<Impl>(other.impl->dm);
    }
    return *this;
}
JlDistributionMapping::JlDistributionMapping(JlDistributionMapping&& other) noexcept = default;
JlDistributionMapping& JlDistributionMapping::operator=(JlDistributionMapping&& other) noexcept = default;
JlDistributionMapping::~JlDistributionMapping() = default;

JlDistributionMapping::JlDistributionMapping(const JlBoxArray& ba)
    : impl(std::make_unique<Impl>(ba.impl->ba)) {}

static inline JlDistributionMapping wrap_dm(const amrex::DistributionMapping& dm) {
    JlDistributionMapping out;
    out.impl->dm = dm;
    return out;
}

int64_t JlDistributionMapping::size() const { return impl->dm.size(); }
int JlDistributionMapping::get_rank(int64_t i) const { return impl->dm[i]; }

// ============================================================================
// JlMultiFab
// ============================================================================

JlMultiFab::JlMultiFab() : impl(std::make_unique<Impl>()) {}
JlMultiFab::JlMultiFab(JlMultiFab&& other) noexcept = default;
JlMultiFab& JlMultiFab::operator=(JlMultiFab&& other) noexcept = default;
JlMultiFab::~JlMultiFab() = default;

JlMultiFab::JlMultiFab(const JlBoxArray& ba, const JlDistributionMapping& dm,
                       int ncomp, int nghost)
    : impl(std::make_unique<Impl>(std::make_unique<amrex::MultiFab>(
          ba.impl->ba, dm.impl->dm, ncomp, amrex::IntVect(nghost)))) {}

JlMultiFab::JlMultiFab(const JlBoxArray& ba, const JlDistributionMapping& dm,
                       int ncomp, int ngx, int ngy, int ngz)
    : impl(std::make_unique<Impl>(std::make_unique<amrex::MultiFab>(
          ba.impl->ba, dm.impl->dm, ncomp, amrex::IntVect(ngx, ngy, ngz)))) {}

JlMultiFab JlMultiFab::make_pinned(const JlBoxArray& ba, const JlDistributionMapping& dm,
                                   int ncomp, int ngx, int ngy, int ngz) {
    JlMultiFab out;
    out.impl->mf = std::make_unique<amrex::MultiFab>(
        ba.impl->ba, dm.impl->dm, ncomp, amrex::IntVect(ngx, ngy, ngz),
        amrex::MFInfo().SetArena(amrex::The_Pinned_Arena()));
    return out;
}

int JlMultiFab::n_comp() const { return impl->mf->nComp(); }
int JlMultiFab::n_grow(int dir) const { return impl->mf->nGrow(dir); }
int64_t JlMultiFab::size() const { return impl->mf->size(); }
int64_t JlMultiFab::local_size() const { return impl->mf->local_size(); }
JlBoxArray JlMultiFab::box_array() const { return wrap_ba(impl->mf->boxArray()); }
JlDistributionMapping JlMultiFab::dmap() const { return wrap_dm(impl->mf->DistributionMap()); }

void JlMultiFab::set_val(double val) {
#ifdef AMREX_USE_GPU
    amrex::Gpu::LaunchSafeGuard lsg(
        !(impl->mf->arena() && impl->mf->arena()->isPinned()) && amrex::Gpu::inLaunchRegion());
#endif
    impl->mf->setVal(static_cast<amrex::Real>(val));
}
void JlMultiFab::set_val_comp(double val, int icomp, int ncomp, int nghost) {
#ifdef AMREX_USE_GPU
    amrex::Gpu::LaunchSafeGuard lsg(
        !(impl->mf->arena() && impl->mf->arena()->isPinned()) && amrex::Gpu::inLaunchRegion());
#endif
    impl->mf->setVal(static_cast<amrex::Real>(val), icomp, ncomp, nghost);
}
void JlMultiFab::plus_val(double val, int icomp, int ncomp, int nghost) {
    impl->mf->plus(static_cast<amrex::Real>(val), icomp, ncomp, nghost);
}
void JlMultiFab::mult_val(double val, int icomp, int ncomp, int nghost) {
    impl->mf->mult(static_cast<amrex::Real>(val), icomp, ncomp, nghost);
}
void JlMultiFab::add_from(const JlMultiFab& src, int scomp, int dcomp, int ncomp, int nghost) {
    amrex::MultiFab::Add(*impl->mf, *src.impl->mf, scomp, dcomp, ncomp, nghost);
}
void JlMultiFab::copy_from(const JlMultiFab& src, int scomp, int dcomp, int ncomp, int nghost) {
    amrex::MultiFab::Copy(*impl->mf, *src.impl->mf, scomp, dcomp, ncomp,
                          amrex::IntVect(nghost));
}
void JlMultiFab::parallel_copy_from(const JlMultiFab& src, int scomp, int dcomp, int ncomp,
                                    int snghost, int dnghost, const JlGeometry& geom) {
    impl->mf->ParallelCopy(*src.impl->mf, scomp, dcomp, ncomp,
                           amrex::IntVect(snghost), amrex::IntVect(dnghost),
                           geom.impl->geom.periodicity());
}
void JlMultiFab::parallel_copy_from_aniso(const JlMultiFab& src, int scomp, int dcomp, int ncomp,
                                          int sgx, int sgy, int sgz,
                                          int dgx, int dgy, int dgz,
                                          const JlGeometry& geom) {
    impl->mf->ParallelCopy(*src.impl->mf, scomp, dcomp, ncomp,
                           amrex::IntVect(sgx, sgy, sgz), amrex::IntVect(dgx, dgy, dgz),
                           geom.impl->geom.periodicity());
}
void JlMultiFab::saxpy_from(double a, const JlMultiFab& src, int scomp, int dcomp, int ncomp, int nghost) {
    amrex::MultiFab::Saxpy(*impl->mf, static_cast<amrex::Real>(a), *src.impl->mf,
                           scomp, dcomp, ncomp, nghost);
}
void JlMultiFab::lincomb_from(double a, const JlMultiFab& x, int xcomp,
                              double b, const JlMultiFab& y, int ycomp,
                              int dcomp, int ncomp, int nghost) {
    amrex::MultiFab::LinComb(*impl->mf, static_cast<amrex::Real>(a), *x.impl->mf, xcomp,
                             static_cast<amrex::Real>(b), *y.impl->mf, ycomp,
                             dcomp, ncomp, nghost);
}
double JlMultiFab::dot_with(const JlMultiFab& other, int comp1, int comp2,
                            int ncomp, int nghost, bool local) const {
    return static_cast<double>(amrex::MultiFab::Dot(*impl->mf, comp1, *other.impl->mf,
                                                    comp2, ncomp, nghost, local));
}
void JlMultiFab::fill_boundary(const JlGeometry& geom) {
#ifdef AMREX_USE_GPU
    amrex::Gpu::LaunchSafeGuard lsg(
        !(impl->mf->arena() && impl->mf->arena()->isPinned()) && amrex::Gpu::inLaunchRegion());
#endif
    impl->mf->FillBoundary(geom.impl->geom.periodicity());
}
void JlMultiFab::fill_boundary_comp(int icomp, int ncomp, const JlGeometry& geom) {
    impl->mf->FillBoundary(icomp, ncomp, geom.impl->geom.periodicity());
}
void JlMultiFab::fill_boundary_nowait(const JlGeometry& geom) {
    impl->mf->FillBoundary_nowait(geom.impl->geom.periodicity());
}
void JlMultiFab::fill_boundary_comp_nowait(int icomp, int ncomp, const JlGeometry& geom) {
    impl->mf->FillBoundary_nowait(icomp, ncomp, geom.impl->geom.periodicity());
}
void JlMultiFab::fill_boundary_finish() {
    impl->mf->FillBoundary_finish();
}
void JlMultiFab::sum_boundary(const JlGeometry& geom) {
    impl->mf->SumBoundary(geom.impl->geom.periodicity());
}
void JlMultiFab::sum_boundary_comp(int icomp, int ncomp, int snghost, int dnghost,
                                   const JlGeometry& geom) {
    impl->mf->SumBoundary(icomp, ncomp, amrex::IntVect(snghost),
                          amrex::IntVect(dnghost), geom.impl->geom.periodicity());
}
double JlMultiFab::min_val(int comp, int nghost) const {
    return static_cast<double>(impl->mf->min(comp, nghost));
}
double JlMultiFab::max_val(int comp, int nghost) const {
    return static_cast<double>(impl->mf->max(comp, nghost));
}
double JlMultiFab::norm0(int comp, int nghost) const {
    return static_cast<double>(impl->mf->norm0(comp, nghost));
}
double JlMultiFab::norm1(int comp, const JlGeometry& geom) const {
    return static_cast<double>(impl->mf->norm1(comp, geom.impl->geom.periodicity()));
}
double JlMultiFab::norm2(int comp, const JlGeometry& geom) const {
    return static_cast<double>(impl->mf->norm2(comp, geom.impl->geom.periodicity()));
}
double JlMultiFab::sum_val(int comp, bool local) const {
    return static_cast<double>(impl->mf->sum(comp, local));
}

// ============================================================================
// JliMultiFab
// ============================================================================

JliMultiFab::JliMultiFab() : impl(std::make_unique<Impl>()) {}
JliMultiFab::JliMultiFab(JliMultiFab&& other) noexcept = default;
JliMultiFab& JliMultiFab::operator=(JliMultiFab&& other) noexcept = default;
JliMultiFab::~JliMultiFab() = default;

JliMultiFab::JliMultiFab(const JlBoxArray& ba, const JlDistributionMapping& dm,
                         int ncomp, int nghost)
    : impl(std::make_unique<Impl>(std::make_unique<amrex::iMultiFab>(
          ba.impl->ba, dm.impl->dm, ncomp, amrex::IntVect(nghost)))) {}

JliMultiFab::JliMultiFab(const JlBoxArray& ba, const JlDistributionMapping& dm,
                         int ncomp, int ngx, int ngy, int ngz)
    : impl(std::make_unique<Impl>(std::make_unique<amrex::iMultiFab>(
          ba.impl->ba, dm.impl->dm, ncomp, amrex::IntVect(ngx, ngy, ngz)))) {}

JliMultiFab JliMultiFab::make_pinned(const JlBoxArray& ba, const JlDistributionMapping& dm,
                                     int ncomp, int ngx, int ngy, int ngz) {
    JliMultiFab out;
    out.impl->imf = std::make_unique<amrex::iMultiFab>(
        ba.impl->ba, dm.impl->dm, ncomp, amrex::IntVect(ngx, ngy, ngz),
        amrex::MFInfo().SetArena(amrex::The_Pinned_Arena()));
    return out;
}

int JliMultiFab::n_comp() const { return impl->imf->nComp(); }
int JliMultiFab::n_grow(int dir) const { return impl->imf->nGrow(dir); }
int64_t JliMultiFab::size() const { return impl->imf->size(); }
int64_t JliMultiFab::local_size() const { return impl->imf->local_size(); }
JlBoxArray JliMultiFab::box_array() const { return wrap_ba(impl->imf->boxArray()); }
JlDistributionMapping JliMultiFab::dmap() const { return wrap_dm(impl->imf->DistributionMap()); }

void JliMultiFab::set_val(int val) {
#ifdef AMREX_USE_GPU
    amrex::Gpu::LaunchSafeGuard lsg(
        !(impl->imf->arena() && impl->imf->arena()->isPinned()) && amrex::Gpu::inLaunchRegion());
#endif
    impl->imf->setVal(val);
}
void JliMultiFab::copy_from(const JliMultiFab& src, int scomp, int dcomp, int ncomp, int nghost) {
    amrex::iMultiFab::Copy(*impl->imf, *src.impl->imf, scomp, dcomp, ncomp,
                           amrex::IntVect(nghost));
}
void JliMultiFab::parallel_copy_from(const JliMultiFab& src, int scomp, int dcomp, int ncomp,
                                     int snghost, int dnghost, const JlGeometry& geom) {
    impl->imf->ParallelCopy(*src.impl->imf, scomp, dcomp, ncomp,
                            amrex::IntVect(snghost), amrex::IntVect(dnghost),
                            geom.impl->geom.periodicity());
}
void JliMultiFab::parallel_copy_from_aniso(const JliMultiFab& src, int scomp, int dcomp, int ncomp,
                                           int sgx, int sgy, int sgz,
                                           int dgx, int dgy, int dgz,
                                           const JlGeometry& geom) {
    impl->imf->ParallelCopy(*src.impl->imf, scomp, dcomp, ncomp,
                            amrex::IntVect(sgx, sgy, sgz), amrex::IntVect(dgx, dgy, dgz),
                            geom.impl->geom.periodicity());
}
void JliMultiFab::fill_boundary(const JlGeometry& geom) {
#ifdef AMREX_USE_GPU
    amrex::Gpu::LaunchSafeGuard lsg(
        !(impl->imf->arena() && impl->imf->arena()->isPinned()) && amrex::Gpu::inLaunchRegion());
#endif
    impl->imf->FillBoundary(geom.impl->geom.periodicity());
}
void JliMultiFab::sum_boundary(const JlGeometry& geom) {
    impl->imf->SumBoundary(geom.impl->geom.periodicity());
}
int JliMultiFab::min_val(int comp, int nghost) const { return impl->imf->min(comp, nghost); }
int JliMultiFab::max_val(int comp, int nghost) const { return impl->imf->max(comp, nghost); }

// ============================================================================
// JlTagBoxArray & JlBCRec
// ============================================================================

JlTagBoxArray::JlTagBoxArray() : impl(std::make_unique<Impl>()) {}
JlTagBoxArray::JlTagBoxArray(JlTagBoxArray&& other) noexcept = default;
JlTagBoxArray& JlTagBoxArray::operator=(JlTagBoxArray&& other) noexcept = default;
JlTagBoxArray::~JlTagBoxArray() = default;

JlTagBoxArray::JlTagBoxArray(const JlBoxArray& ba, const JlDistributionMapping& dm, int nghost)
    : impl(std::make_unique<Impl>(
          std::make_unique<amrex::TagBoxArray>(ba.impl->ba, dm.impl->dm, nghost))) {}

int64_t JlTagBoxArray::size() const { return impl->tags ? impl->tags->size() : 0; }
int64_t JlTagBoxArray::local_size() const { return impl->tags ? impl->tags->local_size() : 0; }
JlBoxArray JlTagBoxArray::box_array() const { return wrap_ba(impl->tags->boxArray()); }
JlDistributionMapping JlTagBoxArray::dmap() const { return wrap_dm(impl->tags->DistributionMap()); }
void JlTagBoxArray::set_val(int val) {
    if (impl->tags) {
        impl->tags->setVal(static_cast<char>(val));
    }
}

JlBCRec::JlBCRec() : impl(std::make_unique<Impl>()) {}
JlBCRec::JlBCRec(const JlBCRec& other) : impl(std::make_unique<Impl>(other.impl->bcr)) {}
JlBCRec& JlBCRec::operator=(const JlBCRec& other) {
    if (this != &other) {
        impl = std::make_unique<Impl>(other.impl->bcr);
    }
    return *this;
}
JlBCRec::JlBCRec(JlBCRec&& other) noexcept = default;
JlBCRec& JlBCRec::operator=(JlBCRec&& other) noexcept = default;
JlBCRec::~JlBCRec() = default;

JlBCRec::JlBCRec(int lox, int loy, int loz, int hix, int hiy, int hiz)
    : impl(std::make_unique<Impl>(lox, loy, loz, hix, hiy, hiz)) {}

int JlBCRec::lo(int dir) const { return impl->bcr.lo(dir); }
int JlBCRec::hi(int dir) const { return impl->bcr.hi(dir); }
void JlBCRec::set_lo(int dir, int bc_val) { impl->bcr.setLo(dir, bc_val); }
void JlBCRec::set_hi(int dir, int bc_val) { impl->bcr.setHi(dir, bc_val); }

// ============================================================================
// JlMFIter
// ============================================================================

template <class FA>
static inline bool effective_tiling(const FA& fa, bool requested) {
#ifdef AMREX_USE_GPU
    if (fa.arena() && fa.arena()->isDeviceAccessible()) {
        return false;
    }
#else
    (void)fa;
#endif
    return requested;
}

JlMFIter::JlMFIter(JlMFIter&& other) noexcept = default;
JlMFIter& JlMFIter::operator=(JlMFIter&& other) noexcept = default;
JlMFIter::~JlMFIter() = default;

JlMFIter::JlMFIter(const JlMultiFab& mf, bool do_tiling)
    : impl(std::make_unique<Impl>(std::make_unique<amrex::MFIter>(
          *mf.impl->mf, effective_tiling(*mf.impl->mf, do_tiling)))) {}
JlMFIter::JlMFIter(const JliMultiFab& imf, bool do_tiling)
    : impl(std::make_unique<Impl>(std::make_unique<amrex::MFIter>(
          *imf.impl->imf, effective_tiling(*imf.impl->imf, do_tiling)))) {}
JlMFIter::JlMFIter(const JlTagBoxArray& tb, bool do_tiling)
    : impl(std::make_unique<Impl>(std::make_unique<amrex::MFIter>(
          *tb.impl->tags, effective_tiling(*tb.impl->tags, do_tiling)))) {}

bool JlMFIter::is_valid() const { return impl->mfi && impl->mfi->isValid(); }
void JlMFIter::next() { ++(*impl->mfi); }
void JlMFIter::close() { impl->mfi.reset(); }
int JlMFIter::index() const { return impl->mfi->index(); }
int JlMFIter::local_tile_index() const { return impl->mfi->LocalTileIndex(); }
JlBox JlMFIter::valid_box() const { return wrap_box(impl->mfi->validbox()); }
JlBox JlMFIter::tile_box() const { return wrap_box(impl->mfi->tilebox()); }
JlBox JlMFIter::fab_box() const { return wrap_box(impl->mfi->fabbox()); }

int JlMFIter::fab_lo(const JlMultiFab& mf, int dir) const {
    return (*mf.impl->mf)[*impl->mfi].box().smallEnd(dir);
}
int JlMFIter::fab_hi(const JlMultiFab& mf, int dir) const {
    return (*mf.impl->mf)[*impl->mfi].box().bigEnd(dir);
}
int JlMFIter::ifab_lo(const JliMultiFab& imf, int dir) const {
    return (*imf.impl->imf)[*impl->mfi].box().smallEnd(dir);
}
int JlMFIter::ifab_hi(const JliMultiFab& imf, int dir) const {
    return (*imf.impl->imf)[*impl->mfi].box().bigEnd(dir);
}
int JlMFIter::tfab_lo(const JlTagBoxArray& tb, int dir) const {
    return (*tb.impl->tags)[*impl->mfi].box().smallEnd(dir);
}
int JlMFIter::tfab_hi(const JlTagBoxArray& tb, int dir) const {
    return (*tb.impl->tags)[*impl->mfi].box().bigEnd(dir);
}

double* JlMFIter::data_ptr(JlMultiFab& mf) const {
    return reinterpret_cast<double*>((*mf.impl->mf)[*impl->mfi].dataPtr());
}
int* JlMFIter::idata_ptr(JliMultiFab& imf) const {
    return (*imf.impl->imf)[*impl->mfi].dataPtr();
}
int8_t* JlMFIter::tdata_ptr(JlTagBoxArray& tb) const {
    return reinterpret_cast<int8_t*>((*tb.impl->tags)[*impl->mfi].dataPtr());
}
double* JlMFIter::fab_info(JlMultiFab& mf, int32_t* out7) const {
    auto& fab = (*mf.impl->mf)[*impl->mfi];
    const auto& bx = fab.box();
    const auto l = bx.smallEnd();
    const auto h = bx.bigEnd();
    out7[0] = l[0]; out7[1] = l[1]; out7[2] = l[2];
    out7[3] = h[0]; out7[4] = h[1]; out7[5] = h[2];
    out7[6] = mf.n_comp();
    return reinterpret_cast<double*>(fab.dataPtr());
}
int* JlMFIter::ifab_info(JliMultiFab& imf, int32_t* out7) const {
    auto& fab = (*imf.impl->imf)[*impl->mfi];
    const auto& bx = fab.box();
    const auto l = bx.smallEnd();
    const auto h = bx.bigEnd();
    out7[0] = l[0]; out7[1] = l[1]; out7[2] = l[2];
    out7[3] = h[0]; out7[4] = h[1]; out7[5] = h[2];
    out7[6] = imf.n_comp();
    return fab.dataPtr();
}
int8_t* JlMFIter::tfab_info(JlTagBoxArray& tb, int32_t* out6) const {
    auto& fab = (*tb.impl->tags)[*impl->mfi];
    const auto& bx = fab.box();
    const auto l = bx.smallEnd();
    const auto h = bx.bigEnd();
    out6[0] = l[0]; out6[1] = l[1]; out6[2] = l[2];
    out6[3] = h[0]; out6[4] = h[1]; out6[5] = h[2];
    return reinterpret_cast<int8_t*>(fab.dataPtr());
}

// ============================================================================
// JlAmrCore
// ============================================================================

JlAmrCore::JlAmrCore(JlAmrCore&& other) noexcept = default;
JlAmrCore& JlAmrCore::operator=(JlAmrCore&& other) noexcept = default;
JlAmrCore::~JlAmrCore() = default;

JlAmrCore::JlAmrCore(const JlRealBox& rb, int max_level_in,
                     int nx, int ny, int nz, int coord,
                     bool px, bool py, bool pz,
                     int max_grid_x, int max_grid_y, int max_grid_z,
                     int block_x, int block_y, int block_z,
                     double grid_eff)
    : impl(std::make_unique<Impl>(std::make_shared<AmrCoreImpl>(
          rb.impl->rbox, max_level_in, nx, ny, nz, coord, px, py, pz,
          max_grid_x, max_grid_y, max_grid_z, block_x, block_y, block_z, grid_eff))) {}

JlAmrCore::JlAmrCore(const JlRealBox& rb, int max_level_in,
                     int nx, int ny, int nz, int coord,
                     bool px, bool py, bool pz,
                     int max_grid_x, int max_grid_y, int max_grid_z,
                     int block_x, int block_y, int block_z,
                     double grid_eff,
                     int rrx, int rry, int rrz, int n_err_buf)
    : impl(std::make_unique<Impl>(std::make_shared<AmrCoreImpl>(
          rb.impl->rbox, max_level_in, nx, ny, nz, coord, px, py, pz,
          max_grid_x, max_grid_y, max_grid_z, block_x, block_y, block_z, grid_eff,
          rrx, rry, rrz, n_err_buf))) {}

void JlAmrCore::add_refine_box(int lev, double xlo, double ylo, double zlo,
                               double xhi, double yhi, double zhi) {
    auto& c = impl->core;
    if (lev >= 0 && lev < static_cast<int>(c->refine_boxes.size())) {
        c->refine_boxes[lev].emplace_back(
            amrex::RealBox({static_cast<amrex::Real>(xlo), static_cast<amrex::Real>(ylo), static_cast<amrex::Real>(zlo)},
                           {static_cast<amrex::Real>(xhi), static_cast<amrex::Real>(yhi), static_cast<amrex::Real>(zhi)}));
    }
}

void JlAmrCore::clear_refine_boxes() {
    for (auto& v : impl->core->refine_boxes) {
        v.clear();
    }
}

void JlAmrCore::set_tag_mask(int lev, const JliMultiFab& mask) {
    auto& c = impl->core;
    if (lev >= 0 && lev < static_cast<int>(c->tag_masks.size())) {
        c->tag_masks[lev] = std::make_unique<amrex::iMultiFab>(
            mask.impl->imf->boxArray(), mask.impl->imf->DistributionMap(), 1, 0);
        amrex::iMultiFab::Copy(*c->tag_masks[lev], *mask.impl->imf, 0, 0, 1, 0);
    }
}

void JlAmrCore::set_tag_boxes(int lev, const JlTagBoxArray& tb) {
    auto& c = impl->core;
    if (lev >= 0 && lev < static_cast<int>(c->tag_boxes.size())) {
        c->tag_boxes[lev] = std::make_unique<amrex::TagBoxArray>(
            tb.impl->tags->boxArray(), tb.impl->tags->DistributionMap(), 0);
        c->tag_boxes[lev]->setVal(amrex::TagBox::CLEAR);
        for (amrex::MFIter mfi(*c->tag_boxes[lev]); mfi.isValid(); ++mfi) {
            const amrex::Box& bx = mfi.validbox() & (*tb.impl->tags)[mfi].box();
            if (bx.ok()) {
                auto dst = c->tag_boxes[lev]->array(mfi);
                auto src = tb.impl->tags->const_array(mfi);
                amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    dst(i, j, k) = src(i, j, k);
                });
            }
        }
    }
}

void JlAmrCore::clear_tag_masks() {
    for (auto& m : impl->core->tag_masks) {
        m.reset();
    }
    for (auto& t : impl->core->tag_boxes) {
        t.reset();
    }
}

void JlAmrCore::set_error_cb(uint64_t fn_ptr) {
    impl->core->error_cb = reinterpret_cast<ErrorEstCallbackFn>(fn_ptr);
}
uint64_t JlAmrCore::core_key() const {
    return reinterpret_cast<uint64_t>(impl->core.get());
}

void JlAmrCore::ensure_base_grids() {
    auto& c = impl->core;
    if (c->finestLevel() < 0) {
        amrex::BoxArray ba0 = c->MakeBaseGrids();
        amrex::DistributionMapping dm0 = c->MakeDistributionMap(0, ba0);
        c->set_box_array_pub(0, ba0);
        c->set_dmap_pub(0, dm0);
        c->set_finest_level_pub(0);
    }
}

void JlAmrCore::init_from_scratch(double time) {
    impl->core->InitFromScratch(static_cast<amrex::Real>(time));
}
void JlAmrCore::regrid_levels(int base_lev, double time) {
    impl->core->regrid(base_lev, static_cast<amrex::Real>(time));
}

int JlAmrCore::get_finest_level() const { return impl->core->finestLevel(); }
int JlAmrCore::get_max_level() const { return impl->core->maxLevel(); }
JlGeometry JlAmrCore::get_geom(int lev) const { return wrap_geom(impl->core->Geom(lev)); }
JlBoxArray JlAmrCore::get_box_array(int lev) const { return wrap_ba(impl->core->boxArray(lev)); }
JlBoxArray JlAmrCore::get_node_box_array(int lev) const {
    return wrap_ba(amrex::convert(impl->core->boxArray(lev), amrex::IntVect::TheNodeVector()));
}
JlDistributionMapping JlAmrCore::get_dmap(int lev) const {
    return wrap_dm(impl->core->DistributionMap(lev));
}
int JlAmrCore::get_ref_ratio(int lev, int dir) const {
    return (lev < impl->core->maxLevel()) ? impl->core->refRatio(lev)[dir] : 1;
}

void JlAmrCore::set_box_array(int lev, const JlBoxArray& ba) {
    impl->core->set_box_array_pub(lev, ba.impl->ba);
}
void JlAmrCore::set_dmap(int lev, const JlDistributionMapping& dm) {
    impl->core->set_dmap_pub(lev, dm.impl->dm);
}
void JlAmrCore::set_finest_level(int lev) {
    impl->core->set_finest_level_pub(lev);
}

// ============================================================================
// JlParticleContainer, JlParIter & JlDenseBins
// ============================================================================

JlParticleContainer::JlParticleContainer(JlParticleContainer&& other) noexcept = default;
JlParticleContainer& JlParticleContainer::operator=(JlParticleContainer&& other) noexcept = default;
JlParticleContainer::~JlParticleContainer() = default;

JlParticleContainer::JlParticleContainer(JlAmrCore& amr_core, int n_rt_real, int n_rt_int)
    : impl(std::make_unique<Impl>(
          amr_core.impl->core,
          std::make_unique<PureSoAParticleContainer>(amr_core.impl->core.get()),
          n_rt_real, n_rt_int)) {
    impl->pc->SetSoACompileTimeNames({"x", "y", "z"}, {});
    for (int i = 0; i < n_rt_real; ++i) {
        impl->pc->AddRealComp("r_" + std::to_string(i), true);
    }
    for (int i = 0; i < n_rt_int; ++i) {
        impl->pc->AddIntComp("i_" + std::to_string(i), true);
    }
    impl->pc->reserveData();
    impl->pc->resizeData();
}

JlParticleContainer::JlParticleContainer(const JlGeometry& geom, const JlDistributionMapping& dm,
                                         const JlBoxArray& ba, int n_rt_real, int n_rt_int)
    : impl(std::make_unique<Impl>(
          nullptr,
          std::make_unique<PureSoAParticleContainer>(
              amrex::Vector<amrex::Geometry>{geom.impl->geom},
              amrex::Vector<amrex::DistributionMapping>{dm.impl->dm},
              amrex::Vector<amrex::BoxArray>{ba.impl->ba},
              amrex::Vector<int>{}),
          n_rt_real, n_rt_int)) {
    impl->pc->SetSoACompileTimeNames({"x", "y", "z"}, {});
    for (int i = 0; i < n_rt_real; ++i) {
        impl->pc->AddRealComp("r_" + std::to_string(i), true);
    }
    for (int i = 0; i < n_rt_int; ++i) {
        impl->pc->AddIntComp("i_" + std::to_string(i), true);
    }
    impl->pc->reserveData();
    impl->pc->resizeData();
}

void JlParticleContainer::reserve_and_resize_data() {
    impl->pc->reserveData();
    impl->pc->resizeData();
}
int64_t JlParticleContainer::ensure_tile(int lev, int grid_id, int tile_id) {
    auto& ptile = impl->pc->DefineAndReturnParticleTile(lev, grid_id, tile_id);
    return ptile.numParticles();
}
void JlParticleContainer::resize_tile(int lev, int grid_id, int tile_id, int64_t new_size) {
    auto& ptile = impl->pc->DefineAndReturnParticleTile(lev, grid_id, tile_id);
    ptile.resize(new_size);
}
int64_t JlParticleContainer::tile_num_particles(int lev, int grid_id, int tile_id) {
    auto& ptile = impl->pc->DefineAndReturnParticleTile(lev, grid_id, tile_id);
    return ptile.numParticles();
}
uint64_t* JlParticleContainer::tile_idcpu_ptr(int lev, int grid_id, int tile_id) {
    auto& ptile = impl->pc->DefineAndReturnParticleTile(lev, grid_id, tile_id);
    return ptile.GetStructOfArrays().GetIdCPUData().dataPtr();
}
double* JlParticleContainer::tile_pos_ptr(int lev, int grid_id, int tile_id, int dir) {
    auto& ptile = impl->pc->DefineAndReturnParticleTile(lev, grid_id, tile_id);
    return reinterpret_cast<double*>(ptile.GetStructOfArrays().GetRealData(dir).dataPtr());
}
double* JlParticleContainer::tile_real_ptr(int lev, int grid_id, int tile_id, int comp) {
    auto& ptile = impl->pc->DefineAndReturnParticleTile(lev, grid_id, tile_id);
    return reinterpret_cast<double*>(
        ptile.GetStructOfArrays().GetRealData(AMREX_SPACEDIM + comp).dataPtr());
}
int* JlParticleContainer::tile_int_ptr(int lev, int grid_id, int tile_id, int comp) {
    auto& ptile = impl->pc->DefineAndReturnParticleTile(lev, grid_id, tile_id);
    return ptile.GetStructOfArrays().GetIntData(comp).dataPtr();
}
void JlParticleContainer::redistribute(int lev_min, int lev_max, int nghost) {
    impl->pc->Redistribute(lev_min, lev_max, nghost);
}
int64_t JlParticleContainer::total_number_of_particles(bool only_valid, bool local) const {
    return impl->pc->TotalNumberOfParticles(only_valid, local);
}
int64_t JlParticleContainer::number_of_particles_at_level(int lev, bool only_valid, bool local) const {
    return impl->pc->NumberOfParticlesAtLevel(lev, only_valid, local);
}
void JlParticleContainer::clear_particles() {
    impl->pc->clearParticles();
}
void JlParticleContainer::write_plotfile(const std::string& dir, const std::string& name) const {
    if (amrex::ParallelDescriptor::IOProcessor() && !dir.empty()) {
        amrex::UtilCreateDirectory(dir, 0755);
    }
    amrex::ParallelDescriptor::Barrier();
    impl->pc->WritePlotFile(dir, name);
}
void JlParticleContainer::checkpoint(const std::string& dir, const std::string& name) const {
    if (amrex::ParallelDescriptor::IOProcessor() && !dir.empty()) {
        amrex::UtilCreateDirectory(dir, 0755);
    }
    amrex::ParallelDescriptor::Barrier();
    impl->pc->Checkpoint(dir, name);
}
void JlParticleContainer::restart(const std::string& dir, const std::string& file) {
    impl->pc->Restart(dir, file);
}
void JlParticleContainer::write_plotfile_hdf5(const std::string& dir, const std::string& name,
                                              const std::string& compression) const {
#ifdef AMREX_USE_HDF5
    if (amrex::ParallelDescriptor::IOProcessor() && !dir.empty()) {
        amrex::UtilCreateDirectory(dir, 0755);
    }
    amrex::ParallelDescriptor::Barrier();
    impl->pc->WritePlotFileHDF5(dir, name, compression);
#else
    amrex::ignore_unused(dir, name, compression);
    amrex::Abort("AMReX was not built with HDF5 support (AMREX_USE_HDF5)");
#endif
}
void JlParticleContainer::checkpoint_hdf5(const std::string& dir, const std::string& name,
                                          const std::string& compression) const {
#ifdef AMREX_USE_HDF5
    if (amrex::ParallelDescriptor::IOProcessor() && !dir.empty()) {
        amrex::UtilCreateDirectory(dir, 0755);
    }
    amrex::ParallelDescriptor::Barrier();
    impl->pc->CheckpointHDF5(dir, name, true, amrex::Vector<std::string>{},
                             amrex::Vector<std::string>{}, compression);
#else
    amrex::ignore_unused(dir, name, compression);
    amrex::Abort("AMReX was not built with HDF5 support (AMREX_USE_HDF5)");
#endif
}
void JlParticleContainer::restart_hdf5(const std::string& dir, const std::string& file) {
#ifdef AMREX_USE_HDF5
    std::string base = dir;
    if (!base.empty() && base.back() != '/') {
        base += '/';
    }
    std::string direct_h5 = base + file + ".h5";
    std::string subdir_h5 = base + file + "/" + file + ".h5";
    if (!amrex::FileExists(direct_h5) && amrex::FileExists(subdir_h5)) {
        impl->pc->RestartHDF5(base + file, file);
    } else {
        impl->pc->RestartHDF5(dir, file);
    }
#else
    amrex::ignore_unused(dir, file);
    amrex::Abort("AMReX was not built with HDF5 support (AMREX_USE_HDF5)");
#endif
}

JlParIter::JlParIter(JlParIter&& other) noexcept = default;
JlParIter& JlParIter::operator=(JlParIter&& other) noexcept = default;
JlParIter::~JlParIter() = default;

JlParIter::JlParIter(JlParticleContainer& pc, int lev)
    : impl(std::make_unique<Impl>(std::make_unique<PureSoAParIter>(*pc.impl->pc, lev))) {}

bool JlParIter::is_valid() const { return impl->pti && impl->pti->isValid(); }
void JlParIter::next() { ++(*impl->pti); }
void JlParIter::close() { impl->pti.reset(); }
int JlParIter::index() const { return impl->pti->index(); }
int JlParIter::local_tile_index() const { return impl->pti->LocalTileIndex(); }
JlBox JlParIter::valid_box() const { return wrap_box(impl->pti->validbox()); }
JlBox JlParIter::tile_box() const { return wrap_box(impl->pti->tilebox()); }
int64_t JlParIter::num_particles() const { return impl->pti->numParticles(); }
void JlParIter::resize_tile(int64_t new_size) { impl->pti->GetParticleTile().resize(new_size); }
uint64_t* JlParIter::idcpu_ptr() {
    return impl->pti->GetStructOfArrays().GetIdCPUData().dataPtr();
}
double* JlParIter::pos_ptr(int dir) {
    return reinterpret_cast<double*>(impl->pti->GetStructOfArrays().GetRealData(dir).dataPtr());
}
double* JlParIter::real_ptr(int comp) {
    return reinterpret_cast<double*>(
        impl->pti->GetStructOfArrays().GetRealData(AMREX_SPACEDIM + comp).dataPtr());
}
int* JlParIter::int_ptr(int comp) {
    return impl->pti->GetStructOfArrays().GetIntData(comp).dataPtr();
}

JlDenseBins::JlDenseBins() : impl(std::make_unique<Impl>()) {}
JlDenseBins::JlDenseBins(JlDenseBins&& other) noexcept = default;
JlDenseBins& JlDenseBins::operator=(JlDenseBins&& other) noexcept = default;
JlDenseBins::~JlDenseBins() = default;

void JlDenseBins::build_particle_bins(JlParticleContainer& pc, int lev, int gid, int tid,
                                      const JlBox& bx,
                                      double plo_x, double plo_y, double plo_z,
                                      double inv_dx, double inv_dy, double inv_dz) {
    auto& ptile = pc.impl->pc->DefineAndReturnParticleTile(lev, gid, tid);
    const auto ptd = ptile.getConstParticleTileData();
    const int np = static_cast<int>(ptile.numParticles());
    const amrex::Box& box = bx.impl->box;
    const auto blo = amrex::lbound(box);
    const amrex::GpuArray<amrex::Real, 3> plo{
        static_cast<amrex::Real>(plo_x),
        static_cast<amrex::Real>(plo_y),
        static_cast<amrex::Real>(plo_z)
    };
    const amrex::GpuArray<amrex::Real, 3> dxi{
        static_cast<amrex::Real>(inv_dx),
        static_cast<amrex::Real>(inv_dy),
        static_cast<amrex::Real>(inv_dz)
    };
    impl->bins.build(np, ptd, box,
        [=] AMREX_GPU_DEVICE (PureSoAConstPTD const& p, int i) noexcept -> amrex::IntVect {
            const int ix = static_cast<int>(amrex::Math::floor((p.pos(0, i) - plo[0]) * dxi[0])) - blo.x;
            const int iy = static_cast<int>(amrex::Math::floor((p.pos(1, i) - plo[1]) * dxi[1])) - blo.y;
            const int iz = static_cast<int>(amrex::Math::floor((p.pos(2, i) - plo[2]) * dxi[2])) - blo.z;
            return amrex::IntVect(ix, iy, iz);
        });
}

int64_t JlDenseBins::num_bins() const {
    const auto n = impl->bins.numBins();
    return n > 0 ? static_cast<int64_t>(n) : 0;
}

int64_t JlDenseBins::num_items() const {
    return static_cast<int64_t>(impl->bins.numItems());
}

// ============================================================================
// Flux Registers
// ============================================================================

JlYAFluxRegister::JlYAFluxRegister() : impl(std::make_unique<Impl>()) {}
JlYAFluxRegister::JlYAFluxRegister(JlYAFluxRegister&& other) noexcept = default;
JlYAFluxRegister& JlYAFluxRegister::operator=(JlYAFluxRegister&& other) noexcept = default;
JlYAFluxRegister::~JlYAFluxRegister() = default;

JlYAFluxRegister::JlYAFluxRegister(const JlBoxArray& fba, const JlBoxArray& cba,
                                   const JlDistributionMapping& fdm, const JlDistributionMapping& cdm,
                                   const JlGeometry& fgeom, const JlGeometry& cgeom,
                                   int rx, int ry, int rz, int fine_lev, int nvar)
    : impl(std::make_unique<Impl>(std::make_unique<amrex::YAFluxRegister>(
          fba.impl->ba, cba.impl->ba, fdm.impl->dm, cdm.impl->dm,
          fgeom.impl->geom, cgeom.impl->geom,
          amrex::IntVect(rx, ry, rz), fine_lev, nvar))) {}

void JlYAFluxRegister::reset() { impl->fr->reset(); }

void JlYAFluxRegister::crse_add(const JlMFIter& mfi,
                                const JlMultiFab& fx, const JlMultiFab& fy, const JlMultiFab& fz,
                                double dx, double dy, double dz, double dt,
                                int srccomp, int destcomp, int numcomp) {
    std::array<amrex::FArrayBox const*, AMREX_SPACEDIM> flux{
        &((*fx.impl->mf)[*mfi.impl->mfi]),
        &((*fy.impl->mf)[*mfi.impl->mfi]),
        &((*fz.impl->mf)[*mfi.impl->mfi])
    };
    amrex::Real dx_arr[AMREX_SPACEDIM] = {
        static_cast<amrex::Real>(dx),
        static_cast<amrex::Real>(dy),
        static_cast<amrex::Real>(dz)
    };
#ifdef AMREX_USE_GPU
    impl->fr->CrseAdd(*mfi.impl->mfi, flux, dx_arr, static_cast<amrex::Real>(dt),
                      srccomp, destcomp, numcomp, amrex::RunOn::Gpu);
#else
    impl->fr->CrseAdd(*mfi.impl->mfi, flux, dx_arr, static_cast<amrex::Real>(dt),
                      srccomp, destcomp, numcomp, amrex::RunOn::Host);
#endif
}

void JlYAFluxRegister::fine_add(const JlMFIter& mfi,
                                const JlMultiFab& fx, const JlMultiFab& fy, const JlMultiFab& fz,
                                double dx, double dy, double dz, double dt,
                                int srccomp, int destcomp, int numcomp) {
    std::array<amrex::FArrayBox const*, AMREX_SPACEDIM> flux{
        &((*fx.impl->mf)[*mfi.impl->mfi]),
        &((*fy.impl->mf)[*mfi.impl->mfi]),
        &((*fz.impl->mf)[*mfi.impl->mfi])
    };
    amrex::Real dx_arr[AMREX_SPACEDIM] = {
        static_cast<amrex::Real>(dx),
        static_cast<amrex::Real>(dy),
        static_cast<amrex::Real>(dz)
    };
#ifdef AMREX_USE_GPU
    impl->fr->FineAdd(*mfi.impl->mfi, flux, dx_arr, static_cast<amrex::Real>(dt),
                      srccomp, destcomp, numcomp, amrex::RunOn::Gpu);
#else
    impl->fr->FineAdd(*mfi.impl->mfi, flux, dx_arr, static_cast<amrex::Real>(dt),
                      srccomp, destcomp, numcomp, amrex::RunOn::Host);
#endif
}

void JlYAFluxRegister::reflux(JlMultiFab& state, int srccomp, int destcomp, int numcomp) {
    impl->fr->Reflux(*state.impl->mf, srccomp, destcomp, numcomp);
}
bool JlYAFluxRegister::crse_has_work(const JlMFIter& mfi) const {
    return impl->fr->CrseHasWork(*mfi.impl->mfi);
}
bool JlYAFluxRegister::fine_has_work(const JlMFIter& mfi) const {
    return impl->fr->FineHasWork(*mfi.impl->mfi);
}

JlEdgeFluxRegister::JlEdgeFluxRegister() : impl(std::make_unique<Impl>()) {}
JlEdgeFluxRegister::JlEdgeFluxRegister(JlEdgeFluxRegister&& other) noexcept = default;
JlEdgeFluxRegister& JlEdgeFluxRegister::operator=(JlEdgeFluxRegister&& other) noexcept = default;
JlEdgeFluxRegister::~JlEdgeFluxRegister() = default;

JlEdgeFluxRegister::JlEdgeFluxRegister(const JlBoxArray& fba, const JlBoxArray& cba,
                                       const JlDistributionMapping& fdm, const JlDistributionMapping& cdm,
                                       const JlGeometry& fgeom, const JlGeometry& cgeom,
                                       int nvar)
    : impl(std::make_unique<Impl>(std::make_unique<amrex::EdgeFluxRegister>(
          fba.impl->ba, cba.impl->ba, fdm.impl->dm, cdm.impl->dm,
          fgeom.impl->geom, cgeom.impl->geom, nvar))) {}

void JlEdgeFluxRegister::reset() { impl->efr->reset(); }

void JlEdgeFluxRegister::crse_add(const JlMFIter& mfi,
                                  const JlMultiFab& Ex, const JlMultiFab& Ey, const JlMultiFab& Ez,
                                  double dt_crse) {
    amrex::Array<amrex::FArrayBox const*, AMREX_SPACEDIM> E_crse{
        &((*Ex.impl->mf)[*mfi.impl->mfi]),
        &((*Ey.impl->mf)[*mfi.impl->mfi]),
        &((*Ez.impl->mf)[*mfi.impl->mfi])
    };
    impl->efr->CrseAdd(*mfi.impl->mfi, E_crse, static_cast<amrex::Real>(dt_crse));
}

void JlEdgeFluxRegister::fine_add(const JlMFIter& mfi,
                                  const JlMultiFab& Ex, const JlMultiFab& Ey, const JlMultiFab& Ez,
                                  double dt_fine) {
    amrex::Array<amrex::FArrayBox const*, AMREX_SPACEDIM> E_fine{
        &((*Ex.impl->mf)[*mfi.impl->mfi]),
        &((*Ey.impl->mf)[*mfi.impl->mfi]),
        &((*Ez.impl->mf)[*mfi.impl->mfi])
    };
    impl->efr->FineAdd(*mfi.impl->mfi, E_fine, static_cast<amrex::Real>(dt_fine));
}

void JlEdgeFluxRegister::reflux(JlMultiFab& Bx, JlMultiFab& By, JlMultiFab& Bz) const {
    amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM> B_crse{
        Bx.impl->mf.get(), By.impl->mf.get(), Bz.impl->mf.get()
    };
    impl->efr->Reflux(B_crse);
}

// ============================================================================
// Linear Solvers (LPInfo, MLPoisson, MLABecLaplacian, MLNodeLaplacian, MLMG)
// ============================================================================

JlLPInfo::JlLPInfo() : impl(std::make_unique<Impl>()) {}
JlLPInfo::JlLPInfo(const JlLPInfo& other) : impl(std::make_unique<Impl>(other.impl->info)) {}
JlLPInfo& JlLPInfo::operator=(const JlLPInfo& other) {
    if (this != &other) {
        impl = std::make_unique<Impl>(other.impl->info);
    }
    return *this;
}
JlLPInfo::JlLPInfo(JlLPInfo&& other) noexcept = default;
JlLPInfo& JlLPInfo::operator=(JlLPInfo&& other) noexcept = default;
JlLPInfo::~JlLPInfo() = default;

JlLPInfo::JlLPInfo(int max_coarsening_level, bool do_agg, bool do_con,
                   int agg_grid_size, int con_grid_size,
                   bool has_metric_term, int hidden_direction)
    : impl(std::make_unique<Impl>()) {
    impl->info.setMaxCoarseningLevel(max_coarsening_level)
        .setAgglomeration(do_agg)
        .setConsolidation(do_con)
        .setAgglomerationGridSize(agg_grid_size)
        .setConsolidationGridSize(con_grid_size)
        .setMetricTerm(has_metric_term)
        .setHiddenDirection(hidden_direction);
}

void JlLPInfo::set_max_coarsening_level(int n) { impl->info.setMaxCoarseningLevel(n); }
void JlLPInfo::set_agglomeration(bool x) { impl->info.setAgglomeration(x); }
void JlLPInfo::set_consolidation(bool x) { impl->info.setConsolidation(x); }
void JlLPInfo::set_agg_grid_size(int x) { impl->info.setAgglomerationGridSize(x); }
void JlLPInfo::set_con_grid_size(int x) { impl->info.setConsolidationGridSize(x); }
void JlLPInfo::set_metric_term(bool x) { impl->info.setMetricTerm(x); }
void JlLPInfo::set_hidden_direction(int n) { impl->info.setHiddenDirection(n); }

JlMLPoisson::JlMLPoisson() : impl(std::make_unique<Impl>()) {}
JlMLPoisson::JlMLPoisson(JlMLPoisson&& other) noexcept = default;
JlMLPoisson& JlMLPoisson::operator=(JlMLPoisson&& other) noexcept = default;
JlMLPoisson::~JlMLPoisson() = default;

JlMLPoisson::JlMLPoisson(const JlGeometry& geom, const JlBoxArray& ba,
                         const JlDistributionMapping& dm, const JlLPInfo& info)
    : impl(std::make_unique<Impl>(std::make_unique<amrex::MLPoisson>(
          amrex::Vector<amrex::Geometry>{geom.impl->geom},
          amrex::Vector<amrex::BoxArray>{ba.impl->ba},
          amrex::Vector<amrex::DistributionMapping>{dm.impl->dm},
          info.impl->info))) {}

void JlMLPoisson::stage_clear() {
    impl->staged_geom.clear();
    impl->staged_ba.clear();
    impl->staged_dm.clear();
}
void JlMLPoisson::stage_push_level(const JlGeometry& g, const JlBoxArray& ba,
                                   const JlDistributionMapping& dm) {
    impl->staged_geom.push_back(g.impl->geom);
    impl->staged_ba.push_back(ba.impl->ba);
    impl->staged_dm.push_back(dm.impl->dm);
}
void JlMLPoisson::define_staged(const JlLPInfo& info) {
    impl->op = std::make_unique<amrex::MLPoisson>(
        impl->staged_geom, impl->staged_ba, impl->staged_dm, info.impl->info);
    stage_clear();
}
void JlMLPoisson::set_domain_bc(int lox, int loy, int loz, int hix, int hiy, int hiz) {
    impl->op->setDomainBC(
        {static_cast<amrex::LinOpBCType>(lox),
         static_cast<amrex::LinOpBCType>(loy),
         static_cast<amrex::LinOpBCType>(loz)},
        {static_cast<amrex::LinOpBCType>(hix),
         static_cast<amrex::LinOpBCType>(hiy),
         static_cast<amrex::LinOpBCType>(hiz)});
}
void JlMLPoisson::set_domain_bc_loc(double lox, double loy, double loz,
                                    double hix, double hiy, double hiz) {
    impl->op->setDomainBCLoc(
        {static_cast<amrex::Real>(lox), static_cast<amrex::Real>(loy), static_cast<amrex::Real>(loz)},
        {static_cast<amrex::Real>(hix), static_cast<amrex::Real>(hiy), static_cast<amrex::Real>(hiz)});
}
void JlMLPoisson::set_level_bc_homog(int amrlev) { impl->op->setLevelBC(amrlev, nullptr); }
void JlMLPoisson::set_level_bc(int amrlev, const JlMultiFab& bcdata) {
    impl->op->setLevelBC(amrlev, bcdata.impl->mf.get());
}
void JlMLPoisson::set_level_bc_robin(int amrlev, const JlMultiFab& bcdata,
                                     const JlMultiFab& ra, const JlMultiFab& rb, const JlMultiFab& rf) {
    impl->op->setLevelBC(amrlev, bcdata.impl->mf.get(),
                         ra.impl->mf.get(), rb.impl->mf.get(), rf.impl->mf.get());
}
void JlMLPoisson::set_coarse_fine_bc(const JlMultiFab& crse, int rx, int ry, int rz, int bc_type) {
    impl->op->setCoarseFineBC(crse.impl->mf.get(), amrex::IntVect(rx, ry, rz),
                              static_cast<amrex::LinOpBCType>(bc_type));
}
void JlMLPoisson::set_coarse_fine_bc_homog(int rx, int ry, int rz, int bc_type) {
    impl->op->setCoarseFineBC(static_cast<const amrex::MultiFab*>(nullptr),
                              amrex::IntVect(rx, ry, rz),
                              static_cast<amrex::LinOpBCType>(bc_type));
}
void JlMLPoisson::set_max_order(int o) { impl->op->setMaxOrder(o); }
int JlMLPoisson::get_max_order() const { return impl->op->getMaxOrder(); }
void JlMLPoisson::set_verbose(int v) { impl->op->setVerbose(v); }
void JlMLPoisson::set_enforce_singular_solvable(bool o) { impl->op->setEnforceSingularSolvable(o); }

JlMLABecLaplacian::JlMLABecLaplacian() : impl(std::make_unique<Impl>()) {}
JlMLABecLaplacian::JlMLABecLaplacian(JlMLABecLaplacian&& other) noexcept = default;
JlMLABecLaplacian& JlMLABecLaplacian::operator=(JlMLABecLaplacian&& other) noexcept = default;
JlMLABecLaplacian::~JlMLABecLaplacian() = default;

JlMLABecLaplacian::JlMLABecLaplacian(const JlGeometry& geom, const JlBoxArray& ba,
                                     const JlDistributionMapping& dm, const JlLPInfo& info, int ncomp)
    : impl(std::make_unique<Impl>(std::make_unique<amrex::MLABecLaplacian>(
          amrex::Vector<amrex::Geometry>{geom.impl->geom},
          amrex::Vector<amrex::BoxArray>{ba.impl->ba},
          amrex::Vector<amrex::DistributionMapping>{dm.impl->dm},
          info.impl->info, amrex::Vector<amrex::FabFactory<amrex::FArrayBox> const*>{}, ncomp))) {}

void JlMLABecLaplacian::stage_clear() {
    impl->staged_geom.clear();
    impl->staged_ba.clear();
    impl->staged_dm.clear();
}
void JlMLABecLaplacian::stage_push_level(const JlGeometry& g, const JlBoxArray& ba,
                                         const JlDistributionMapping& dm) {
    impl->staged_geom.push_back(g.impl->geom);
    impl->staged_ba.push_back(ba.impl->ba);
    impl->staged_dm.push_back(dm.impl->dm);
}
void JlMLABecLaplacian::define_staged(const JlLPInfo& info, int ncomp) {
    impl->op = std::make_unique<amrex::MLABecLaplacian>(
        impl->staged_geom, impl->staged_ba, impl->staged_dm, info.impl->info,
        amrex::Vector<amrex::FabFactory<amrex::FArrayBox> const*>{}, ncomp);
    stage_clear();
}
void JlMLABecLaplacian::set_domain_bc(int lox, int loy, int loz, int hix, int hiy, int hiz) {
    impl->op->setDomainBC(
        {static_cast<amrex::LinOpBCType>(lox),
         static_cast<amrex::LinOpBCType>(loy),
         static_cast<amrex::LinOpBCType>(loz)},
        {static_cast<amrex::LinOpBCType>(hix),
         static_cast<amrex::LinOpBCType>(hiy),
         static_cast<amrex::LinOpBCType>(hiz)});
}
void JlMLABecLaplacian::set_domain_bc_loc(double lox, double loy, double loz,
                                          double hix, double hiy, double hiz) {
    impl->op->setDomainBCLoc(
        {static_cast<amrex::Real>(lox), static_cast<amrex::Real>(loy), static_cast<amrex::Real>(loz)},
        {static_cast<amrex::Real>(hix), static_cast<amrex::Real>(hiy), static_cast<amrex::Real>(hiz)});
}
void JlMLABecLaplacian::set_level_bc_homog(int amrlev) { impl->op->setLevelBC(amrlev, nullptr); }
void JlMLABecLaplacian::set_level_bc(int amrlev, const JlMultiFab& bcdata) {
    impl->op->setLevelBC(amrlev, bcdata.impl->mf.get());
}
void JlMLABecLaplacian::set_level_bc_robin(int amrlev, const JlMultiFab& bcdata,
                                           const JlMultiFab& ra, const JlMultiFab& rb, const JlMultiFab& rf) {
    impl->op->setLevelBC(amrlev, bcdata.impl->mf.get(),
                         ra.impl->mf.get(), rb.impl->mf.get(), rf.impl->mf.get());
}
void JlMLABecLaplacian::set_coarse_fine_bc(const JlMultiFab& crse, int rx, int ry, int rz, int bc_type) {
    impl->op->setCoarseFineBC(crse.impl->mf.get(), amrex::IntVect(rx, ry, rz),
                              static_cast<amrex::LinOpBCType>(bc_type));
}
void JlMLABecLaplacian::set_coarse_fine_bc_homog(int rx, int ry, int rz, int bc_type) {
    impl->op->setCoarseFineBC(static_cast<const amrex::MultiFab*>(nullptr),
                              amrex::IntVect(rx, ry, rz),
                              static_cast<amrex::LinOpBCType>(bc_type));
}
void JlMLABecLaplacian::set_max_order(int o) { impl->op->setMaxOrder(o); }
int JlMLABecLaplacian::get_max_order() const { return impl->op->getMaxOrder(); }
void JlMLABecLaplacian::set_verbose(int v) { impl->op->setVerbose(v); }
void JlMLABecLaplacian::set_enforce_singular_solvable(bool o) { impl->op->setEnforceSingularSolvable(o); }
void JlMLABecLaplacian::set_scalars(double a, double b) {
    impl->op->setScalars(static_cast<amrex::Real>(a), static_cast<amrex::Real>(b));
}
void JlMLABecLaplacian::set_a_coeffs_scalar(int amrlev, double alpha) {
    impl->op->setACoeffs(amrlev, static_cast<amrex::Real>(alpha));
}
void JlMLABecLaplacian::set_a_coeffs(int amrlev, const JlMultiFab& alpha) {
    impl->op->setACoeffs(amrlev, *alpha.impl->mf);
}
void JlMLABecLaplacian::set_b_coeffs_scalar(int amrlev, double beta) {
    impl->op->setBCoeffs(amrlev, static_cast<amrex::Real>(beta));
}
void JlMLABecLaplacian::set_b_coeffs(int amrlev, const JlMultiFab& bx, const JlMultiFab& by, const JlMultiFab& bz) {
    amrex::Array<amrex::MultiFab const*, AMREX_SPACEDIM> b{
        bx.impl->mf.get(), by.impl->mf.get(), bz.impl->mf.get()
    };
    impl->op->setBCoeffs(amrlev, b);
}

JlMLNodeLaplacian::JlMLNodeLaplacian() : impl(std::make_unique<Impl>()) {}
JlMLNodeLaplacian::JlMLNodeLaplacian(JlMLNodeLaplacian&& other) noexcept = default;
JlMLNodeLaplacian& JlMLNodeLaplacian::operator=(JlMLNodeLaplacian&& other) noexcept = default;
JlMLNodeLaplacian::~JlMLNodeLaplacian() = default;

JlMLNodeLaplacian::JlMLNodeLaplacian(const JlGeometry& geom, const JlBoxArray& ba,
                                     const JlDistributionMapping& dm, const JlLPInfo& info, double const_sigma)
    : impl(std::make_unique<Impl>(std::make_unique<amrex::MLNodeLaplacian>(
          amrex::Vector<amrex::Geometry>{geom.impl->geom},
          amrex::Vector<amrex::BoxArray>{ba.impl->ba},
          amrex::Vector<amrex::DistributionMapping>{dm.impl->dm},
          info.impl->info, amrex::Vector<amrex::FabFactory<amrex::FArrayBox> const*>{},
          static_cast<amrex::Real>(const_sigma)))) {}

void JlMLNodeLaplacian::stage_clear() {
    impl->staged_geom.clear();
    impl->staged_ba.clear();
    impl->staged_dm.clear();
}
void JlMLNodeLaplacian::stage_push_level(const JlGeometry& g, const JlBoxArray& ba,
                                         const JlDistributionMapping& dm) {
    impl->staged_geom.push_back(g.impl->geom);
    impl->staged_ba.push_back(ba.impl->ba);
    impl->staged_dm.push_back(dm.impl->dm);
}
void JlMLNodeLaplacian::define_staged(const JlLPInfo& info, double const_sigma) {
    impl->op = std::make_unique<amrex::MLNodeLaplacian>(
        impl->staged_geom, impl->staged_ba, impl->staged_dm, info.impl->info,
        amrex::Vector<amrex::FabFactory<amrex::FArrayBox> const*>{},
        static_cast<amrex::Real>(const_sigma));
    stage_clear();
}
void JlMLNodeLaplacian::set_domain_bc(int lox, int loy, int loz, int hix, int hiy, int hiz) {
    impl->op->setDomainBC(
        {static_cast<amrex::LinOpBCType>(lox),
         static_cast<amrex::LinOpBCType>(loy),
         static_cast<amrex::LinOpBCType>(loz)},
        {static_cast<amrex::LinOpBCType>(hix),
         static_cast<amrex::LinOpBCType>(hiy),
         static_cast<amrex::LinOpBCType>(hiz)});
}
void JlMLNodeLaplacian::set_max_order(int o) { impl->op->setMaxOrder(o); }
int JlMLNodeLaplacian::get_max_order() const { return impl->op->getMaxOrder(); }
void JlMLNodeLaplacian::set_verbose(int v) { impl->op->setVerbose(v); }
void JlMLNodeLaplacian::set_enforce_singular_solvable(bool o) { impl->op->setEnforceSingularSolvable(o); }
void JlMLNodeLaplacian::set_sigma(int amrlev, const JlMultiFab& sigma) {
    impl->op->setSigma(amrlev, *sigma.impl->mf);
}
void JlMLNodeLaplacian::set_gauss_seidel(bool flag) { impl->op->setGaussSeidel(flag); }
void JlMLNodeLaplacian::set_harmonic_average(bool flag) { impl->op->setHarmonicAverage(flag); }
void JlMLNodeLaplacian::comp_divergence_1(JlMultiFab& rhs, JlMultiFab& vel) {
    amrex::Vector<amrex::MultiFab*> r{rhs.impl->mf.get()};
    amrex::Vector<amrex::MultiFab*> v{vel.impl->mf.get()};
    impl->op->compDivergence(r, v);
}
void JlMLNodeLaplacian::update_velocity_1(JlMultiFab& vel, const JlMultiFab& sol) const {
    amrex::Vector<amrex::MultiFab*> v{vel.impl->mf.get()};
    amrex::Vector<amrex::MultiFab const*> s{sol.impl->mf.get()};
    impl->op->updateVelocity(v, s);
}

JlMLMG::JlMLMG(JlMLMG&& other) noexcept = default;
JlMLMG& JlMLMG::operator=(JlMLMG&& other) noexcept = default;
JlMLMG::~JlMLMG() = default;

JlMLMG::JlMLMG(JlMLPoisson& p)
    : impl(std::make_unique<Impl>(std::make_unique<amrex::MLMG>(*p.impl->op))) {}
JlMLMG::JlMLMG(JlMLABecLaplacian& abec)
    : impl(std::make_unique<Impl>(std::make_unique<amrex::MLMG>(*abec.impl->op))) {}
JlMLMG::JlMLMG(JlMLNodeLaplacian& nd)
    : impl(std::make_unique<Impl>(std::make_unique<amrex::MLMG>(*nd.impl->op))) {}

void JlMLMG::set_verbose(int v) { impl->mlmg->setVerbose(v); }
void JlMLMG::set_bottom_verbose(int v) { impl->mlmg->setBottomVerbose(v); }
void JlMLMG::set_max_iter(int n) { impl->mlmg->setMaxIter(n); }
void JlMLMG::set_max_fmg_iter(int n) { impl->mlmg->setMaxFmgIter(n); }
void JlMLMG::set_fixed_iter(int nit) { impl->mlmg->setFixedIter(nit); }
void JlMLMG::set_pre_smooth(int n) { impl->mlmg->setPreSmooth(n); }
void JlMLMG::set_post_smooth(int n) { impl->mlmg->setPostSmooth(n); }
void JlMLMG::set_final_smooth(int n) { impl->mlmg->setFinalSmooth(n); }
void JlMLMG::set_bottom_smooth(int n) { impl->mlmg->setBottomSmooth(n); }
void JlMLMG::set_bottom_solver(int s) {
    impl->mlmg->setBottomSolver(static_cast<amrex::BottomSolver>(s));
}
void JlMLMG::set_bottom_max_iter(int n) { impl->mlmg->setBottomMaxIter(n); }
void JlMLMG::set_bottom_tolerance(double t) {
    impl->mlmg->setBottomTolerance(static_cast<amrex::Real>(t));
}
void JlMLMG::set_bottom_tolerance_abs(double t) {
    impl->mlmg->setBottomToleranceAbs(static_cast<amrex::Real>(t));
}
void JlMLMG::set_final_fill_bc(int flag) { impl->mlmg->setFinalFillBC(flag); }
int JlMLMG::num_amr_levels() const { return impl->mlmg->numAMRLevels(); }
double JlMLMG::get_init_residual() const { return static_cast<double>(impl->mlmg->getInitResidual()); }
double JlMLMG::get_final_residual() const { return static_cast<double>(impl->mlmg->getFinalResidual()); }
double JlMLMG::get_init_rhs() const { return static_cast<double>(impl->mlmg->getInitRHS()); }

void JlMLMG::stage_clear() {
    impl->staged_sol.clear();
    impl->staged_rhs.clear();
    impl->staged_out.clear();
    impl->staged_face_vec.clear();
}
void JlMLMG::stage_push_sol_rhs(JlMultiFab& sol, const JlMultiFab& rhs) {
    impl->staged_sol.push_back(sol.impl->mf.get());
    impl->staged_rhs.push_back(rhs.impl->mf.get());
}
void JlMLMG::stage_push_out_sol_rhs(JlMultiFab& out, JlMultiFab& sol, const JlMultiFab& rhs) {
    impl->staged_out.push_back(out.impl->mf.get());
    impl->staged_sol.push_back(sol.impl->mf.get());
    impl->staged_rhs.push_back(rhs.impl->mf.get());
}
void JlMLMG::stage_push_out_in(JlMultiFab& out, JlMultiFab& in) {
    impl->staged_out.push_back(out.impl->mf.get());
    impl->staged_sol.push_back(in.impl->mf.get());
}
void JlMLMG::stage_push_face_vec(JlMultiFab& fx, JlMultiFab& fy, JlMultiFab& fz) {
    impl->staged_face_vec.push_back({fx.impl->mf.get(), fy.impl->mf.get(), fz.impl->mf.get()});
}
void JlMLMG::stage_push_out(JlMultiFab& out) {
    impl->staged_out.push_back(out.impl->mf.get());
}

double JlMLMG::solve_staged(double tol_rel, double tol_abs) {
    amrex::Real res = impl->mlmg->solve(
        impl->staged_sol, impl->staged_rhs,
        static_cast<amrex::Real>(tol_rel), static_cast<amrex::Real>(tol_abs));
    stage_clear();
    return static_cast<double>(res);
}
void JlMLMG::get_grad_solution_staged(int loc) {
    impl->mlmg->getGradSolution(impl->staged_face_vec,
                                static_cast<amrex::MLLinOp::Location>(loc));
    stage_clear();
}
void JlMLMG::get_fluxes_face_staged(int loc) {
    impl->mlmg->getFluxes(impl->staged_face_vec,
                          static_cast<amrex::MLLinOp::Location>(loc));
    stage_clear();
}
void JlMLMG::get_fluxes_cc_staged(int loc) {
    impl->mlmg->getFluxes(impl->staged_out,
                          static_cast<amrex::MLLinOp::Location>(loc));
    stage_clear();
}
void JlMLMG::comp_residual_staged() {
    impl->mlmg->compResidual(impl->staged_out, impl->staged_sol, impl->staged_rhs);
    stage_clear();
}
void JlMLMG::apply_staged() {
    impl->mlmg->apply(impl->staged_out, impl->staged_sol);
    stage_clear();
}

// ============================================================================
// Free Functions Called by CxxWrap Module
// ============================================================================

namespace amrex_jl {

void init_with_options(bool use_parmparse,
                       int64_t arena_init_size,
                       int64_t arena_release_threshold,
                       int32_t use_gpu_aware_mpi,
                       bool managed_arena) {
    if (!amrex::Initialized()) {
        const int sigs[] = {SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGABRT, SIGINT, SIGTERM};
        struct sigaction saved_sa[7];
        for (int i = 0; i < 7; ++i) {
            sigaction(sigs[i], nullptr, &saved_sa[i]);
        }
        int argc = 0;
        char** argv = nullptr;
        amrex::Initialize(argc, argv, use_parmparse, MPI_COMM_WORLD, [=]() {
            amrex::system::signal_handling = false;
            amrex::system::handle_sigsegv = false;
            amrex::system::handle_sigterm = false;
            amrex::system::handle_sigint = false;
            amrex::system::handle_sigabrt = false;
            amrex::system::handle_sigfpe = false;
            amrex::system::handle_sigill = false;

            amrex::ParmParse pp("amrex");
            if (arena_init_size >= 0) {
                pp.add("the_arena_init_size", static_cast<long long>(arena_init_size));
            }
            if (arena_release_threshold >= 0) {
                pp.add("the_arena_release_threshold", static_cast<long long>(arena_release_threshold));
            }
            if (use_gpu_aware_mpi >= 0) {
                pp.add("use_gpu_aware_mpi", static_cast<int>(use_gpu_aware_mpi != 0 ? 1 : 0));
            }
#ifdef AMREX_USE_GPU
            if (managed_arena) {
                pp.add("the_arena_is_managed", 1);
            }
#else
            (void)managed_arena;
#endif
        });
        for (int i = 0; i < 7; ++i) {
            sigaction(sigs[i], &saved_sa[i], nullptr);
        }
    }
    amrex::MFIter::allowMultipleMFIters(true);
}

void init(bool use_parmparse) {
    init_with_options(use_parmparse, -1, -1, -1, false);
}

bool initialized() { return amrex::Initialized(); }

void finalize() {
    if (amrex::Initialized()) {
        g_nodal_scratch.reset();
        const int sigs[] = {SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGABRT, SIGINT, SIGTERM};
        struct sigaction saved_sa[7];
        for (int i = 0; i < 7; ++i) {
            sigaction(sigs[i], nullptr, &saved_sa[i]);
        }
        amrex::Finalize();
        for (int i = 0; i < 7; ++i) {
            sigaction(sigs[i], &saved_sa[i], nullptr);
        }
    }
}

int parallel_myproc() { return amrex::ParallelDescriptor::MyProc(); }
int parallel_nprocs() { return amrex::ParallelDescriptor::NProcs(); }
bool parallel_ioprocessor() { return amrex::ParallelDescriptor::IOProcessor(); }
void parallel_barrier() { amrex::ParallelDescriptor::Barrier(); }

double parallel_reduce_sum_real(double val) {
    amrex::Real v = static_cast<amrex::Real>(val);
    amrex::ParallelDescriptor::ReduceRealSum(v);
    return static_cast<double>(v);
}
double parallel_reduce_max_real(double val) {
    amrex::Real v = static_cast<amrex::Real>(val);
    amrex::ParallelDescriptor::ReduceRealMax(v);
    return static_cast<double>(v);
}
double parallel_reduce_min_real(double val) {
    amrex::Real v = static_cast<amrex::Real>(val);
    amrex::ParallelDescriptor::ReduceRealMin(v);
    return static_cast<double>(v);
}
int64_t parallel_reduce_sum_long(int64_t val) {
    amrex::Long lval = val;
    amrex::ParallelDescriptor::ReduceLongSum(lval);
    return static_cast<int64_t>(lval);
}
void parallel_reduce_sum_real_vec(double* data, int64_t len) {
    if (len <= 0) return;
#ifdef AMREX_USE_FLOAT
    std::vector<amrex::Real> tmp(static_cast<std::size_t>(len));
    for (int64_t i = 0; i < len; ++i) {
        tmp[i] = static_cast<amrex::Real>(data[i]);
    }
    amrex::ParallelDescriptor::ReduceRealSum(tmp.data(), static_cast<int>(len));
    for (int64_t i = 0; i < len; ++i) {
        data[i] = static_cast<double>(tmp[i]);
    }
#else
    amrex::ParallelDescriptor::ReduceRealSum(data, static_cast<int>(len));
#endif
}

JlBoxArray make_box_array_from_bounds(const int32_t* bounds6, int64_t nboxes) {
    amrex::BoxList bl;
    bl.reserve(static_cast<std::size_t>(nboxes));
    for (int64_t i = 0; i < nboxes; ++i) {
        const int32_t* b = bounds6 + 6 * i;
        bl.push_back(amrex::Box(amrex::IntVect(b[0], b[1], b[2]),
                                amrex::IntVect(b[3], b[4], b[5])));
    }
    return wrap_ba(amrex::BoxArray(std::move(bl)));
}

JlDistributionMapping make_knapsack_dmap_raw(const double* costs, int64_t nboxes) {
    amrex::Vector<amrex::Real> rcost(static_cast<std::size_t>(nboxes));
    for (int64_t i = 0; i < nboxes; ++i) {
        rcost[i] = static_cast<amrex::Real>(costs[i]);
    }
    return wrap_dm(amrex::DistributionMapping::makeKnapSack(rcost));
}

JlDistributionMapping make_sfc_dmap_raw(const double* costs, int64_t nboxes,
                                        const JlBoxArray& ba, bool sort) {
    amrex::Vector<amrex::Real> rcost(static_cast<std::size_t>(nboxes));
    for (int64_t i = 0; i < nboxes; ++i) {
        rcost[i] = static_cast<amrex::Real>(costs[i]);
    }
    return wrap_dm(amrex::DistributionMapping::makeSFC(rcost, ba.impl->ba, sort));
}

void fill_domain_boundary(JlMultiFab& mf, const JlGeometry& geom, const JlBCRec& bc) {
    amrex::Vector<amrex::BCRec> bcs(mf.n_comp(), bc.impl->bcr);
    amrex::FillDomainBoundary(*mf.impl->mf, geom.impl->geom, bcs);
}

void fill_domain_boundary_val(JlMultiFab& mf, const JlGeometry& geom,
                              const JlBCRec& bc, double time,
                              double vlo_x, double vlo_y, double vlo_z,
                              double vhi_x, double vhi_y, double vhi_z) {
    int ncomp = mf.n_comp();
    amrex::Vector<amrex::BCRec> bcs(ncomp, bc.impl->bcr);
    ExtDirFillOp op{
        {static_cast<amrex::Real>(vlo_x), static_cast<amrex::Real>(vlo_y), static_cast<amrex::Real>(vlo_z)},
        {static_cast<amrex::Real>(vhi_x), static_cast<amrex::Real>(vhi_y), static_cast<amrex::Real>(vhi_z)}
    };
    amrex::PhysBCFunct<amrex::GpuBndryFuncFab<ExtDirFillOp>> physbc(
        geom.impl->geom, bcs, amrex::GpuBndryFuncFab<ExtDirFillOp>(op));
    physbc(*mf.impl->mf, 0, ncomp, mf.impl->mf->nGrowVect(), static_cast<amrex::Real>(time), 0);
}

void interp_from_coarse_to_fine(JlMultiFab& coarse, JlMultiFab& fine,
                                int icomp, int ncomp,
                                int rx, int ry, int rz,
                                const JlGeometry& cgeom, const JlGeometry& fgeom,
                                int interp_type, int nghost) {
    amrex::MultiFab f(*fine.impl->mf, amrex::make_alias, icomp, ncomp);
    amrex::MultiFab c(*coarse.impl->mf, amrex::make_alias, icomp, ncomp);
    int lo_bc[3] = {amrex::BCType::int_dir, amrex::BCType::int_dir, amrex::BCType::int_dir};
    int hi_bc[3] = {amrex::BCType::int_dir, amrex::BCType::int_dir, amrex::BCType::int_dir};
    amrex::Vector<amrex::BCRec> bcs(ncomp, amrex::BCRec(lo_bc, hi_bc));
    PhysBCFunctNoOpFab<amrex::FArrayBox> cphysbc, fphysbc;
    amrex::Interpolater* mapper = get_interpolater(interp_type);
    amrex::InterpFromCoarseLevel(f, amrex::IntVect(nghost), amrex::Real(0), c, 0, 0, ncomp,
                                 cgeom.impl->geom, fgeom.impl->geom, cphysbc, 0, fphysbc, 0,
                                 amrex::IntVect(rx, ry, rz), mapper, bcs, 0);
}

void interp_from_coarse_to_fine_bc(JlMultiFab& coarse, JlMultiFab& fine,
                                   int icomp, int ncomp,
                                   int rx, int ry, int rz,
                                   const JlGeometry& cgeom, const JlGeometry& fgeom,
                                   int interp_type, int nghost,
                                   const JlBCRec& bc,
                                   double vlo_x, double vlo_y, double vlo_z,
                                   double vhi_x, double vhi_y, double vhi_z) {
    amrex::MultiFab f(*fine.impl->mf, amrex::make_alias, icomp, ncomp);
    amrex::MultiFab c(*coarse.impl->mf, amrex::make_alias, icomp, ncomp);
    amrex::Vector<amrex::BCRec> bcs(ncomp, bc.impl->bcr);
    ExtDirFillOp op{
        {static_cast<amrex::Real>(vlo_x), static_cast<amrex::Real>(vlo_y), static_cast<amrex::Real>(vlo_z)},
        {static_cast<amrex::Real>(vhi_x), static_cast<amrex::Real>(vhi_y), static_cast<amrex::Real>(vhi_z)}
    };
    amrex::PhysBCFunct<amrex::GpuBndryFuncFab<ExtDirFillOp>> cphysbc(
        cgeom.impl->geom, bcs, amrex::GpuBndryFuncFab<ExtDirFillOp>(op));
    amrex::PhysBCFunct<amrex::GpuBndryFuncFab<ExtDirFillOp>> fphysbc(
        fgeom.impl->geom, bcs, amrex::GpuBndryFuncFab<ExtDirFillOp>(op));
    amrex::Interpolater* mapper = get_interpolater(interp_type);
    amrex::InterpFromCoarseLevel(f, amrex::IntVect(nghost), amrex::Real(0), c, 0, 0, ncomp,
                                 cgeom.impl->geom, fgeom.impl->geom, cphysbc, 0, fphysbc, 0,
                                 amrex::IntVect(rx, ry, rz), mapper, bcs, 0);
}

void fill_patch_single_level(JlMultiFab& dst, double time,
                             JlMultiFab& src, int scomp, int dcomp, int ncomp,
                             const JlGeometry& geom) {
    PhysBCFunctNoOpFab<amrex::FArrayBox> physbc;
    amrex::Vector<amrex::MultiFab*> smf{src.impl->mf.get()};
    amrex::Vector<amrex::Real> stime{static_cast<amrex::Real>(time)};
    amrex::FillPatchSingleLevel(*dst.impl->mf, static_cast<amrex::Real>(time), smf, stime,
                                scomp, dcomp, ncomp, geom.impl->geom, physbc, 0);
}

void fill_patch_single_level_bc(JlMultiFab& dst, double time,
                                JlMultiFab& src, int scomp, int dcomp, int ncomp,
                                const JlGeometry& geom, const JlBCRec& bc,
                                double vlo_x, double vlo_y, double vlo_z,
                                double vhi_x, double vhi_y, double vhi_z) {
    amrex::Vector<amrex::BCRec> bcs(ncomp, bc.impl->bcr);
    ExtDirFillOp op{
        {static_cast<amrex::Real>(vlo_x), static_cast<amrex::Real>(vlo_y), static_cast<amrex::Real>(vlo_z)},
        {static_cast<amrex::Real>(vhi_x), static_cast<amrex::Real>(vhi_y), static_cast<amrex::Real>(vhi_z)}
    };
    amrex::PhysBCFunct<amrex::GpuBndryFuncFab<ExtDirFillOp>> physbc(
        geom.impl->geom, bcs, amrex::GpuBndryFuncFab<ExtDirFillOp>(op));
    amrex::Vector<amrex::MultiFab*> smf{src.impl->mf.get()};
    amrex::Vector<amrex::Real> stime{static_cast<amrex::Real>(time)};
    amrex::FillPatchSingleLevel(*dst.impl->mf, static_cast<amrex::Real>(time), smf, stime,
                                scomp, dcomp, ncomp, geom.impl->geom, physbc, 0);
}

void fill_patch_two_levels(JlMultiFab& dst, double time,
                           JlMultiFab& cmf, JlMultiFab& fmf,
                           int scomp, int dcomp, int ncomp,
                           const JlGeometry& cgeom, const JlGeometry& fgeom,
                           int rx, int ry, int rz, int interp_type) {
    PhysBCFunctNoOpFab<amrex::FArrayBox> cphysbc, fphysbc;
    amrex::Vector<amrex::MultiFab*> cmf_vec{cmf.impl->mf.get()};
    amrex::Vector<amrex::MultiFab*> fmf_vec{fmf.impl->mf.get()};
    amrex::Vector<amrex::Real> ct{static_cast<amrex::Real>(time)};
    amrex::Vector<amrex::Real> ft{static_cast<amrex::Real>(time)};
    int lo_bc[3] = {amrex::BCType::int_dir, amrex::BCType::int_dir, amrex::BCType::int_dir};
    int hi_bc[3] = {amrex::BCType::int_dir, amrex::BCType::int_dir, amrex::BCType::int_dir};
    amrex::Vector<amrex::BCRec> bcs(ncomp, amrex::BCRec(lo_bc, hi_bc));
    amrex::Interpolater* mapper = get_interpolater(interp_type);
    amrex::FillPatchTwoLevels(*dst.impl->mf, static_cast<amrex::Real>(time),
                              cmf_vec, ct, fmf_vec, ft,
                              scomp, dcomp, ncomp, cgeom.impl->geom, fgeom.impl->geom,
                              cphysbc, 0, fphysbc, 0,
                              amrex::IntVect(rx, ry, rz), mapper, bcs, 0);
}

void fill_patch_two_levels_bc(JlMultiFab& dst, double time,
                              JlMultiFab& cmf, JlMultiFab& fmf,
                              int scomp, int dcomp, int ncomp,
                              const JlGeometry& cgeom, const JlGeometry& fgeom,
                              int rx, int ry, int rz, int interp_type,
                              const JlBCRec& bc,
                              double vlo_x, double vlo_y, double vlo_z,
                              double vhi_x, double vhi_y, double vhi_z) {
    amrex::Vector<amrex::BCRec> bcs(ncomp, bc.impl->bcr);
    ExtDirFillOp op{
        {static_cast<amrex::Real>(vlo_x), static_cast<amrex::Real>(vlo_y), static_cast<amrex::Real>(vlo_z)},
        {static_cast<amrex::Real>(vhi_x), static_cast<amrex::Real>(vhi_y), static_cast<amrex::Real>(vhi_z)}
    };
    amrex::PhysBCFunct<amrex::GpuBndryFuncFab<ExtDirFillOp>> cphysbc(
        cgeom.impl->geom, bcs, amrex::GpuBndryFuncFab<ExtDirFillOp>(op));
    amrex::PhysBCFunct<amrex::GpuBndryFuncFab<ExtDirFillOp>> fphysbc(
        fgeom.impl->geom, bcs, amrex::GpuBndryFuncFab<ExtDirFillOp>(op));
    amrex::Vector<amrex::MultiFab*> cmf_vec{cmf.impl->mf.get()};
    amrex::Vector<amrex::MultiFab*> fmf_vec{fmf.impl->mf.get()};
    amrex::Vector<amrex::Real> ct{static_cast<amrex::Real>(time)};
    amrex::Vector<amrex::Real> ft{static_cast<amrex::Real>(time)};
    amrex::Interpolater* mapper = get_interpolater(interp_type);
    amrex::FillPatchTwoLevels(*dst.impl->mf, static_cast<amrex::Real>(time),
                              cmf_vec, ct, fmf_vec, ft,
                              scomp, dcomp, ncomp, cgeom.impl->geom, fgeom.impl->geom,
                              cphysbc, 0, fphysbc, 0,
                              amrex::IntVect(rx, ry, rz), mapper, bcs, 0);
}

void fill_patch_two_levels_time(JlMultiFab& dst, double time,
                                JlMultiFab& cmf_old, double t_old,
                                JlMultiFab& cmf_new, double t_new,
                                JlMultiFab& fmf, double ft,
                                int scomp, int dcomp, int ncomp,
                                const JlGeometry& cgeom, const JlGeometry& fgeom,
                                int rx, int ry, int rz, int interp_type) {
    PhysBCFunctNoOpFab<amrex::FArrayBox> cphysbc, fphysbc;
    amrex::Vector<amrex::MultiFab*> cmf_vec{cmf_old.impl->mf.get(), cmf_new.impl->mf.get()};
    amrex::Vector<amrex::Real> ct{static_cast<amrex::Real>(t_old), static_cast<amrex::Real>(t_new)};
    amrex::Vector<amrex::MultiFab*> fmf_vec{fmf.impl->mf.get()};
    amrex::Vector<amrex::Real> ft_vec{static_cast<amrex::Real>(ft)};
    int lo_bc[3] = {amrex::BCType::int_dir, amrex::BCType::int_dir, amrex::BCType::int_dir};
    int hi_bc[3] = {amrex::BCType::int_dir, amrex::BCType::int_dir, amrex::BCType::int_dir};
    amrex::Vector<amrex::BCRec> bcs(ncomp, amrex::BCRec(lo_bc, hi_bc));
    amrex::Interpolater* mapper = get_interpolater(interp_type);
    amrex::FillPatchTwoLevels(*dst.impl->mf, static_cast<amrex::Real>(time),
                              cmf_vec, ct, fmf_vec, ft_vec,
                              scomp, dcomp, ncomp, cgeom.impl->geom, fgeom.impl->geom,
                              cphysbc, 0, fphysbc, 0,
                              amrex::IntVect(rx, ry, rz), mapper, bcs, 0);
}

void fill_patch_two_levels_time_bc(JlMultiFab& dst, double time,
                                   JlMultiFab& cmf_old, double t_old,
                                   JlMultiFab& cmf_new, double t_new,
                                   JlMultiFab& fmf, double ft,
                                   int scomp, int dcomp, int ncomp,
                                   const JlGeometry& cgeom, const JlGeometry& fgeom,
                                   int rx, int ry, int rz, int interp_type,
                                   const JlBCRec& bc,
                                   double vlo_x, double vlo_y, double vlo_z,
                                   double vhi_x, double vhi_y, double vhi_z) {
    amrex::Vector<amrex::BCRec> bcs(ncomp, bc.impl->bcr);
    ExtDirFillOp op{
        {static_cast<amrex::Real>(vlo_x), static_cast<amrex::Real>(vlo_y), static_cast<amrex::Real>(vlo_z)},
        {static_cast<amrex::Real>(vhi_x), static_cast<amrex::Real>(vhi_y), static_cast<amrex::Real>(vhi_z)}
    };
    amrex::PhysBCFunct<amrex::GpuBndryFuncFab<ExtDirFillOp>> cphysbc(
        cgeom.impl->geom, bcs, amrex::GpuBndryFuncFab<ExtDirFillOp>(op));
    amrex::PhysBCFunct<amrex::GpuBndryFuncFab<ExtDirFillOp>> fphysbc(
        fgeom.impl->geom, bcs, amrex::GpuBndryFuncFab<ExtDirFillOp>(op));
    amrex::Vector<amrex::MultiFab*> cmf_vec{cmf_old.impl->mf.get(), cmf_new.impl->mf.get()};
    amrex::Vector<amrex::Real> ct{static_cast<amrex::Real>(t_old), static_cast<amrex::Real>(t_new)};
    amrex::Vector<amrex::MultiFab*> fmf_vec{fmf.impl->mf.get()};
    amrex::Vector<amrex::Real> ft_vec{static_cast<amrex::Real>(ft)};
    amrex::Interpolater* mapper = get_interpolater(interp_type);
    amrex::FillPatchTwoLevels(*dst.impl->mf, static_cast<amrex::Real>(time),
                              cmf_vec, ct, fmf_vec, ft_vec,
                              scomp, dcomp, ncomp, cgeom.impl->geom, fgeom.impl->geom,
                              cphysbc, 0, fphysbc, 0,
                              amrex::IntVect(rx, ry, rz), mapper, bcs, 0);
}

void interp_faces_from_coarse_to_fine(JlMultiFab& cx, JlMultiFab& cy, JlMultiFab& cz,
                                      JlMultiFab& fx, JlMultiFab& fy, JlMultiFab& fz,
                                      int icomp, int ncomp,
                                      int rx, int ry, int rz,
                                      const JlGeometry& cgeom, const JlGeometry& fgeom,
                                      int interp_type, int nghost) {
    amrex::MultiFab fx_a(*fx.impl->mf, amrex::make_alias, icomp, ncomp);
    amrex::MultiFab fy_a(*fy.impl->mf, amrex::make_alias, icomp, ncomp);
    amrex::MultiFab fz_a(*fz.impl->mf, amrex::make_alias, icomp, ncomp);
    amrex::MultiFab cx_a(*cx.impl->mf, amrex::make_alias, icomp, ncomp);
    amrex::MultiFab cy_a(*cy.impl->mf, amrex::make_alias, icomp, ncomp);
    amrex::MultiFab cz_a(*cz.impl->mf, amrex::make_alias, icomp, ncomp);
    amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM> f_arr{&fx_a, &fy_a, &fz_a};
    amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM> c_arr{&cx_a, &cy_a, &cz_a};
    int lo_bc[3] = {amrex::BCType::int_dir, amrex::BCType::int_dir, amrex::BCType::int_dir};
    int hi_bc[3] = {amrex::BCType::int_dir, amrex::BCType::int_dir, amrex::BCType::int_dir};
    amrex::Array<amrex::Vector<amrex::BCRec>, AMREX_SPACEDIM> bcs;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        bcs[d].assign(ncomp, amrex::BCRec(lo_bc, hi_bc));
    }
    amrex::Array<PhysBCFunctNoOpFab<amrex::FArrayBox>, AMREX_SPACEDIM> cphysbc, fphysbc;
    amrex::Interpolater* mapper = get_interpolater(interp_type);
    int ng_eff = std::max(nghost, std::max(fx.impl->mf->nGrow(),
                                           std::max(fy.impl->mf->nGrow(), fz.impl->mf->nGrow())));
    amrex::InterpFromCoarseLevel(f_arr, amrex::IntVect(ng_eff), amrex::Real(0), c_arr, 0, 0, ncomp,
                                 cgeom.impl->geom, fgeom.impl->geom, cphysbc, 0, fphysbc, 0,
                                 amrex::IntVect(rx, ry, rz), mapper, bcs, 0);
}

void fill_patch_faces_two_levels(JlMultiFab& dx_mf, JlMultiFab& dy_mf, JlMultiFab& dz_mf,
                                 double time,
                                 JlMultiFab& cx, JlMultiFab& cy, JlMultiFab& cz,
                                 JlMultiFab& fx, JlMultiFab& fy, JlMultiFab& fz,
                                 int scomp, int dcomp, int ncomp,
                                 const JlGeometry& cgeom, const JlGeometry& fgeom,
                                 int rx, int ry, int rz, int interp_type) {
    amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM> dst_arr{
        dx_mf.impl->mf.get(), dy_mf.impl->mf.get(), dz_mf.impl->mf.get()
    };
    amrex::Vector<amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>> cmf_vec{
        {cx.impl->mf.get(), cy.impl->mf.get(), cz.impl->mf.get()}
    };
    amrex::Vector<amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>> fmf_vec{
        {fx.impl->mf.get(), fy.impl->mf.get(), fz.impl->mf.get()}
    };
    amrex::Vector<amrex::Real> ct{static_cast<amrex::Real>(time)};
    amrex::Vector<amrex::Real> ft{static_cast<amrex::Real>(time)};
    int lo_bc[3] = {amrex::BCType::int_dir, amrex::BCType::int_dir, amrex::BCType::int_dir};
    int hi_bc[3] = {amrex::BCType::int_dir, amrex::BCType::int_dir, amrex::BCType::int_dir};
    amrex::Array<amrex::Vector<amrex::BCRec>, AMREX_SPACEDIM> bcs;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        bcs[d].assign(ncomp, amrex::BCRec(lo_bc, hi_bc));
    }
    amrex::Array<PhysBCFunctNoOpFab<amrex::FArrayBox>, AMREX_SPACEDIM> cphysbc, fphysbc;
    amrex::Interpolater* mapper = get_interpolater(interp_type);
    amrex::FillPatchTwoLevels(dst_arr, static_cast<amrex::Real>(time), cmf_vec, ct, fmf_vec, ft,
                              scomp, dcomp, ncomp, cgeom.impl->geom, fgeom.impl->geom,
                              cphysbc, 0, fphysbc, 0,
                              amrex::IntVect(rx, ry, rz), mapper, bcs, 0);
}

void define_fine_mask(JliMultiFab& out,
                      const JlBoxArray& cba, const JlDistributionMapping& cdm,
                      int ngx, int ngy, int ngz,
                      const JlBoxArray& fba,
                      int rx, int ry, int rz,
                      const JlGeometry& cgeom,
                      int crse_val, int fine_val) {
    out.impl->imf = std::make_unique<amrex::iMultiFab>(
        amrex::makeFineMask(cba.impl->ba, cdm.impl->dm, amrex::IntVect(ngx, ngy, ngz),
                            fba.impl->ba, amrex::IntVect(rx, ry, rz),
                            cgeom.impl->geom.periodicity(), crse_val, fine_val));
}

void average_down(const JlMultiFab& fine, JlMultiFab& coarse,
                  const JlGeometry& fgeom, const JlGeometry& cgeom,
                  int scomp, int ncomp, int rx, int ry, int rz) {
    amrex::average_down(*fine.impl->mf, *coarse.impl->mf, fgeom.impl->geom, cgeom.impl->geom,
                        scomp, ncomp, amrex::IntVect(rx, ry, rz));
}

void average_down_nodal(const JlMultiFab& fine, JlMultiFab& coarse,
                        int rx, int ry, int rz, int nghost) {
    amrex::average_down_nodal(*fine.impl->mf, *coarse.impl->mf,
                              amrex::IntVect(rx, ry, rz), nghost);
}

void average_down_faces(const JlMultiFab& fx_fine, const JlMultiFab& fy_fine,
                        const JlMultiFab& fz_fine,
                        JlMultiFab& fx_crse, JlMultiFab& fy_crse,
                        JlMultiFab& fz_crse,
                        int rx, int ry, int rz, const JlGeometry& cgeom) {
    amrex::Array<const amrex::MultiFab*, AMREX_SPACEDIM> fine_arr{
        fx_fine.impl->mf.get(), fy_fine.impl->mf.get(), fz_fine.impl->mf.get()
    };
    amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM> crse_arr{
        fx_crse.impl->mf.get(), fy_crse.impl->mf.get(), fz_crse.impl->mf.get()
    };
    amrex::average_down_faces(fine_arr, crse_arr, amrex::IntVect(rx, ry, rz), cgeom.impl->geom);
}

void average_down_face(const JlMultiFab& fine, JlMultiFab& crse,
                       int rx, int ry, int rz, const JlGeometry& cgeom) {
    amrex::average_down_faces(*fine.impl->mf, *crse.impl->mf,
                              amrex::IntVect(rx, ry, rz), cgeom.impl->geom);
}

void average_down_edges(const JlMultiFab& ex_fine, const JlMultiFab& ey_fine,
                        const JlMultiFab& ez_fine,
                        JlMultiFab& ex_crse, JlMultiFab& ey_crse,
                        JlMultiFab& ez_crse,
                        int rx, int ry, int rz, int ngcrse) {
    amrex::Array<const amrex::MultiFab*, AMREX_SPACEDIM> fine_arr{
        ex_fine.impl->mf.get(), ey_fine.impl->mf.get(), ez_fine.impl->mf.get()
    };
    amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM> crse_arr{
        ex_crse.impl->mf.get(), ey_crse.impl->mf.get(), ez_crse.impl->mf.get()
    };
    amrex::average_down_edges(fine_arr, crse_arr, amrex::IntVect(rx, ry, rz), ngcrse);
}

void sum_fine_to_coarse_nodal(JlMultiFab& coarse, const JlMultiFab& fine,
                              int icomp, int ncomp,
                              int rx, int ry, int rz) {
    amrex::MultiFab f(*fine.impl->mf, amrex::make_alias, icomp, ncomp);
    amrex::MultiFab c(*coarse.impl->mf, amrex::make_alias, icomp, ncomp);
    amrex::MultiFab& ctmp = g_nodal_scratch.get(c, ncomp);
    ctmp.setVal(amrex::Real(0));
    amrex::average_down_nodal(f, ctmp, amrex::IntVect(rx, ry, rz));
    amrex::MultiFab::Add(c, ctmp, 0, 0, ncomp, 0);
}

JliMultiFab tag_cells_by_value(JlAmrCore& amr, int lev, const JlMultiFab& mf,
                               double threshold, int comp0, bool abs_val) {
    const amrex::MultiFab& src = *mf.impl->mf;
    JliMultiFab out;
    out.impl->imf = std::make_unique<amrex::iMultiFab>(src.boxArray(), src.DistributionMap(), 1, 0);
    amrex::iMultiFab& mask = *out.impl->imf;
    mask.setVal(0);

    const amrex::Real thresh = static_cast<amrex::Real>(threshold);
    for (amrex::MFIter mfi(src); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.validbox();
        const auto s_arr = src.const_array(mfi);
        const auto m_arr = mask.array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const amrex::Real v = abs_val ? amrex::Math::abs(s_arr(i, j, k, comp0)) : s_arr(i, j, k, comp0);
            if (v >= thresh) {
                m_arr(i, j, k, 0) = 1;
            }
        });
    }
    amr.set_tag_mask(lev, out);
    return out;
}

JliMultiFab tag_cells_by_grad(JlAmrCore& amr, int lev, const JlMultiFab& mf,
                              double grad_threshold, int comp0) {
    const amrex::MultiFab& src = *mf.impl->mf;
    JliMultiFab out;
    out.impl->imf = std::make_unique<amrex::iMultiFab>(src.boxArray(), src.DistributionMap(), 1, 0);
    amrex::iMultiFab& mask = *out.impl->imf;
    mask.setVal(0);

    const amrex::Real thresh = static_cast<amrex::Real>(grad_threshold);
    for (amrex::MFIter mfi(src); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.validbox();
        const amrex::Box& fbx = src[mfi].box();
        const auto flo = amrex::lbound(fbx);
        const auto fhi = amrex::ubound(fbx);
        const auto s_arr = src.const_array(mfi);
        const auto m_arr = mask.array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const amrex::Real vc = s_arr(i, j, k, comp0);
            const int ip = amrex::min(i + 1, fhi.x);
            const int im = amrex::max(i - 1, flo.x);
            const int jp = amrex::min(j + 1, fhi.y);
            const int jm = amrex::max(j - 1, flo.y);
            const int kp = amrex::min(k + 1, fhi.z);
            const int km = amrex::max(k - 1, flo.z);
            const amrex::Real gx = amrex::max(amrex::Math::abs(s_arr(ip, j, k, comp0) - vc),
                                              amrex::Math::abs(vc - s_arr(im, j, k, comp0)));
            const amrex::Real gy = amrex::max(amrex::Math::abs(s_arr(i, jp, k, comp0) - vc),
                                              amrex::Math::abs(vc - s_arr(i, jm, k, comp0)));
            const amrex::Real gz = amrex::max(amrex::Math::abs(s_arr(i, j, kp, comp0) - vc),
                                              amrex::Math::abs(vc - s_arr(i, j, km, comp0)));
            if (amrex::max(gx, amrex::max(gy, gz)) >= thresh) {
                m_arr(i, j, k, 0) = 1;
            }
        });
    }
    amr.set_tag_mask(lev, out);
    return out;
}

int64_t next_particle_id() {
    return static_cast<int64_t>(amrex::Particle<0, 0>::NextID());
}

void write_single_level_plotfile(const std::string& plotfilename,
                                 const JlMultiFab& mf,
                                 const std::string& varnames_csv,
                                 const JlGeometry& geom,
                                 double time, int level_step) {
    auto vnames = split_varnames(varnames_csv, mf.n_comp());
    amrex::Vector<std::string> amrex_vnames(vnames.begin(), vnames.end());
    amrex::WriteSingleLevelPlotfile(plotfilename, *mf.impl->mf, amrex_vnames,
                                    geom.impl->geom, static_cast<amrex::Real>(time), level_step);
}

void write_two_level_plotfile(const std::string& plotfilename,
                              const JlMultiFab& mf0, const JlMultiFab& mf1,
                              const std::string& varnames_csv,
                              const JlGeometry& geom0, const JlGeometry& geom1,
                              double time, int step,
                              int rx, int ry, int rz) {
    auto vnames = split_varnames(varnames_csv, mf0.n_comp());
    amrex::Vector<std::string> amrex_vnames(vnames.begin(), vnames.end());
    amrex::Vector<const amrex::MultiFab*> mfs{mf0.impl->mf.get(), mf1.impl->mf.get()};
    amrex::Vector<amrex::Geometry> geoms{geom0.impl->geom, geom1.impl->geom};
    amrex::Vector<int> steps{step, step};
    amrex::Vector<amrex::IntVect> rr{amrex::IntVect(rx, ry, rz)};
    amrex::WriteMultiLevelPlotfile(plotfilename, 2, mfs, amrex_vnames,
                                   geoms, static_cast<amrex::Real>(time), steps, rr);
}

void plotfile_stage_clear() {
    g_plotfile_stage.clear();
}

void plotfile_stage_push_level(const JlMultiFab& mf,
                               const JlGeometry& geom,
                               int step,
                               int rx, int ry, int rz) {
    g_plotfile_stage.mfs.push_back(mf.impl->mf.get());
    g_plotfile_stage.geoms.push_back(geom.impl->geom);
    g_plotfile_stage.steps.push_back(step);
    if (rx > 0 && ry > 0 && rz > 0) {
        g_plotfile_stage.ref_ratios.emplace_back(rx, ry, rz);
    }
}

void write_staged_multilevel_plotfile(const std::string& plotfilename,
                                      const std::string& varnames_csv,
                                      double time) {
    int nlevels = static_cast<int>(g_plotfile_stage.mfs.size());
    if (nlevels <= 0) return;
    int ncomp = g_plotfile_stage.mfs[0]->nComp();
    auto vnames = split_varnames(varnames_csv, ncomp);
    amrex::Vector<std::string> amrex_vnames(vnames.begin(), vnames.end());
    amrex::Vector<const amrex::MultiFab*> mfs(g_plotfile_stage.mfs.begin(),
                                              g_plotfile_stage.mfs.end());
    amrex::Vector<amrex::Geometry> geoms(g_plotfile_stage.geoms.begin(),
                                         g_plotfile_stage.geoms.end());
    amrex::Vector<int> steps(g_plotfile_stage.steps.begin(),
                             g_plotfile_stage.steps.end());
    amrex::Vector<amrex::IntVect> rr(g_plotfile_stage.ref_ratios.begin(),
                                     g_plotfile_stage.ref_ratios.end());
    g_plotfile_stage.clear();
    amrex::WriteMultiLevelPlotfile(plotfilename, nlevels, mfs, amrex_vnames,
                                   geoms, static_cast<amrex::Real>(time), steps, rr);
}

void write_single_level_plotfile_hdf5(const std::string& plotfilename,
                                      const JlMultiFab& mf,
                                      const std::string& varnames_csv,
                                      const JlGeometry& geom,
                                      double time, int level_step,
                                      const std::string& compression) {
#ifdef AMREX_USE_HDF5
    auto vnames = split_varnames(varnames_csv, mf.n_comp());
    amrex::Vector<std::string> amrex_vnames(vnames.begin(), vnames.end());
    amrex::WriteSingleLevelPlotfileHDF5(plotfilename, *mf.impl->mf, amrex_vnames,
                                        geom.impl->geom, static_cast<amrex::Real>(time),
                                        level_step, compression);
#else
    amrex::ignore_unused(plotfilename, mf, varnames_csv, geom, time, level_step, compression);
    amrex::Abort("AMReX was not built with HDF5 support (AMREX_USE_HDF5)");
#endif
}

void write_staged_multilevel_plotfile_hdf5(const std::string& plotfilename,
                                           const std::string& varnames_csv,
                                           double time,
                                           const std::string& compression) {
#ifdef AMREX_USE_HDF5
    int nlevels = static_cast<int>(g_plotfile_stage.mfs.size());
    if (nlevels <= 0) return;
    int ncomp = g_plotfile_stage.mfs[0]->nComp();
    auto vnames = split_varnames(varnames_csv, ncomp);
    amrex::Vector<std::string> amrex_vnames(vnames.begin(), vnames.end());
    amrex::Vector<const amrex::MultiFab*> mfs(g_plotfile_stage.mfs.begin(),
                                              g_plotfile_stage.mfs.end());
    amrex::Vector<amrex::Geometry> geoms(g_plotfile_stage.geoms.begin(),
                                         g_plotfile_stage.geoms.end());
    amrex::Vector<int> steps(g_plotfile_stage.steps.begin(),
                             g_plotfile_stage.steps.end());
    amrex::Vector<amrex::IntVect> rr(g_plotfile_stage.ref_ratios.begin(),
                                     g_plotfile_stage.ref_ratios.end());
    g_plotfile_stage.clear();
    amrex::WriteMultiLevelPlotfileHDF5(plotfilename, nlevels, mfs, amrex_vnames,
                                       geoms, static_cast<amrex::Real>(time), steps, rr, compression);
#else
    g_plotfile_stage.clear();
    amrex::ignore_unused(plotfilename, varnames_csv, time, compression);
    amrex::Abort("AMReX was not built with HDF5 support (AMREX_USE_HDF5)");
#endif
}

int64_t vismf_write(const JlMultiFab& mf, const std::string& name) {
    if (amrex::ParallelDescriptor::IOProcessor()) {
        std::string d = amrex::VisMF::DirName(name);
        if (!d.empty()) {
            amrex::UtilCreateDirectory(d, 0755);
        }
    }
    amrex::ParallelDescriptor::Barrier();
    return static_cast<int64_t>(amrex::VisMF::Write(*mf.impl->mf, name));
}

void vismf_read(JlMultiFab& mf, const std::string& name) {
    amrex::VisMF::Read(*mf.impl->mf, name);
}

bool vismf_exist(const std::string& name) {
    return amrex::VisMF::Exist(name);
}

} // namespace amrex_jl

// ============================================================================
// Direct C-ABI Fast Paths (Zero-Allocation Views, Thread-Local Pools, GPU, MPI)
// ============================================================================

namespace {

struct CIterHandle {
    void* ptr;
    void* slot;
};

struct CBoxBounds {
    int32_t lo0, lo1, lo2, hi0, hi1, hi2;
};

struct CBoxInfo {
    int32_t lo0, lo1, lo2, hi0, hi1, hi2;
    uint8_t nodal0, nodal1, nodal2, _pad;
};

struct CFabView {
    void* ptr;
    int32_t lo0, lo1, lo2, hi0, hi1, hi2, ncomp, _pad;
};

struct CFabBatchEntry {
    void* ptr;
    int32_t fab_lo0, fab_lo1, fab_lo2;
    int32_t fab_nx, fab_ny, fab_nz, ncomp;
    int32_t valid_lo0, valid_lo1, valid_lo2;
    int32_t valid_nx, valid_ny, valid_nz;
    int32_t gid, _pad;
};

struct CSoATileInfo {
    int64_t np;
    uint64_t* idcpu;
    void* px;
    void* py;
    void* pz;
    int32_t n_real;
    int32_t n_int;
};

static inline CBoxInfo box_to_cinfo(const amrex::Box& bx) {
    const auto lo = bx.smallEnd();
    const auto hi = bx.bigEnd();
    return CBoxInfo{
        lo[0], lo[1], lo[2], hi[0], hi[1], hi[2],
        static_cast<uint8_t>(bx.type(0) == amrex::IndexType::NODE),
        static_cast<uint8_t>(bx.type(1) == amrex::IndexType::NODE),
        static_cast<uint8_t>(bx.type(2) == amrex::IndexType::NODE),
        0
    };
}

struct MFIterSlot {
    alignas(amrex::MFIter) unsigned char storage[sizeof(amrex::MFIter)];
    bool in_use = false;
    amrex::MFIter* ptr() { return reinterpret_cast<amrex::MFIter*>(storage); }
};

struct ParIterSlot {
    alignas(PureSoAParIter) unsigned char storage[sizeof(PureSoAParIter)];
    bool in_use = false;
    PureSoAParIter* ptr() { return reinterpret_cast<PureSoAParIter*>(storage); }
};

thread_local std::vector<std::unique_ptr<MFIterSlot>> tl_mfiter_slots;
thread_local std::vector<std::unique_ptr<ParIterSlot>> tl_pariter_slots;

static MFIterSlot* alloc_mfiter_slot() {
    for (auto& s : tl_mfiter_slots) {
        if (!s->in_use) {
            s->in_use = true;
            return s.get();
        }
    }
    tl_mfiter_slots.push_back(std::make_unique<MFIterSlot>());
    MFIterSlot* s = tl_mfiter_slots.back().get();
    s->in_use = true;
    return s;
}

static ParIterSlot* alloc_pariter_slot() {
    for (auto& s : tl_pariter_slots) {
        if (!s->in_use) {
            s->in_use = true;
            return s.get();
        }
    }
    tl_pariter_slots.push_back(std::make_unique<ParIterSlot>());
    ParIterSlot* s = tl_pariter_slots.back().get();
    s->in_use = true;
    return s;
}

template <class MF, class CopyFn>
static void copy_fabarray_gpu_aware(MF& dst, const MF& src,
                                    int32_t scomp, int32_t dcomp, int32_t ncomp,
                                    int32_t nghost, bool to_host, bool sync,
                                    CopyFn&& host_copy_fn) {
    const amrex::IntVect common_ng = amrex::elemwiseMin(dst.nGrowVect(), src.nGrowVect());
    const amrex::IntVect ng_iv = (nghost < 0)
        ? common_ng
        : amrex::elemwiseMin(amrex::IntVect(nghost), common_ng);
#ifdef AMREX_USE_GPU
    if (dst.nGrowVect() == src.nGrowVect() && ng_iv == dst.nGrowVect()) {
        for (amrex::MFIter mfi(src, false); mfi.isValid(); ++mfi) {
            const auto& sfab = src[mfi];
            auto& dfab = dst[mfi];
            const std::size_t npts = static_cast<std::size_t>(sfab.box().numPts()) *
                                     static_cast<std::size_t>(ncomp);
            const auto* sptr = sfab.dataPtr(scomp);
            auto* dptr = dfab.dataPtr(dcomp);
            if (to_host) {
                amrex::Gpu::copyAsync(amrex::Gpu::deviceToHost, sptr, sptr + npts, dptr);
            } else {
                amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, sptr, sptr + npts, dptr);
            }
        }
    } else if (to_host) {
        MF tmp_dev(dst.boxArray(), dst.DistributionMap(), ncomp, ng_iv,
                   amrex::MFInfo().SetArena(amrex::The_Device_Arena()));
        host_copy_fn(tmp_dev, src, scomp, 0, ncomp, ng_iv);
        MF tmp_host(dst.boxArray(), dst.DistributionMap(), ncomp, ng_iv,
                    amrex::MFInfo().SetArena(amrex::The_Pinned_Arena()));
        for (amrex::MFIter mfi(tmp_dev, false); mfi.isValid(); ++mfi) {
            const auto& sfab = tmp_dev[mfi];
            auto& dfab = tmp_host[mfi];
            const std::size_t npts = static_cast<std::size_t>(sfab.box().numPts()) *
                                     static_cast<std::size_t>(ncomp);
            const auto* sptr = sfab.dataPtr(0);
            auto* dptr = dfab.dataPtr(0);
            amrex::Gpu::copyAsync(amrex::Gpu::deviceToHost, sptr, sptr + npts, dptr);
        }
        amrex::Gpu::streamSynchronize();
        {
            amrex::Gpu::LaunchSafeGuard lsg(false);
            host_copy_fn(dst, tmp_host, 0, dcomp, ncomp, ng_iv);
        }
        return;
    } else {
        MF tmp_host(dst.boxArray(), dst.DistributionMap(), ncomp, ng_iv,
                    amrex::MFInfo().SetArena(amrex::The_Pinned_Arena()));
        {
            amrex::Gpu::LaunchSafeGuard lsg(false);
            host_copy_fn(tmp_host, src, scomp, 0, ncomp, ng_iv);
        }
        MF tmp_dev(dst.boxArray(), dst.DistributionMap(), ncomp, ng_iv,
                   amrex::MFInfo().SetArena(amrex::The_Device_Arena()));
        for (amrex::MFIter mfi(tmp_host, false); mfi.isValid(); ++mfi) {
            const auto& sfab = tmp_host[mfi];
            auto& dfab = tmp_dev[mfi];
            const std::size_t npts = static_cast<std::size_t>(sfab.box().numPts()) *
                                     static_cast<std::size_t>(ncomp);
            const auto* sptr = sfab.dataPtr(0);
            auto* dptr = dfab.dataPtr(0);
            amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, sptr, sptr + npts, dptr);
        }
        amrex::Gpu::streamSynchronize();
        host_copy_fn(dst, tmp_dev, 0, dcomp, ncomp, ng_iv);
        amrex::Gpu::streamSynchronize();
        return;
    }
    if (sync) {
        amrex::Gpu::streamSynchronize();
    }
#else
    (void)to_host;
    (void)sync;
    host_copy_fn(dst, src, scomp, dcomp, ncomp, ng_iv);
#endif
}

} // anonymous namespace

extern "C" {

AMREX_JL_EXPORT uint8_t amrex_jl_is_gpu_build() {
#ifdef AMREX_USE_GPU
    return 1;
#else
    return 0;
#endif
}

AMREX_JL_EXPORT int32_t amrex_jl_real_sizeof() {
    return static_cast<int32_t>(sizeof(amrex::Real));
}

AMREX_JL_EXPORT int32_t amrex_jl_particle_real_sizeof() {
    return static_cast<int32_t>(sizeof(amrex::ParticleReal));
}

AMREX_JL_EXPORT int32_t amrex_jl_gpu_device_id() {
#ifdef AMREX_USE_GPU
    return static_cast<int32_t>(amrex::Gpu::Device::deviceId());
#else
    return -1;
#endif
}

AMREX_JL_EXPORT void amrex_jl_gpu_stream_sync() {
#ifdef AMREX_USE_GPU
    amrex::Gpu::streamSynchronize();
#endif
}

AMREX_JL_EXPORT void* amrex_jl_gpu_stream_ptr() {
#ifdef AMREX_USE_GPU
    return reinterpret_cast<void*>(amrex::Gpu::gpuStream());
#else
    return nullptr;
#endif
}

AMREX_JL_EXPORT void amrex_jl_set_external_gpu_stream(void* stream_ptr) {
#ifdef AMREX_USE_GPU
#if defined(AMREX_RELEASE_NUMBER) && (AMREX_RELEASE_NUMBER >= 260700)
    amrex::gpuStream_t st = reinterpret_cast<amrex::gpuStream_t>(stream_ptr);
    amrex::Gpu::setExternalGpuStream(st);
#else
    (void)stream_ptr;
#endif
#else
    (void)stream_ptr;
#endif
}

AMREX_JL_EXPORT void amrex_jl_reset_external_gpu_stream(uint8_t sync) {
#ifdef AMREX_USE_GPU
#if defined(AMREX_RELEASE_NUMBER) && (AMREX_RELEASE_NUMBER >= 260700)
    amrex::Gpu::resetExternalGpuStream(
        sync != 0 ? amrex::Gpu::ExternalStreamSync::Yes : amrex::Gpu::ExternalStreamSync::No);
#else
    if (sync != 0) {
        amrex::Gpu::streamSynchronize();
    }
#endif
#else
    (void)sync;
#endif
}

AMREX_JL_EXPORT void amrex_jl_arena_free_unused() {
    if (amrex::Initialized() && amrex::The_Arena()) {
        amrex::The_Arena()->freeUnused();
    }
}

AMREX_JL_EXPORT uint8_t amrex_jl_gpu_aware_mpi() {
#if defined(AMREX_USE_GPU) && defined(AMREX_USE_MPI)
    return amrex::ParallelDescriptor::UseGpuAwareMpi() ? 1 : 0;
#else
    return 0;
#endif
}

AMREX_JL_EXPORT uint8_t amrex_jl_is_device_accessible(const JlMultiFab* mf) {
#ifdef AMREX_USE_GPU
    return (mf && mf->impl && mf->impl->mf &&
            mf->impl->mf->arena() && mf->impl->mf->arena()->isDeviceAccessible()) ? 1 : 0;
#else
    (void)mf;
    return 0;
#endif
}

AMREX_JL_EXPORT uint8_t amrex_jl_is_device_accessible_imf(const JliMultiFab* imf) {
#ifdef AMREX_USE_GPU
    return (imf && imf->impl && imf->impl->imf &&
            imf->impl->imf->arena() && imf->impl->imf->arena()->isDeviceAccessible()) ? 1 : 0;
#else
    (void)imf;
    return 0;
#endif
}

AMREX_JL_EXPORT uint8_t amrex_jl_is_device_accessible_tb(const JlTagBoxArray* tb) {
#ifdef AMREX_USE_GPU
    return (tb && tb->impl && tb->impl->tags &&
            tb->impl->tags->arena() && tb->impl->tags->arena()->isDeviceAccessible()) ? 1 : 0;
#else
    (void)tb;
    return 0;
#endif
}

AMREX_JL_EXPORT uint8_t amrex_jl_is_device_accessible_tb_raw(const void* tb_raw) {
#ifdef AMREX_USE_GPU
    const auto* tb = static_cast<const amrex::TagBoxArray*>(tb_raw);
    return (tb && tb->arena() && tb->arena()->isDeviceAccessible()) ? 1 : 0;
#else
    (void)tb_raw;
    return 0;
#endif
}

AMREX_JL_EXPORT uint8_t amrex_jl_is_device_accessible_pc(const JlParticleContainer* pc) {
#ifdef AMREX_USE_GPU
    if (!pc || !pc->impl || !pc->impl->pc) return 0;
    const amrex::Arena* ar = pc->impl->pc->arena();
    if (!ar) {
        ar = amrex::The_Arena();
    }
    return (ar && ar->isDeviceAccessible()) ? 1 : 0;
#else
    (void)pc;
    return 0;
#endif
}

AMREX_JL_EXPORT uint8_t amrex_jl_is_host_accessible(const JlMultiFab* mf) {
#ifdef AMREX_USE_GPU
    return (mf && mf->impl && mf->impl->mf &&
            mf->impl->mf->arena() && mf->impl->mf->arena()->isHostAccessible()) ? 1 : 0;
#else
    (void)mf;
    return 1;
#endif
}

AMREX_JL_EXPORT uint8_t amrex_jl_is_host_accessible_imf(const JliMultiFab* imf) {
#ifdef AMREX_USE_GPU
    return (imf && imf->impl && imf->impl->imf &&
            imf->impl->imf->arena() && imf->impl->imf->arena()->isHostAccessible()) ? 1 : 0;
#else
    (void)imf;
    return 1;
#endif
}

AMREX_JL_EXPORT uint8_t amrex_jl_is_host_accessible_tb(const JlTagBoxArray* tb) {
#ifdef AMREX_USE_GPU
    return (tb && tb->impl && tb->impl->tags &&
            tb->impl->tags->arena() && tb->impl->tags->arena()->isHostAccessible()) ? 1 : 0;
#else
    (void)tb;
    return 1;
#endif
}

AMREX_JL_EXPORT uint8_t amrex_jl_is_host_accessible_tb_raw(const void* tb_raw) {
#ifdef AMREX_USE_GPU
    const auto* tb = static_cast<const amrex::TagBoxArray*>(tb_raw);
    return (tb && tb->arena() && tb->arena()->isHostAccessible()) ? 1 : 0;
#else
    (void)tb_raw;
    return 1;
#endif
}

AMREX_JL_EXPORT uint8_t amrex_jl_is_host_accessible_pc(const JlParticleContainer* pc) {
#ifdef AMREX_USE_GPU
    if (!pc || !pc->impl || !pc->impl->pc) return 0;
    const amrex::Arena* ar = pc->impl->pc->arena();
    if (!ar) {
        ar = amrex::The_Arena();
    }
    return (ar && ar->isHostAccessible()) ? 1 : 0;
#else
    (void)pc;
    return 1;
#endif
}

AMREX_JL_EXPORT void amrex_jl_copy_mf_d2h(
    JlMultiFab* h_dst, const JlMultiFab* d_src,
    int32_t scomp, int32_t dcomp, int32_t ncomp, int32_t nghost, uint8_t sync) {
    copy_fabarray_gpu_aware(
        *h_dst->impl->mf, *d_src->impl->mf, scomp, dcomp, ncomp, nghost, true, sync != 0,
        [](amrex::MultiFab& d, const amrex::MultiFab& s, int32_t sc, int32_t dc, int32_t nc, const amrex::IntVect& ng_iv) {
            amrex::MultiFab::Copy(d, s, sc, dc, nc, ng_iv);
        });
}

AMREX_JL_EXPORT void amrex_jl_copy_mf_h2d(
    JlMultiFab* d_dst, const JlMultiFab* h_src,
    int32_t scomp, int32_t dcomp, int32_t ncomp, int32_t nghost, uint8_t sync) {
    copy_fabarray_gpu_aware(
        *d_dst->impl->mf, *h_src->impl->mf, scomp, dcomp, ncomp, nghost, false, sync != 0,
        [](amrex::MultiFab& d, const amrex::MultiFab& s, int32_t sc, int32_t dc, int32_t nc, const amrex::IntVect& ng_iv) {
            amrex::MultiFab::Copy(d, s, sc, dc, nc, ng_iv);
        });
}

AMREX_JL_EXPORT void amrex_jl_copy_imf_d2h(
    JliMultiFab* h_dst, const JliMultiFab* d_src,
    int32_t scomp, int32_t dcomp, int32_t ncomp, int32_t nghost, uint8_t sync) {
    copy_fabarray_gpu_aware(
        *h_dst->impl->imf, *d_src->impl->imf, scomp, dcomp, ncomp, nghost, true, sync != 0,
        [](amrex::iMultiFab& d, const amrex::iMultiFab& s, int32_t sc, int32_t dc, int32_t nc, const amrex::IntVect& ng_iv) {
            amrex::iMultiFab::Copy(d, s, sc, dc, nc, ng_iv);
        });
}

AMREX_JL_EXPORT void amrex_jl_copy_imf_h2d(
    JliMultiFab* d_dst, const JliMultiFab* h_src,
    int32_t scomp, int32_t dcomp, int32_t ncomp, int32_t nghost, uint8_t sync) {
    copy_fabarray_gpu_aware(
        *d_dst->impl->imf, *h_src->impl->imf, scomp, dcomp, ncomp, nghost, false, sync != 0,
        [](amrex::iMultiFab& d, const amrex::iMultiFab& s, int32_t sc, int32_t dc, int32_t nc, const amrex::IntVect& ng_iv) {
            amrex::iMultiFab::Copy(d, s, sc, dc, nc, ng_iv);
        });
}

AMREX_JL_EXPORT int32_t amrex_jl_mf_batch_fill(
    JlMultiFab* mf, CFabBatchEntry* out, int32_t max_entries) {
    int32_t count = 0;
    const int32_t nc = mf->n_comp();
    for (amrex::MFIter mfi(*mf->impl->mf, false); mfi.isValid(); ++mfi) {
        if (count < max_entries && out != nullptr) {
            auto& fab = (*mf->impl->mf)[mfi];
            const auto& fbx = fab.box();
            const auto& vbx = mfi.validbox();
            const auto flo = fbx.smallEnd();
            const auto vlo = vbx.smallEnd();
            out[count] = CFabBatchEntry{
                static_cast<void*>(fab.dataPtr()),
                flo[0], flo[1], flo[2],
                fbx.length(0), fbx.length(1), fbx.length(2), nc,
                vlo[0], vlo[1], vlo[2],
                vbx.length(0), vbx.length(1), vbx.length(2),
                static_cast<int32_t>(mfi.index()), 0
            };
        }
        ++count;
    }
    return count;
}

AMREX_JL_EXPORT int32_t amrex_jl_imf_batch_fill(
    JliMultiFab* imf, CFabBatchEntry* out, int32_t max_entries) {
    int32_t count = 0;
    const int32_t nc = imf->n_comp();
    for (amrex::MFIter mfi(*imf->impl->imf, false); mfi.isValid(); ++mfi) {
        if (count < max_entries && out != nullptr) {
            auto& fab = (*imf->impl->imf)[mfi];
            const auto& fbx = fab.box();
            const auto& vbx = mfi.validbox();
            const auto flo = fbx.smallEnd();
            const auto vlo = vbx.smallEnd();
            out[count] = CFabBatchEntry{
                static_cast<void*>(fab.dataPtr()),
                flo[0], flo[1], flo[2],
                fbx.length(0), fbx.length(1), fbx.length(2), nc,
                vlo[0], vlo[1], vlo[2],
                vbx.length(0), vbx.length(1), vbx.length(2),
                static_cast<int32_t>(mfi.index()), 0
            };
        }
        ++count;
    }
    return count;
}

AMREX_JL_EXPORT int64_t amrex_jl_densebins_num_bins(const JlDenseBins* db) {
    return db ? db->num_bins() : 0;
}

AMREX_JL_EXPORT int64_t amrex_jl_densebins_num_items(const JlDenseBins* db) {
    return db ? db->num_items() : 0;
}

AMREX_JL_EXPORT const int32_t* amrex_jl_densebins_offsets_ptr(const JlDenseBins* db) {
    return (db && db->impl) ? db->impl->bins.offsetsPtr() : nullptr;
}

AMREX_JL_EXPORT const int32_t* amrex_jl_densebins_perm_ptr(const JlDenseBins* db) {
    return (db && db->impl) ? db->impl->bins.permutationPtr() : nullptr;
}

AMREX_JL_EXPORT uint8_t amrex_jl_densebins_is_device(const JlDenseBins* db) {
#ifdef AMREX_USE_GPU
    (void)db;
    return 1;
#else
    (void)db;
    return 0;
#endif
}

AMREX_JL_EXPORT uint8_t amrex_jl_densebins_is_host(const JlDenseBins* db) {
#ifdef AMREX_USE_GPU
    (void)db;
    return 0;
#else
    (void)db;
    return 1;
#endif
}

AMREX_JL_EXPORT CBoxBounds amrex_jl_box_bounds(const JlBox* bx) {
    const auto lo = bx->impl->box.smallEnd();
    const auto hi = bx->impl->box.bigEnd();
    return CBoxBounds{lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]};
}

AMREX_JL_EXPORT void* amrex_jl_jlmfi_raw(const JlMFIter* jlmfi) {
    return (jlmfi && jlmfi->impl) ? static_cast<void*>(jlmfi->impl->mfi.get()) : nullptr;
}

AMREX_JL_EXPORT CIterHandle amrex_jl_mfiter_acquire_mf(const JlMultiFab* mf, uint8_t tiling) {
    MFIterSlot* s = alloc_mfiter_slot();
    const bool do_tile = effective_tiling(*mf->impl->mf, tiling != 0);
    new (s->storage) amrex::MFIter(*mf->impl->mf, do_tile);
    return CIterHandle{static_cast<void*>(s->ptr()), static_cast<void*>(s)};
}

AMREX_JL_EXPORT CIterHandle amrex_jl_mfiter_acquire_imf(const JliMultiFab* imf, uint8_t tiling) {
    MFIterSlot* s = alloc_mfiter_slot();
    const bool do_tile = effective_tiling(*imf->impl->imf, tiling != 0);
    new (s->storage) amrex::MFIter(*imf->impl->imf, do_tile);
    return CIterHandle{static_cast<void*>(s->ptr()), static_cast<void*>(s)};
}

AMREX_JL_EXPORT CIterHandle amrex_jl_mfiter_acquire_tb(const JlTagBoxArray* tb, uint8_t tiling) {
    MFIterSlot* s = alloc_mfiter_slot();
    const bool do_tile = effective_tiling(*tb->impl->tags, tiling != 0);
    new (s->storage) amrex::MFIter(*tb->impl->tags, do_tile);
    return CIterHandle{static_cast<void*>(s->ptr()), static_cast<void*>(s)};
}

AMREX_JL_EXPORT CIterHandle amrex_jl_mfiter_acquire_tb_raw(const amrex::TagBoxArray* tb, uint8_t tiling) {
    MFIterSlot* s = alloc_mfiter_slot();
    const bool do_tile = effective_tiling(*tb, tiling != 0);
    new (s->storage) amrex::MFIter(*tb, do_tile);
    return CIterHandle{static_cast<void*>(s->ptr()), static_cast<void*>(s)};
}

AMREX_JL_EXPORT void amrex_jl_mfiter_release(void* slot_ptr) {
    if (!slot_ptr) return;
    MFIterSlot* s = static_cast<MFIterSlot*>(slot_ptr);
    if (s->in_use) {
        if (amrex::Initialized()) {
            s->ptr()->~MFIter();
        }
        s->in_use = false;
    }
}

AMREX_JL_EXPORT uint8_t amrex_jl_mfiter_is_valid(const amrex::MFIter* mfi) {
    return (mfi && mfi->isValid()) ? 1 : 0;
}

AMREX_JL_EXPORT void amrex_jl_mfiter_next(amrex::MFIter* mfi) {
    ++(*mfi);
}

AMREX_JL_EXPORT int32_t amrex_jl_mfiter_index(const amrex::MFIter* mfi) {
    return static_cast<int32_t>(mfi->index());
}

AMREX_JL_EXPORT int32_t amrex_jl_mfiter_local_tile_index(const amrex::MFIter* mfi) {
    return static_cast<int32_t>(mfi->LocalTileIndex());
}

AMREX_JL_EXPORT CBoxInfo amrex_jl_mfiter_valid_box(const amrex::MFIter* mfi) {
    return box_to_cinfo(mfi->validbox());
}

AMREX_JL_EXPORT CBoxInfo amrex_jl_mfiter_tile_box(const amrex::MFIter* mfi) {
    return box_to_cinfo(mfi->tilebox());
}

AMREX_JL_EXPORT CBoxInfo amrex_jl_mfiter_fab_box(const amrex::MFIter* mfi) {
    return box_to_cinfo(mfi->fabbox());
}

AMREX_JL_EXPORT CFabView amrex_jl_fab_view(JlMultiFab* mf, const amrex::MFIter* mfi) {
    auto& fab = (*mf->impl->mf)[*mfi];
    const auto& bx = fab.box();
    const auto lo = bx.smallEnd();
    const auto hi = bx.bigEnd();
    return CFabView{
        static_cast<void*>(fab.dataPtr()),
        lo[0], lo[1], lo[2], hi[0], hi[1], hi[2], mf->n_comp(), 0
    };
}

AMREX_JL_EXPORT CFabView amrex_jl_ifab_view(JliMultiFab* imf, const amrex::MFIter* mfi) {
    auto& fab = (*imf->impl->imf)[*mfi];
    const auto& bx = fab.box();
    const auto lo = bx.smallEnd();
    const auto hi = bx.bigEnd();
    return CFabView{
        static_cast<void*>(fab.dataPtr()),
        lo[0], lo[1], lo[2], hi[0], hi[1], hi[2], imf->n_comp(), 0
    };
}

AMREX_JL_EXPORT CFabView amrex_jl_tfab_view(JlTagBoxArray* tb, const amrex::MFIter* mfi) {
    auto& fab = (*tb->impl->tags)[*mfi];
    const auto& bx = fab.box();
    const auto lo = bx.smallEnd();
    const auto hi = bx.bigEnd();
    return CFabView{
        static_cast<void*>(fab.dataPtr()),
        lo[0], lo[1], lo[2], hi[0], hi[1], hi[2], 1, 0
    };
}

AMREX_JL_EXPORT CFabView amrex_jl_tfab_view_raw(amrex::TagBoxArray* tb, const amrex::MFIter* mfi) {
    auto& fab = (*tb)[*mfi];
    const auto& bx = fab.box();
    const auto lo = bx.smallEnd();
    const auto hi = bx.bigEnd();
    return CFabView{
        static_cast<void*>(fab.dataPtr()),
        lo[0], lo[1], lo[2], hi[0], hi[1], hi[2], 1, 0
    };
}

AMREX_JL_EXPORT CFabView amrex_jl_fab_view_by_gid(JlMultiFab* mf, int32_t gid) {
    auto& fab = (*mf->impl->mf)[static_cast<int>(gid)];
    const auto& bx = fab.box();
    const auto lo = bx.smallEnd();
    const auto hi = bx.bigEnd();
    return CFabView{
        static_cast<void*>(fab.dataPtr()),
        lo[0], lo[1], lo[2], hi[0], hi[1], hi[2], mf->n_comp(), 0
    };
}

AMREX_JL_EXPORT CFabView amrex_jl_ifab_view_by_gid(JliMultiFab* imf, int32_t gid) {
    auto& fab = (*imf->impl->imf)[static_cast<int>(gid)];
    const auto& bx = fab.box();
    const auto lo = bx.smallEnd();
    const auto hi = bx.bigEnd();
    return CFabView{
        static_cast<void*>(fab.dataPtr()),
        lo[0], lo[1], lo[2], hi[0], hi[1], hi[2], imf->n_comp(), 0
    };
}

AMREX_JL_EXPORT uint8_t amrex_jl_yafr_crse_has_work(const JlYAFluxRegister* fr, const amrex::MFIter* mfi) {
    return fr->impl->fr->CrseHasWork(*mfi) ? 1 : 0;
}

AMREX_JL_EXPORT uint8_t amrex_jl_yafr_fine_has_work(const JlYAFluxRegister* fr, const amrex::MFIter* mfi) {
    return fr->impl->fr->FineHasWork(*mfi) ? 1 : 0;
}

AMREX_JL_EXPORT void amrex_jl_yafr_crse_add(
    JlYAFluxRegister* fr, const amrex::MFIter* mfi,
    const JlMultiFab* fx, const JlMultiFab* fy, const JlMultiFab* fz,
    double dx, double dy, double dz, double dt,
    int32_t srccomp, int32_t destcomp, int32_t numcomp) {
    std::array<amrex::FArrayBox const*, AMREX_SPACEDIM> flux{
        &((*fx->impl->mf)[*mfi]), &((*fy->impl->mf)[*mfi]), &((*fz->impl->mf)[*mfi])
    };
    amrex::Real dx_arr[AMREX_SPACEDIM] = {
        static_cast<amrex::Real>(dx),
        static_cast<amrex::Real>(dy),
        static_cast<amrex::Real>(dz)
    };
#ifdef AMREX_USE_GPU
    fr->impl->fr->CrseAdd(*mfi, flux, dx_arr, static_cast<amrex::Real>(dt),
                          srccomp, destcomp, numcomp, amrex::RunOn::Gpu);
#else
    fr->impl->fr->CrseAdd(*mfi, flux, dx_arr, static_cast<amrex::Real>(dt),
                          srccomp, destcomp, numcomp, amrex::RunOn::Host);
#endif
}

AMREX_JL_EXPORT void amrex_jl_yafr_fine_add(
    JlYAFluxRegister* fr, const amrex::MFIter* mfi,
    const JlMultiFab* fx, const JlMultiFab* fy, const JlMultiFab* fz,
    double dx, double dy, double dz, double dt,
    int32_t srccomp, int32_t destcomp, int32_t numcomp) {
    std::array<amrex::FArrayBox const*, AMREX_SPACEDIM> flux{
        &((*fx->impl->mf)[*mfi]), &((*fy->impl->mf)[*mfi]), &((*fz->impl->mf)[*mfi])
    };
    amrex::Real dx_arr[AMREX_SPACEDIM] = {
        static_cast<amrex::Real>(dx),
        static_cast<amrex::Real>(dy),
        static_cast<amrex::Real>(dz)
    };
#ifdef AMREX_USE_GPU
    fr->impl->fr->FineAdd(*mfi, flux, dx_arr, static_cast<amrex::Real>(dt),
                          srccomp, destcomp, numcomp, amrex::RunOn::Gpu);
#else
    fr->impl->fr->FineAdd(*mfi, flux, dx_arr, static_cast<amrex::Real>(dt),
                          srccomp, destcomp, numcomp, amrex::RunOn::Host);
#endif
}

AMREX_JL_EXPORT void amrex_jl_efr_crse_add(
    JlEdgeFluxRegister* efr, const amrex::MFIter* mfi,
    const JlMultiFab* ex, const JlMultiFab* ey, const JlMultiFab* ez,
    double dt_crse) {
    amrex::Array<amrex::FArrayBox const*, AMREX_SPACEDIM> E_crse{
        &((*ex->impl->mf)[*mfi]), &((*ey->impl->mf)[*mfi]), &((*ez->impl->mf)[*mfi])
    };
    efr->impl->efr->CrseAdd(*mfi, E_crse, static_cast<amrex::Real>(dt_crse));
}

AMREX_JL_EXPORT void amrex_jl_efr_fine_add(
    JlEdgeFluxRegister* efr, const amrex::MFIter* mfi,
    const JlMultiFab* ex, const JlMultiFab* ey, const JlMultiFab* ez,
    double dt_fine) {
    amrex::Array<amrex::FArrayBox const*, AMREX_SPACEDIM> E_fine{
        &((*ex->impl->mf)[*mfi]), &((*ey->impl->mf)[*mfi]), &((*ez->impl->mf)[*mfi])
    };
    efr->impl->efr->FineAdd(*mfi, E_fine, static_cast<amrex::Real>(dt_fine));
}

AMREX_JL_EXPORT void* amrex_jl_jlpti_raw(const JlParIter* jlpti) {
    return (jlpti && jlpti->impl) ? static_cast<void*>(jlpti->impl->pti.get()) : nullptr;
}

AMREX_JL_EXPORT CIterHandle amrex_jl_pariter_acquire(JlParticleContainer* pc, int32_t lev) {
    ParIterSlot* s = alloc_pariter_slot();
    new (s->storage) PureSoAParIter(*pc->impl->pc, lev);
    return CIterHandle{static_cast<void*>(s->ptr()), static_cast<void*>(s)};
}

AMREX_JL_EXPORT void amrex_jl_pariter_release(void* slot_ptr) {
    if (!slot_ptr) return;
    ParIterSlot* s = static_cast<ParIterSlot*>(slot_ptr);
    if (s->in_use) {
        if (amrex::Initialized()) {
            s->ptr()->~PureSoAParIter();
        }
        s->in_use = false;
    }
}

AMREX_JL_EXPORT uint8_t amrex_jl_pariter_is_valid(const PureSoAParIter* pti) {
    return (pti && pti->isValid()) ? 1 : 0;
}

AMREX_JL_EXPORT void amrex_jl_pariter_next(PureSoAParIter* pti) {
    ++(*pti);
}

AMREX_JL_EXPORT int32_t amrex_jl_pariter_index(const PureSoAParIter* pti) {
    return static_cast<int32_t>(pti->index());
}

AMREX_JL_EXPORT int32_t amrex_jl_pariter_local_tile_index(const PureSoAParIter* pti) {
    return static_cast<int32_t>(pti->LocalTileIndex());
}

AMREX_JL_EXPORT int64_t amrex_jl_pariter_num_particles(const PureSoAParIter* pti) {
    return static_cast<int64_t>(pti->numParticles());
}

AMREX_JL_EXPORT CBoxInfo amrex_jl_pariter_valid_box(const PureSoAParIter* pti) {
    return box_to_cinfo(pti->validbox());
}

AMREX_JL_EXPORT CBoxInfo amrex_jl_pariter_tile_box(const PureSoAParIter* pti) {
    return box_to_cinfo(pti->tilebox());
}

AMREX_JL_EXPORT void amrex_jl_pariter_resize_tile(PureSoAParIter* pti, int64_t new_size) {
    pti->GetParticleTile().resize(new_size);
}

AMREX_JL_EXPORT uint64_t* amrex_jl_pariter_idcpu_ptr(PureSoAParIter* pti) {
    return pti->GetStructOfArrays().GetIdCPUData().dataPtr();
}

AMREX_JL_EXPORT void* amrex_jl_pariter_pos_ptr(PureSoAParIter* pti, int32_t dir) {
    return static_cast<void*>(pti->GetStructOfArrays().GetRealData(dir).dataPtr());
}

AMREX_JL_EXPORT void* amrex_jl_pariter_real_ptr(PureSoAParIter* pti, int32_t comp) {
    return static_cast<void*>(pti->GetStructOfArrays().GetRealData(AMREX_SPACEDIM + comp).dataPtr());
}

AMREX_JL_EXPORT int32_t* amrex_jl_pariter_int_ptr(PureSoAParIter* pti, int32_t comp) {
    return pti->GetStructOfArrays().GetIntData(comp).dataPtr();
}

AMREX_JL_EXPORT CSoATileInfo amrex_jl_pariter_soa_info(
    PureSoAParIter* pti,
    void** real_ptrs, int32_t max_real,
    int32_t** int_ptrs, int32_t max_int) {
    auto& soa = pti->GetStructOfArrays();
    int32_t nr = std::max(0, soa.NumRealComps() - AMREX_SPACEDIM);
    int32_t ni = std::max(0, soa.NumIntComps());
    int32_t nr_copy = std::min(nr, max_real);
    int32_t ni_copy = std::min(ni, max_int);
    for (int32_t c = 0; c < nr_copy; ++c) {
        real_ptrs[c] = static_cast<void*>(soa.GetRealData(AMREX_SPACEDIM + c).dataPtr());
    }
    for (int32_t c = 0; c < ni_copy; ++c) {
        int_ptrs[c] = soa.GetIntData(c).dataPtr();
    }
    return CSoATileInfo{
        static_cast<int64_t>(pti->numParticles()),
        soa.GetIdCPUData().dataPtr(),
        static_cast<void*>(soa.GetRealData(0).dataPtr()),
        static_cast<void*>(soa.GetRealData(1).dataPtr()),
        static_cast<void*>(soa.GetRealData(2).dataPtr()),
        nr,
        ni
    };
}

AMREX_JL_EXPORT CSoATileInfo amrex_jl_tile_soa_info(
    JlParticleContainer* pc, int32_t lev, int32_t gid, int32_t tid,
    void** real_ptrs, int32_t max_real,
    int32_t** int_ptrs, int32_t max_int) {
    auto& ptile = pc->impl->pc->DefineAndReturnParticleTile(lev, gid, tid);
    auto& soa = ptile.GetStructOfArrays();
    int32_t nr = std::max(0, pc->impl->num_runtime_real);
    int32_t ni = std::max(0, pc->impl->num_runtime_int);
    int32_t nr_copy = std::min(nr, max_real);
    int32_t ni_copy = std::min(ni, max_int);
    for (int32_t c = 0; c < nr_copy; ++c) {
        real_ptrs[c] = static_cast<void*>(soa.GetRealData(AMREX_SPACEDIM + c).dataPtr());
    }
    for (int32_t c = 0; c < ni_copy; ++c) {
        int_ptrs[c] = soa.GetIntData(c).dataPtr();
    }
    return CSoATileInfo{
        static_cast<int64_t>(ptile.numParticles()),
        soa.GetIdCPUData().dataPtr(),
        static_cast<void*>(soa.GetRealData(0).dataPtr()),
        static_cast<void*>(soa.GetRealData(1).dataPtr()),
        static_cast<void*>(soa.GetRealData(2).dataPtr()),
        nr,
        ni
    };
}

AMREX_JL_EXPORT int64_t amrex_jl_tile_num_particles(JlParticleContainer* pc, int32_t lev, int32_t gid, int32_t tid) {
    return static_cast<int64_t>(pc->impl->pc->DefineAndReturnParticleTile(lev, gid, tid).numParticles());
}

AMREX_JL_EXPORT uint64_t* amrex_jl_tile_idcpu_ptr(JlParticleContainer* pc, int32_t lev, int32_t gid, int32_t tid) {
    return pc->impl->pc->DefineAndReturnParticleTile(lev, gid, tid).GetStructOfArrays().GetIdCPUData().dataPtr();
}

AMREX_JL_EXPORT void* amrex_jl_tile_pos_ptr(JlParticleContainer* pc, int32_t lev, int32_t gid, int32_t tid, int32_t dir) {
    return static_cast<void*>(
        pc->impl->pc->DefineAndReturnParticleTile(lev, gid, tid).GetStructOfArrays().GetRealData(dir).dataPtr());
}

AMREX_JL_EXPORT void* amrex_jl_tile_real_ptr(JlParticleContainer* pc, int32_t lev, int32_t gid, int32_t tid, int32_t comp) {
    return static_cast<void*>(
        pc->impl->pc->DefineAndReturnParticleTile(lev, gid, tid).GetStructOfArrays().GetRealData(AMREX_SPACEDIM + comp).dataPtr());
}

AMREX_JL_EXPORT int32_t* amrex_jl_tile_int_ptr(JlParticleContainer* pc, int32_t lev, int32_t gid, int32_t tid, int32_t comp) {
    return pc->impl->pc->DefineAndReturnParticleTile(lev, gid, tid).GetStructOfArrays().GetIntData(comp).dataPtr();
}

AMREX_JL_EXPORT int32_t amrex_jl_mpi_request_sizeof() {
#ifdef AMREX_USE_MPI
    return static_cast<int32_t>(sizeof(MPI_Request));
#else
    return static_cast<int32_t>(sizeof(uint64_t));
#endif
}

AMREX_JL_EXPORT void amrex_jl_mpi_irecv_bytes(
    void* buf, int64_t nbytes, int32_t src_rank, int32_t tag,
    void* req_buf, int32_t req_idx_0based) {
#ifdef AMREX_USE_MPI
    if (nbytes < 0 || nbytes > static_cast<int64_t>(INT_MAX)) {
        amrex::Abort("amrex_jl_mpi_irecv_bytes: nbytes out of 32-bit MPI count range");
    }
    int src = (src_rank < 0) ? MPI_ANY_SOURCE : static_cast<int>(src_rank);
    MPI_Request* reqs = static_cast<MPI_Request*>(req_buf);
    MPI_Irecv(buf, static_cast<int>(nbytes), MPI_BYTE, src, static_cast<int>(tag),
              amrex::ParallelDescriptor::Communicator(), &reqs[req_idx_0based]);
#else
    (void)buf; (void)nbytes; (void)src_rank; (void)tag; (void)req_buf; (void)req_idx_0based;
#endif
}

AMREX_JL_EXPORT void amrex_jl_mpi_isend_bytes(
    const void* buf, int64_t nbytes, int32_t dst_rank, int32_t tag,
    void* req_buf, int32_t req_idx_0based) {
#ifdef AMREX_USE_MPI
    if (nbytes < 0 || nbytes > static_cast<int64_t>(INT_MAX)) {
        amrex::Abort("amrex_jl_mpi_isend_bytes: nbytes out of 32-bit MPI count range");
    }
    MPI_Request* reqs = static_cast<MPI_Request*>(req_buf);
    MPI_Isend(buf, static_cast<int>(nbytes), MPI_BYTE, static_cast<int>(dst_rank),
              static_cast<int>(tag), amrex::ParallelDescriptor::Communicator(),
              &reqs[req_idx_0based]);
#else
    (void)buf; (void)nbytes; (void)dst_rank; (void)tag; (void)req_buf; (void)req_idx_0based;
#endif
}

AMREX_JL_EXPORT void amrex_jl_mpi_waitall(int32_t count, void* req_buf) {
#ifdef AMREX_USE_MPI
    if (count > 0) {
        MPI_Waitall(static_cast<int>(count), static_cast<MPI_Request*>(req_buf), MPI_STATUSES_IGNORE);
    }
#else
    (void)count; (void)req_buf;
#endif
}

AMREX_JL_EXPORT void amrex_jl_mpi_allgather_bytes(
    const void* sendbuf, void* recvbuf, int64_t nbytes_per_rank) {
#ifdef AMREX_USE_MPI
    if (nbytes_per_rank < 0 || nbytes_per_rank > static_cast<int64_t>(INT_MAX)) {
        amrex::Abort("amrex_jl_mpi_allgather_bytes: nbytes_per_rank out of 32-bit MPI count range");
    }
    MPI_Allgather(sendbuf, static_cast<int>(nbytes_per_rank), MPI_BYTE,
                  recvbuf, static_cast<int>(nbytes_per_rank), MPI_BYTE,
                  amrex::ParallelDescriptor::Communicator());
#else
    if (nbytes_per_rank > 0) {
        std::memcpy(recvbuf, sendbuf, static_cast<std::size_t>(nbytes_per_rank));
    }
#endif
}

AMREX_JL_EXPORT void amrex_jl_set_omp_num_threads(int32_t n) {
#ifdef _OPENMP
    if (n > 0) {
        omp_set_num_threads(static_cast<int>(n));
    }
#else
    (void)n;
#endif
}

} // extern "C"
