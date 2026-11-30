#ifndef AMREX_JL_CORE_HPP_
#define AMREX_JL_CORE_HPP_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#if defined(_WIN32)
#define AMREX_JL_EXPORT __declspec(dllexport)
#else
#define AMREX_JL_EXPORT __attribute__((visibility("default")))
#endif

// Forward declarations for C-ABI opaque AMReX handles
struct JlBox;
struct JlRealBox;
struct JlGeometry;
struct JlBoxArray;
struct JlDistributionMapping;
struct JlMultiFab;
struct JliMultiFab;
struct JlTagBoxArray;
struct JlBCRec;
struct JlMFIter;
struct JlAmrCore;
struct JlParticleContainer;
struct JlParIter;
struct JlYAFluxRegister;
struct JlEdgeFluxRegister;
struct JlLPInfo;
struct JlMLPoisson;
struct JlMLABecLaplacian;
struct JlMLNodeLaplacian;
struct JlMLMG;
struct JlDenseBins;

// ============================================================================
// PIMPL Wrapper Declarations (ZERO <AMReX*.H> and ZERO <jlcxx/...> includes)
// ============================================================================

struct JlBox {
    struct Impl;
    std::unique_ptr<Impl> impl;

    JlBox();
    JlBox(const JlBox& other);
    JlBox& operator=(const JlBox& other);
    JlBox(JlBox&& other) noexcept;
    JlBox& operator=(JlBox&& other) noexcept;
    ~JlBox();

    JlBox(int lox, int loy, int loz, int hix, int hiy, int hiz);
    JlBox(int lox, int loy, int loz, int hix, int hiy, int hiz,
          int tx, int ty, int tz);

    int lo(int dir) const;
    int hi(int dir) const;
    int length(int dir) const;
    bool is_nodal(int dir) const;
    int64_t num_pts() const;
    bool is_empty() const;
    bool contains(int i, int j, int k) const;
    JlBox surrounding_nodes() const;
    JlBox surrounding_nodes_dir(int dir) const;
    JlBox enclosed_cells() const;
    JlBox enclosed_cells_dir(int dir) const;
    JlBox grow(int n) const;
    JlBox grow_aniso(int nx, int ny, int nz) const;
    JlBox coarsen(int rx, int ry, int rz) const;
    JlBox refine(int rx, int ry, int rz) const;
    JlBox shift(int sx, int sy, int sz) const;
    bool intersects(const JlBox& other) const;
    JlBox intersect(const JlBox& other) const;
    void fill_bounds(int32_t* out6) const;
};

struct JlRealBox {
    struct Impl;
    std::unique_ptr<Impl> impl;

    JlRealBox();
    JlRealBox(const JlRealBox& other);
    JlRealBox& operator=(const JlRealBox& other);
    JlRealBox(JlRealBox&& other) noexcept;
    JlRealBox& operator=(JlRealBox&& other) noexcept;
    ~JlRealBox();

    JlRealBox(double xlo, double ylo, double zlo, double xhi, double yhi, double zhi);

    double lo(int dir) const;
    double hi(int dir) const;
    double length(int dir) const;
    bool contains(double x, double y, double z) const;
};

struct JlGeometry {
    struct Impl;
    std::unique_ptr<Impl> impl;

    JlGeometry();
    JlGeometry(const JlGeometry& other);
    JlGeometry& operator=(const JlGeometry& other);
    JlGeometry(JlGeometry&& other) noexcept;
    JlGeometry& operator=(JlGeometry&& other) noexcept;
    ~JlGeometry();

    JlGeometry(const JlBox& dom, const JlRealBox& rb, int coord,
               bool px, bool py, bool pz);

    double cell_size(int dir) const;
    double inv_cell_size(int dir) const;
    double prob_lo(int dir) const;
    double prob_hi(int dir) const;
    JlBox domain() const;
    JlRealBox prob_domain() const;
    bool is_periodic(int dir) const;
};

struct JlBoxArray {
    struct Impl;
    std::unique_ptr<Impl> impl;

    JlBoxArray();
    JlBoxArray(const JlBoxArray& other);
    JlBoxArray& operator=(const JlBoxArray& other);
    JlBoxArray(JlBoxArray&& other) noexcept;
    JlBoxArray& operator=(JlBoxArray&& other) noexcept;
    ~JlBoxArray();

    explicit JlBoxArray(const JlBox& bx);

    void max_size(int mx, int my, int mz);
    JlBoxArray convert_to_nodal(int nx, int ny, int nz) const;
    JlBoxArray coarsen(int rx, int ry, int rz) const;
    JlBoxArray refine(int rx, int ry, int rz) const;
    JlBoxArray grow(int nx, int ny, int nz) const;
    bool coarsenable(int rx, int ry, int rz) const;
    int64_t num_pts() const;
    bool intersects_box(const JlBox& bx) const;
    int64_t size() const;
    bool empty() const;
    JlBox get_box(int64_t i) const;
    bool contains_cell(int i, int j, int k) const;
};

struct JlDistributionMapping {
    struct Impl;
    std::unique_ptr<Impl> impl;

    JlDistributionMapping();
    JlDistributionMapping(const JlDistributionMapping& other);
    JlDistributionMapping& operator=(const JlDistributionMapping& other);
    JlDistributionMapping(JlDistributionMapping&& other) noexcept;
    JlDistributionMapping& operator=(JlDistributionMapping&& other) noexcept;
    ~JlDistributionMapping();

    explicit JlDistributionMapping(const JlBoxArray& ba);

    int64_t size() const;
    int get_rank(int64_t i) const;
};

struct JlMultiFab {
    struct Impl;
    std::unique_ptr<Impl> impl;

    JlMultiFab();
    JlMultiFab(const JlMultiFab&) = delete;
    JlMultiFab& operator=(const JlMultiFab&) = delete;
    JlMultiFab(JlMultiFab&& other) noexcept;
    JlMultiFab& operator=(JlMultiFab&& other) noexcept;
    ~JlMultiFab();

    JlMultiFab(const JlBoxArray& ba, const JlDistributionMapping& dm,
               int ncomp, int nghost);
    JlMultiFab(const JlBoxArray& ba, const JlDistributionMapping& dm,
               int ncomp, int ngx, int ngy, int ngz);

    static JlMultiFab make_pinned(const JlBoxArray& ba, const JlDistributionMapping& dm,
                                  int ncomp, int ngx, int ngy, int ngz);

    int n_comp() const;
    int n_grow(int dir) const;
    int64_t size() const;
    int64_t local_size() const;
    JlBoxArray box_array() const;
    JlDistributionMapping dmap() const;

    void set_val(double val);
    void set_val_comp(double val, int icomp, int ncomp, int nghost);
    void plus_val(double val, int icomp, int ncomp, int nghost);
    void mult_val(double val, int icomp, int ncomp, int nghost);
    void add_from(const JlMultiFab& src, int scomp, int dcomp, int ncomp, int nghost);
    void copy_from(const JlMultiFab& src, int scomp, int dcomp, int ncomp, int nghost);
    void parallel_copy_from(const JlMultiFab& src, int scomp, int dcomp, int ncomp,
                            int snghost, int dnghost, const JlGeometry& geom);
    void parallel_copy_from_aniso(const JlMultiFab& src, int scomp, int dcomp, int ncomp,
                                  int sgx, int sgy, int sgz,
                                  int dgx, int dgy, int dgz,
                                  const JlGeometry& geom);
    void saxpy_from(double a, const JlMultiFab& src, int scomp, int dcomp, int ncomp, int nghost);
    void lincomb_from(double a, const JlMultiFab& x, int xcomp,
                      double b, const JlMultiFab& y, int ycomp,
                      int dcomp, int ncomp, int nghost);
    double dot_with(const JlMultiFab& other, int comp1, int comp2,
                    int ncomp, int nghost, bool local) const;
    void fill_boundary(const JlGeometry& geom);
    void fill_boundary_comp(int icomp, int ncomp, const JlGeometry& geom);
    void fill_boundary_nowait(const JlGeometry& geom);
    void fill_boundary_comp_nowait(int icomp, int ncomp, const JlGeometry& geom);
    void fill_boundary_finish();
    void sum_boundary(const JlGeometry& geom);
    void sum_boundary_comp(int icomp, int ncomp, int snghost, int dnghost,
                           const JlGeometry& geom);
    double min_val(int comp, int nghost) const;
    double max_val(int comp, int nghost) const;
    double norm0(int comp, int nghost) const;
    double norm1(int comp, const JlGeometry& geom) const;
    double norm2(int comp, const JlGeometry& geom) const;
    double sum_val(int comp, bool local) const;
};

struct JliMultiFab {
    struct Impl;
    std::unique_ptr<Impl> impl;

    JliMultiFab();
    JliMultiFab(const JliMultiFab&) = delete;
    JliMultiFab& operator=(const JliMultiFab&) = delete;
    JliMultiFab(JliMultiFab&& other) noexcept;
    JliMultiFab& operator=(JliMultiFab&& other) noexcept;
    ~JliMultiFab();

    JliMultiFab(const JlBoxArray& ba, const JlDistributionMapping& dm,
                int ncomp, int nghost);
    JliMultiFab(const JlBoxArray& ba, const JlDistributionMapping& dm,
                int ncomp, int ngx, int ngy, int ngz);

    static JliMultiFab make_pinned(const JlBoxArray& ba, const JlDistributionMapping& dm,
                                   int ncomp, int ngx, int ngy, int ngz);

    int n_comp() const;
    int n_grow(int dir) const;
    int64_t size() const;
    int64_t local_size() const;
    JlBoxArray box_array() const;
    JlDistributionMapping dmap() const;

    void set_val(int val);
    void copy_from(const JliMultiFab& src, int scomp, int dcomp, int ncomp, int nghost);
    void parallel_copy_from(const JliMultiFab& src, int scomp, int dcomp, int ncomp,
                            int snghost, int dnghost, const JlGeometry& geom);
    void parallel_copy_from_aniso(const JliMultiFab& src, int scomp, int dcomp, int ncomp,
                                  int sgx, int sgy, int sgz,
                                  int dgx, int dgy, int dgz,
                                  const JlGeometry& geom);
    void fill_boundary(const JlGeometry& geom);
    void sum_boundary(const JlGeometry& geom);
    int min_val(int comp, int nghost) const;
    int max_val(int comp, int nghost) const;
};

struct JlTagBoxArray {
    struct Impl;
    std::unique_ptr<Impl> impl;

    JlTagBoxArray();
    JlTagBoxArray(const JlTagBoxArray&) = delete;
    JlTagBoxArray& operator=(const JlTagBoxArray&) = delete;
    JlTagBoxArray(JlTagBoxArray&& other) noexcept;
    JlTagBoxArray& operator=(JlTagBoxArray&& other) noexcept;
    ~JlTagBoxArray();

    JlTagBoxArray(const JlBoxArray& ba, const JlDistributionMapping& dm, int nghost = 0);

    int64_t size() const;
    int64_t local_size() const;
    JlBoxArray box_array() const;
    JlDistributionMapping dmap() const;
    void set_val(int val);
};

struct JlBCRec {
    struct Impl;
    std::unique_ptr<Impl> impl;

    JlBCRec();
    JlBCRec(const JlBCRec& other);
    JlBCRec& operator=(const JlBCRec& other);
    JlBCRec(JlBCRec&& other) noexcept;
    JlBCRec& operator=(JlBCRec&& other) noexcept;
    ~JlBCRec();

    JlBCRec(int lox, int loy, int loz, int hix, int hiy, int hiz);

    int lo(int dir) const;
    int hi(int dir) const;
    void set_lo(int dir, int bc_val);
    void set_hi(int dir, int bc_val);
};

struct JlMFIter {
    struct Impl;
    std::unique_ptr<Impl> impl;

    JlMFIter(const JlMFIter&) = delete;
    JlMFIter& operator=(const JlMFIter&) = delete;
    JlMFIter(JlMFIter&& other) noexcept;
    JlMFIter& operator=(JlMFIter&& other) noexcept;
    ~JlMFIter();

    JlMFIter(const JlMultiFab& mf, bool do_tiling);
    JlMFIter(const JliMultiFab& imf, bool do_tiling);
    JlMFIter(const JlTagBoxArray& tb, bool do_tiling);

    bool is_valid() const;
    void next();
    void close();
    int index() const;
    int local_tile_index() const;
    JlBox valid_box() const;
    JlBox tile_box() const;
    JlBox fab_box() const;

    int fab_lo(const JlMultiFab& mf, int dir) const;
    int fab_hi(const JlMultiFab& mf, int dir) const;
    int ifab_lo(const JliMultiFab& imf, int dir) const;
    int ifab_hi(const JliMultiFab& imf, int dir) const;
    int tfab_lo(const JlTagBoxArray& tb, int dir) const;
    int tfab_hi(const JlTagBoxArray& tb, int dir) const;

    double* data_ptr(JlMultiFab& mf) const;
    int* idata_ptr(JliMultiFab& imf) const;
    int8_t* tdata_ptr(JlTagBoxArray& tb) const;
    double* fab_info(JlMultiFab& mf, int32_t* out7) const;
    int* ifab_info(JliMultiFab& imf, int32_t* out7) const;
    int8_t* tfab_info(JlTagBoxArray& tb, int32_t* out6) const;
};

struct JlAmrCore {
    struct Impl;
    std::unique_ptr<Impl> impl;

    JlAmrCore(const JlAmrCore&) = delete;
    JlAmrCore& operator=(const JlAmrCore&) = delete;
    JlAmrCore(JlAmrCore&& other) noexcept;
    JlAmrCore& operator=(JlAmrCore&& other) noexcept;
    ~JlAmrCore();

    JlAmrCore(const JlRealBox& rb, int max_level_in,
              int nx, int ny, int nz, int coord,
              bool px, bool py, bool pz,
              int max_grid_x, int max_grid_y, int max_grid_z,
              int block_x, int block_y, int block_z,
              double grid_eff);
    JlAmrCore(const JlRealBox& rb, int max_level_in,
              int nx, int ny, int nz, int coord,
              bool px, bool py, bool pz,
              int max_grid_x, int max_grid_y, int max_grid_z,
              int block_x, int block_y, int block_z,
              double grid_eff,
              int rrx, int rry, int rrz, int n_err_buf);

    void add_refine_box(int lev, double xlo, double ylo, double zlo,
                        double xhi, double yhi, double zhi);
    void clear_refine_boxes();
    void set_tag_mask(int lev, const JliMultiFab& mask);
    void set_tag_boxes(int lev, const JlTagBoxArray& tb);
    void clear_tag_masks();
    void set_error_cb(uint64_t fn_ptr);
    uint64_t core_key() const;
    void ensure_base_grids();
    void init_from_scratch(double time);
    void regrid_levels(int base_lev, double time);

    int get_finest_level() const;
    int get_max_level() const;
    JlGeometry get_geom(int lev) const;
    JlBoxArray get_box_array(int lev) const;
    JlBoxArray get_node_box_array(int lev) const;
    JlDistributionMapping get_dmap(int lev) const;
    int get_ref_ratio(int lev, int dir) const;

    void set_box_array(int lev, const JlBoxArray& ba);
    void set_dmap(int lev, const JlDistributionMapping& dm);
    void set_finest_level(int lev);
};

struct JlParticleContainer {
    struct Impl;
    std::unique_ptr<Impl> impl;

    JlParticleContainer(const JlParticleContainer&) = delete;
    JlParticleContainer& operator=(const JlParticleContainer&) = delete;
    JlParticleContainer(JlParticleContainer&& other) noexcept;
    JlParticleContainer& operator=(JlParticleContainer&& other) noexcept;
    ~JlParticleContainer();

    JlParticleContainer(JlAmrCore& amr_core, int n_rt_real, int n_rt_int);
    JlParticleContainer(const JlGeometry& geom, const JlDistributionMapping& dm,
                        const JlBoxArray& ba, int n_rt_real, int n_rt_int);

    void reserve_and_resize_data();
    int64_t ensure_tile(int lev, int grid_id, int tile_id);
    void resize_tile(int lev, int grid_id, int tile_id, int64_t new_size);
    int64_t tile_num_particles(int lev, int grid_id, int tile_id);
    uint64_t* tile_idcpu_ptr(int lev, int grid_id, int tile_id);
    double* tile_pos_ptr(int lev, int grid_id, int tile_id, int dir);
    double* tile_real_ptr(int lev, int grid_id, int tile_id, int comp);
    int* tile_int_ptr(int lev, int grid_id, int tile_id, int comp);
    void redistribute(int lev_min, int lev_max, int nghost);
    int64_t total_number_of_particles(bool only_valid, bool local) const;
    int64_t number_of_particles_at_level(int lev, bool only_valid, bool local) const;
    void clear_particles();
    void write_plotfile(const std::string& dir, const std::string& name) const;
    void checkpoint(const std::string& dir, const std::string& name) const;
    void restart(const std::string& dir, const std::string& file);
    void write_plotfile_hdf5(const std::string& dir, const std::string& name,
                             const std::string& compression) const;
    void checkpoint_hdf5(const std::string& dir, const std::string& name,
                         const std::string& compression) const;
    void restart_hdf5(const std::string& dir, const std::string& file);
};

struct JlParIter {
    struct Impl;
    std::unique_ptr<Impl> impl;

    JlParIter(const JlParIter&) = delete;
    JlParIter& operator=(const JlParIter&) = delete;
    JlParIter(JlParIter&& other) noexcept;
    JlParIter& operator=(JlParIter&& other) noexcept;
    ~JlParIter();

    JlParIter(JlParticleContainer& pc, int lev);

    bool is_valid() const;
    void next();
    void close();
    int index() const;
    int local_tile_index() const;
    JlBox valid_box() const;
    JlBox tile_box() const;
    int64_t num_particles() const;
    void resize_tile(int64_t new_size);
    uint64_t* idcpu_ptr();
    double* pos_ptr(int dir);
    double* real_ptr(int comp);
    int* int_ptr(int comp);
};

struct JlDenseBins {
    struct Impl;
    std::unique_ptr<Impl> impl;

    JlDenseBins();
    JlDenseBins(const JlDenseBins&) = delete;
    JlDenseBins& operator=(const JlDenseBins&) = delete;
    JlDenseBins(JlDenseBins&& other) noexcept;
    JlDenseBins& operator=(JlDenseBins&& other) noexcept;
    ~JlDenseBins();

    void build_particle_bins(JlParticleContainer& pc, int lev, int gid, int tid,
                             const JlBox& bx,
                             double plo_x, double plo_y, double plo_z,
                             double inv_dx, double inv_dy, double inv_dz);
    int64_t num_bins() const;
    int64_t num_items() const;
};

struct JlYAFluxRegister {
    struct Impl;
    std::unique_ptr<Impl> impl;

    JlYAFluxRegister();
    JlYAFluxRegister(const JlYAFluxRegister&) = delete;
    JlYAFluxRegister& operator=(const JlYAFluxRegister&) = delete;
    JlYAFluxRegister(JlYAFluxRegister&& other) noexcept;
    JlYAFluxRegister& operator=(JlYAFluxRegister&& other) noexcept;
    ~JlYAFluxRegister();

    JlYAFluxRegister(const JlBoxArray& fba, const JlBoxArray& cba,
                     const JlDistributionMapping& fdm, const JlDistributionMapping& cdm,
                     const JlGeometry& fgeom, const JlGeometry& cgeom,
                     int rx, int ry, int rz, int fine_lev, int nvar);

    void reset();
    void crse_add(const JlMFIter& mfi,
                  const JlMultiFab& fx, const JlMultiFab& fy, const JlMultiFab& fz,
                  double dx, double dy, double dz, double dt,
                  int srccomp, int destcomp, int numcomp);
    void fine_add(const JlMFIter& mfi,
                  const JlMultiFab& fx, const JlMultiFab& fy, const JlMultiFab& fz,
                  double dx, double dy, double dz, double dt,
                  int srccomp, int destcomp, int numcomp);
    void reflux(JlMultiFab& state, int srccomp, int destcomp, int numcomp);
    bool crse_has_work(const JlMFIter& mfi) const;
    bool fine_has_work(const JlMFIter& mfi) const;
};

struct JlEdgeFluxRegister {
    struct Impl;
    std::unique_ptr<Impl> impl;

    JlEdgeFluxRegister();
    JlEdgeFluxRegister(const JlEdgeFluxRegister&) = delete;
    JlEdgeFluxRegister& operator=(const JlEdgeFluxRegister&) = delete;
    JlEdgeFluxRegister(JlEdgeFluxRegister&& other) noexcept;
    JlEdgeFluxRegister& operator=(JlEdgeFluxRegister&& other) noexcept;
    ~JlEdgeFluxRegister();

    JlEdgeFluxRegister(const JlBoxArray& fba, const JlBoxArray& cba,
                       const JlDistributionMapping& fdm, const JlDistributionMapping& cdm,
                       const JlGeometry& fgeom, const JlGeometry& cgeom,
                       int nvar);

    void reset();
    void crse_add(const JlMFIter& mfi,
                  const JlMultiFab& Ex, const JlMultiFab& Ey, const JlMultiFab& Ez,
                  double dt_crse);
    void fine_add(const JlMFIter& mfi,
                  const JlMultiFab& Ex, const JlMultiFab& Ey, const JlMultiFab& Ez,
                  double dt_fine);
    void reflux(JlMultiFab& Bx, JlMultiFab& By, JlMultiFab& Bz) const;
};

struct JlLPInfo {
    struct Impl;
    std::unique_ptr<Impl> impl;

    JlLPInfo();
    JlLPInfo(const JlLPInfo& other);
    JlLPInfo& operator=(const JlLPInfo& other);
    JlLPInfo(JlLPInfo&& other) noexcept;
    JlLPInfo& operator=(JlLPInfo&& other) noexcept;
    ~JlLPInfo();

    JlLPInfo(int max_coarsening_level, bool do_agg, bool do_con,
             int agg_grid_size, int con_grid_size,
             bool has_metric_term, int hidden_direction);

    void set_max_coarsening_level(int n);
    void set_agglomeration(bool x);
    void set_consolidation(bool x);
    void set_agg_grid_size(int x);
    void set_con_grid_size(int x);
    void set_metric_term(bool x);
    void set_hidden_direction(int n);
};

struct JlMLPoisson {
    struct Impl;
    std::unique_ptr<Impl> impl;

    JlMLPoisson();
    JlMLPoisson(const JlMLPoisson&) = delete;
    JlMLPoisson& operator=(const JlMLPoisson&) = delete;
    JlMLPoisson(JlMLPoisson&& other) noexcept;
    JlMLPoisson& operator=(JlMLPoisson&& other) noexcept;
    ~JlMLPoisson();

    JlMLPoisson(const JlGeometry& geom, const JlBoxArray& ba,
                const JlDistributionMapping& dm, const JlLPInfo& info);

    void stage_clear();
    void stage_push_level(const JlGeometry& g, const JlBoxArray& ba,
                          const JlDistributionMapping& dm);
    void define_staged(const JlLPInfo& info);
    void set_domain_bc(int lox, int loy, int loz, int hix, int hiy, int hiz);
    void set_domain_bc_loc(double lox, double loy, double loz,
                           double hix, double hiy, double hiz);
    void set_level_bc_homog(int amrlev);
    void set_level_bc(int amrlev, const JlMultiFab& bcdata);
    void set_level_bc_robin(int amrlev, const JlMultiFab& bcdata,
                            const JlMultiFab& ra, const JlMultiFab& rb, const JlMultiFab& rf);
    void set_coarse_fine_bc(const JlMultiFab& crse, int rx, int ry, int rz, int bc_type);
    void set_coarse_fine_bc_homog(int rx, int ry, int rz, int bc_type);
    void set_max_order(int o);
    int get_max_order() const;
    void set_verbose(int v);
    void set_enforce_singular_solvable(bool o);
};

struct JlMLABecLaplacian {
    struct Impl;
    std::unique_ptr<Impl> impl;

    JlMLABecLaplacian();
    JlMLABecLaplacian(const JlMLABecLaplacian&) = delete;
    JlMLABecLaplacian& operator=(const JlMLABecLaplacian&) = delete;
    JlMLABecLaplacian(JlMLABecLaplacian&& other) noexcept;
    JlMLABecLaplacian& operator=(JlMLABecLaplacian&& other) noexcept;
    ~JlMLABecLaplacian();

    JlMLABecLaplacian(const JlGeometry& geom, const JlBoxArray& ba,
                      const JlDistributionMapping& dm, const JlLPInfo& info, int ncomp);

    void stage_clear();
    void stage_push_level(const JlGeometry& g, const JlBoxArray& ba,
                          const JlDistributionMapping& dm);
    void define_staged(const JlLPInfo& info, int ncomp);
    void set_domain_bc(int lox, int loy, int loz, int hix, int hiy, int hiz);
    void set_domain_bc_loc(double lox, double loy, double loz,
                           double hix, double hiy, double hiz);
    void set_level_bc_homog(int amrlev);
    void set_level_bc(int amrlev, const JlMultiFab& bcdata);
    void set_level_bc_robin(int amrlev, const JlMultiFab& bcdata,
                            const JlMultiFab& ra, const JlMultiFab& rb, const JlMultiFab& rf);
    void set_coarse_fine_bc(const JlMultiFab& crse, int rx, int ry, int rz, int bc_type);
    void set_coarse_fine_bc_homog(int rx, int ry, int rz, int bc_type);
    void set_max_order(int o);
    int get_max_order() const;
    void set_verbose(int v);
    void set_enforce_singular_solvable(bool o);
    void set_scalars(double a, double b);
    void set_a_coeffs_scalar(int amrlev, double alpha);
    void set_a_coeffs(int amrlev, const JlMultiFab& alpha);
    void set_b_coeffs_scalar(int amrlev, double beta);
    void set_b_coeffs(int amrlev, const JlMultiFab& bx, const JlMultiFab& by, const JlMultiFab& bz);
};

struct JlMLNodeLaplacian {
    struct Impl;
    std::unique_ptr<Impl> impl;

    JlMLNodeLaplacian();
    JlMLNodeLaplacian(const JlMLNodeLaplacian&) = delete;
    JlMLNodeLaplacian& operator=(const JlMLNodeLaplacian&) = delete;
    JlMLNodeLaplacian(JlMLNodeLaplacian&& other) noexcept;
    JlMLNodeLaplacian& operator=(JlMLNodeLaplacian&& other) noexcept;
    ~JlMLNodeLaplacian();

    JlMLNodeLaplacian(const JlGeometry& geom, const JlBoxArray& ba,
                      const JlDistributionMapping& dm, const JlLPInfo& info, double const_sigma);

    void stage_clear();
    void stage_push_level(const JlGeometry& g, const JlBoxArray& ba,
                          const JlDistributionMapping& dm);
    void define_staged(const JlLPInfo& info, double const_sigma);
    void set_domain_bc(int lox, int loy, int loz, int hix, int hiy, int hiz);
    void set_max_order(int o);
    int get_max_order() const;
    void set_verbose(int v);
    void set_enforce_singular_solvable(bool o);
    void set_sigma(int amrlev, const JlMultiFab& sigma);
    void set_gauss_seidel(bool flag);
    void set_harmonic_average(bool flag);
    void comp_divergence_1(JlMultiFab& rhs, JlMultiFab& vel);
    void update_velocity_1(JlMultiFab& vel, const JlMultiFab& sol) const;
};

struct JlMLMG {
    struct Impl;
    std::unique_ptr<Impl> impl;

    JlMLMG(const JlMLMG&) = delete;
    JlMLMG& operator=(const JlMLMG&) = delete;
    JlMLMG(JlMLMG&& other) noexcept;
    JlMLMG& operator=(JlMLMG&& other) noexcept;
    ~JlMLMG();

    explicit JlMLMG(JlMLPoisson& p);
    explicit JlMLMG(JlMLABecLaplacian& abec);
    explicit JlMLMG(JlMLNodeLaplacian& nd);

    void set_verbose(int v);
    void set_bottom_verbose(int v);
    void set_max_iter(int n);
    void set_max_fmg_iter(int n);
    void set_fixed_iter(int nit);
    void set_pre_smooth(int n);
    void set_post_smooth(int n);
    void set_final_smooth(int n);
    void set_bottom_smooth(int n);
    void set_bottom_solver(int s);
    void set_bottom_max_iter(int n);
    void set_bottom_tolerance(double t);
    void set_bottom_tolerance_abs(double t);
    void set_final_fill_bc(int flag);
    int num_amr_levels() const;
    double get_init_residual() const;
    double get_final_residual() const;
    double get_init_rhs() const;

    void stage_clear();
    void stage_push_sol_rhs(JlMultiFab& sol, const JlMultiFab& rhs);
    void stage_push_out_sol_rhs(JlMultiFab& out, JlMultiFab& sol, const JlMultiFab& rhs);
    void stage_push_out_in(JlMultiFab& out, JlMultiFab& in);
    void stage_push_face_vec(JlMultiFab& fx, JlMultiFab& fy, JlMultiFab& fz);
    void stage_push_out(JlMultiFab& out);

    double solve_staged(double tol_rel, double tol_abs);
    void get_grad_solution_staged(int loc);
    void get_fluxes_face_staged(int loc);
    void get_fluxes_cc_staged(int loc);
    void comp_residual_staged();
    void apply_staged();
};

// ============================================================================
// Free Functions Called by CxxWrap Module (Implemented in amrex_jl_core.cu)
// ============================================================================

namespace amrex_jl {

void init(bool use_parmparse);
void init_with_options(bool use_parmparse,
                       int64_t arena_init_size,
                       int64_t arena_release_threshold,
                       int32_t use_gpu_aware_mpi,
                       bool managed_arena);
bool initialized();
void finalize();

int parallel_myproc();
int parallel_nprocs();
bool parallel_ioprocessor();
void parallel_barrier();
double parallel_reduce_sum_real(double val);
double parallel_reduce_max_real(double val);
double parallel_reduce_min_real(double val);
int64_t parallel_reduce_sum_long(int64_t val);
void parallel_reduce_sum_real_vec(double* data, int64_t len);

JlBoxArray make_box_array_from_bounds(const int32_t* bounds6, int64_t nboxes);
JlDistributionMapping make_knapsack_dmap_raw(const double* costs, int64_t nboxes);
JlDistributionMapping make_sfc_dmap_raw(const double* costs, int64_t nboxes,
                                        const JlBoxArray& ba, bool sort);

void fill_domain_boundary(JlMultiFab& mf, const JlGeometry& geom, const JlBCRec& bc);
void fill_domain_boundary_val(JlMultiFab& mf, const JlGeometry& geom,
                              const JlBCRec& bc, double time,
                              double vlo_x, double vlo_y, double vlo_z,
                              double vhi_x, double vhi_y, double vhi_z);
void interp_from_coarse_to_fine(JlMultiFab& coarse, JlMultiFab& fine,
                                int icomp, int ncomp,
                                int rx, int ry, int rz,
                                const JlGeometry& cgeom, const JlGeometry& fgeom,
                                int interp_type, int nghost);
void interp_from_coarse_to_fine_bc(JlMultiFab& coarse, JlMultiFab& fine,
                                   int icomp, int ncomp,
                                   int rx, int ry, int rz,
                                   const JlGeometry& cgeom, const JlGeometry& fgeom,
                                   int interp_type, int nghost,
                                   const JlBCRec& bc,
                                   double vlo_x, double vlo_y, double vlo_z,
                                   double vhi_x, double vhi_y, double vhi_z);
void fill_patch_single_level(JlMultiFab& dst, double time,
                             JlMultiFab& src, int scomp, int dcomp, int ncomp,
                             const JlGeometry& geom);
void fill_patch_single_level_bc(JlMultiFab& dst, double time,
                                JlMultiFab& src, int scomp, int dcomp, int ncomp,
                                const JlGeometry& geom, const JlBCRec& bc,
                                double vlo_x, double vlo_y, double vlo_z,
                                double vhi_x, double vhi_y, double vhi_z);
void fill_patch_two_levels(JlMultiFab& dst, double time,
                           JlMultiFab& cmf, JlMultiFab& fmf,
                           int scomp, int dcomp, int ncomp,
                           const JlGeometry& cgeom, const JlGeometry& fgeom,
                           int rx, int ry, int rz, int interp_type);
void fill_patch_two_levels_bc(JlMultiFab& dst, double time,
                              JlMultiFab& cmf, JlMultiFab& fmf,
                              int scomp, int dcomp, int ncomp,
                              const JlGeometry& cgeom, const JlGeometry& fgeom,
                              int rx, int ry, int rz, int interp_type,
                              const JlBCRec& bc,
                              double vlo_x, double vlo_y, double vlo_z,
                              double vhi_x, double vhi_y, double vhi_z);
void fill_patch_two_levels_time(JlMultiFab& dst, double time,
                                JlMultiFab& cmf_old, double t_old,
                                JlMultiFab& cmf_new, double t_new,
                                JlMultiFab& fmf, double ft,
                                int scomp, int dcomp, int ncomp,
                                const JlGeometry& cgeom, const JlGeometry& fgeom,
                                int rx, int ry, int rz, int interp_type);
void fill_patch_two_levels_time_bc(JlMultiFab& dst, double time,
                                   JlMultiFab& cmf_old, double t_old,
                                   JlMultiFab& cmf_new, double t_new,
                                   JlMultiFab& fmf, double ft,
                                   int scomp, int dcomp, int ncomp,
                                   const JlGeometry& cgeom, const JlGeometry& fgeom,
                                   int rx, int ry, int rz, int interp_type,
                                   const JlBCRec& bc,
                                   double vlo_x, double vlo_y, double vlo_z,
                                   double vhi_x, double vhi_y, double vhi_z);
void interp_faces_from_coarse_to_fine(JlMultiFab& cx, JlMultiFab& cy, JlMultiFab& cz,
                                      JlMultiFab& fx, JlMultiFab& fy, JlMultiFab& fz,
                                      int icomp, int ncomp,
                                      int rx, int ry, int rz,
                                      const JlGeometry& cgeom, const JlGeometry& fgeom,
                                      int interp_type, int nghost);
void fill_patch_faces_two_levels(JlMultiFab& dx_mf, JlMultiFab& dy_mf, JlMultiFab& dz_mf,
                                 double time,
                                 JlMultiFab& cx, JlMultiFab& cy, JlMultiFab& cz,
                                 JlMultiFab& fx, JlMultiFab& fy, JlMultiFab& fz,
                                 int scomp, int dcomp, int ncomp,
                                 const JlGeometry& cgeom, const JlGeometry& fgeom,
                                 int rx, int ry, int rz, int interp_type);
void define_fine_mask(JliMultiFab& out,
                      const JlBoxArray& cba, const JlDistributionMapping& cdm,
                      int ngx, int ngy, int ngz,
                      const JlBoxArray& fba,
                      int rx, int ry, int rz,
                      const JlGeometry& cgeom,
                      int crse_val, int fine_val);
void average_down(const JlMultiFab& fine, JlMultiFab& coarse,
                  const JlGeometry& fgeom, const JlGeometry& cgeom,
                  int scomp, int ncomp, int rx, int ry, int rz);
void average_down_nodal(const JlMultiFab& fine, JlMultiFab& coarse,
                        int rx, int ry, int rz, int nghost);
void average_down_faces(const JlMultiFab& fx_fine, const JlMultiFab& fy_fine,
                        const JlMultiFab& fz_fine,
                        JlMultiFab& fx_crse, JlMultiFab& fy_crse,
                        JlMultiFab& fz_crse,
                        int rx, int ry, int rz, const JlGeometry& cgeom);
void average_down_face(const JlMultiFab& fine, JlMultiFab& crse,
                       int rx, int ry, int rz, const JlGeometry& cgeom);
void average_down_edges(const JlMultiFab& ex_fine, const JlMultiFab& ey_fine,
                        const JlMultiFab& ez_fine,
                        JlMultiFab& ex_crse, JlMultiFab& ey_crse,
                        JlMultiFab& ez_crse,
                        int rx, int ry, int rz, int ngcrse);
void sum_fine_to_coarse_nodal(JlMultiFab& coarse, const JlMultiFab& fine,
                              int icomp, int ncomp,
                              int rx, int ry, int rz);

JliMultiFab tag_cells_by_value(JlAmrCore& amr, int lev, const JlMultiFab& mf,
                               double threshold, int comp0, bool abs_val);
JliMultiFab tag_cells_by_grad(JlAmrCore& amr, int lev, const JlMultiFab& mf,
                              double grad_threshold, int comp0);

int64_t next_particle_id();

void write_single_level_plotfile(const std::string& plotfilename,
                                 const JlMultiFab& mf,
                                 const std::string& varnames_csv,
                                 const JlGeometry& geom,
                                 double time, int level_step);
void write_two_level_plotfile(const std::string& plotfilename,
                              const JlMultiFab& mf0, const JlMultiFab& mf1,
                              const std::string& varnames_csv,
                              const JlGeometry& geom0, const JlGeometry& geom1,
                              double time, int step,
                              int rx, int ry, int rz);
void plotfile_stage_clear();
void plotfile_stage_push_level(const JlMultiFab& mf,
                               const JlGeometry& geom,
                               int step,
                               int rx, int ry, int rz);
void write_staged_multilevel_plotfile(const std::string& plotfilename,
                                      const std::string& varnames_csv,
                                      double time);
void write_single_level_plotfile_hdf5(const std::string& plotfilename,
                                      const JlMultiFab& mf,
                                      const std::string& varnames_csv,
                                      const JlGeometry& geom,
                                      double time, int level_step,
                                      const std::string& compression);
void write_staged_multilevel_plotfile_hdf5(const std::string& plotfilename,
                                           const std::string& varnames_csv,
                                           double time,
                                           const std::string& compression);
int64_t vismf_write(const JlMultiFab& mf, const std::string& name);
void vismf_read(JlMultiFab& mf, const std::string& name);
bool vismf_exist(const std::string& name);

} // namespace amrex_jl

#endif // AMREX_JL_CORE_HPP_
