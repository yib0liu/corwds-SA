#pragma once
#include <vector>

#include "grid_sdf.h"

namespace trajopt {

enum ReparamMode { ReparamSpline = 0, ReparamLinear = 1, ReparamConstant = 2 };
ReparamMode reparam_from_string(const char* s);

// per-term (used by *_full; also callable from C++ bench)
double energy_velocity(const std::vector<double>& cg, const std::vector<double>& cd, int k_sp, int n_cp_sp,
                       int k_tmp, int n_cp_tmp, double duration, const std::vector<double>& t_nodes,
                       ReparamMode reparam, double v_min, double v_max, double vel_beta, double eps);
std::vector<double> grad_velocity(const std::vector<double>& cg, const std::vector<double>& cd, int k_sp,
                                  int n_cp_sp, int k_tmp, int n_cp_tmp, double duration,
                                  const std::vector<double>& t_nodes, ReparamMode reparam, double v_min,
                                  double v_max, double vel_beta, double eps);
std::vector<double> hess_velocity(const std::vector<double>& cg, const std::vector<double>& cd, int k_sp,
                                  int n_cp_sp, int k_tmp, int n_cp_tmp, double duration,
                                  const std::vector<double>& t_nodes, ReparamMode reparam, double v_min,
                                  double v_max, double vel_beta, double eps);

double energy_length(const std::vector<double>& cg, int k_sp, int n_cp_sp, const std::vector<double>& s_nodes);
std::vector<double> grad_length(const std::vector<double>& cg, int k_sp, int n_cp_sp, int n_cd_pad,
                                const std::vector<double>& s_nodes);
std::vector<double> hess_length(const std::vector<double>& cg, int k_sp, int n_cp_sp, int n_cd_pad,
                                const std::vector<double>& s_nodes);

double energy_target(const std::vector<double>& cg, int k_sp, int n_cp_sp, double pstar_x, double pstar_y);
std::vector<double> grad_target(const std::vector<double>& cg, int k_sp, int n_cp_sp, int n_cd_pad,
                                double pstar_x, double pstar_y);
std::vector<double> hess_target(const std::vector<double>& cg, int k_sp, int n_cp_sp, int n_cd_pad,
                                double pstar_x, double pstar_y);

double energy_wall(const std::vector<double>& cg, int k_sp, int n_cp_sp, const GridSDF& sdf, double d_wall,
                   double wall_x0, int wall_n_samples);
std::vector<double> grad_wall(const std::vector<double>& cg, int k_sp, int n_cp_sp, int n_cd_pad,
                              const GridSDF& sdf, double d_wall, double wall_x0, int wall_n_samples);
std::vector<double> hess_wall(const std::vector<double>& cg, int k_sp, int n_cp_sp, int n_cd_pad,
                              const GridSDF& sdf, double d_wall, double wall_x0, int wall_n_samples);

double energy_collision(const std::vector<double>& cg_a, const std::vector<double>& cd_a, int k_sp_a,
                        int n_cp_sp_a, int k_tmp_a, int n_cp_tmp_a, double duration_a, ReparamMode reparam_a,
                        const std::vector<double>& cg_b, const std::vector<double>& cd_b, int k_sp_b,
                        int n_cp_sp_b, int k_tmp_b, int n_cp_tmp_b, double duration_b, ReparamMode reparam_b,
                        const std::vector<double>& t_nodes, double tau, double beta);
std::vector<double> grad_collision(const std::vector<double>& cg_a, const std::vector<double>& cd_a, int k_sp_a,
                                   int n_cp_sp_a, int k_tmp_a, int n_cp_tmp_a, double duration_a,
                                   ReparamMode reparam_a, const std::vector<double>& cg_b,
                                   const std::vector<double>& cd_b, int k_sp_b, int n_cp_sp_b, int k_tmp_b,
                                   int n_cp_tmp_b, double duration_b, ReparamMode reparam_b,
                                   const std::vector<double>& t_nodes, double tau, double beta);
std::vector<double> hess_collision(const std::vector<double>& cg_a, const std::vector<double>& cd_a, int k_sp_a,
                                   int n_cp_sp_a, int k_tmp_a, int n_cp_tmp_a, double duration_a,
                                   ReparamMode reparam_a, const std::vector<double>& cg_b,
                                   const std::vector<double>& cd_b, int k_sp_b, int n_cp_sp_b, int k_tmp_b,
                                   int n_cp_tmp_b, double duration_b, ReparamMode reparam_b,
                                   const std::vector<double>& t_nodes, double tau, double beta);

double energy_attraction(const std::vector<double>& cg_a, const std::vector<double>& cd_a, int k_sp_a,
                         int n_cp_sp_a, int k_tmp_a, int n_cp_tmp_a, double duration_a, ReparamMode reparam_a,
                         const std::vector<double>& cg_b, const std::vector<double>& cd_b, int k_sp_b,
                         int n_cp_sp_b, int k_tmp_b, int n_cp_tmp_b, double duration_b, ReparamMode reparam_b,
                         const std::vector<double>& t_nodes, double sigma, double beta);
std::vector<double> grad_attraction(const std::vector<double>& cg_a, const std::vector<double>& cd_a, int k_sp_a,
                                    int n_cp_sp_a, int k_tmp_a, int n_cp_tmp_a, double duration_a,
                                    ReparamMode reparam_a, const std::vector<double>& cg_b,
                                    const std::vector<double>& cd_b, int k_sp_b, int n_cp_sp_b, int k_tmp_b,
                                    int n_cp_tmp_b, double duration_b, ReparamMode reparam_b,
                                    const std::vector<double>& t_nodes, double sigma, double beta);
std::vector<double> hess_attraction(const std::vector<double>& cg_a, const std::vector<double>& cd_a, int k_sp_a,
                                    int n_cp_sp_a, int k_tmp_a, int n_cp_tmp_a, double duration_a,
                                    ReparamMode reparam_a, const std::vector<double>& cg_b,
                                    const std::vector<double>& cd_b, int k_sp_b, int n_cp_sp_b, int k_tmp_b,
                                    int n_cp_tmp_b, double duration_b, ReparamMode reparam_b,
                                    const std::vector<double>& t_nodes, double sigma, double beta);

double energy_cd_penalty(const std::vector<double>& cd, double box_weight, double mono_weight,
                         double box_x0, bool box_clog);
std::vector<double> grad_cd_penalty(const std::vector<double>& cd, int n_cg, double box_weight,
                                    double mono_weight, double box_x0, bool box_clog);
std::vector<double> hess_cd_penalty(const std::vector<double>& cd, int n_cg, double box_weight,
                                    double mono_weight, double box_x0, bool box_clog);

struct AttrConstraint {
  std::vector<int> ids;
  double t0 = 0.0, t1 = 1.0;
  int n_t = 40;
};

/**
 * Sampled p(t) of every agent on the collision grid, built once per Problem.
 *
 * Only the free agents move during a solve, so the *_free entry points re-evaluate just
 * those rows and read the frozen ones from here. A one-agent solo therefore evaluates 1
 * B-spline instead of n_agents on every energy / gradient / Hessian call. Passing nullptr
 * (or a cache with a different shape) falls back to evaluating everything.
 */
struct PosCache {
  std::vector<std::vector<double>> pts;   // per agent: t_nodes.size()*2, xy interleaved
  size_t n_t = 0;
};

PosCache make_pos_cache(const std::vector<std::vector<double>>& cgs,
                        const std::vector<std::vector<double>>& cds, int k_sp, int k_tmp,
                        double duration, ReparamMode reparam, const std::vector<double>& t_nodes);

/** Collision: each group is a clique (all i<j inside). Empty → no collision edges. */
double energy_full(const std::vector<std::vector<double>>& cgs, const std::vector<std::vector<double>>& cds,
                   int k_sp, int k_tmp, double duration, ReparamMode reparam,
                   const std::vector<double>& p_stars_xy, const std::vector<double>& t_nodes,
                   const std::vector<double>& s_len, const GridSDF& sdf, double d_wall, double wall_x0,
                   int wall_n_samples, double v_min, double v_max, double vel_beta, double eps,
                   const std::vector<double>& t_coll, const std::vector<AttrConstraint>& attrs,
                   double coll_tau, double pair_beta, double attr_sigma, const std::vector<double>& weights,
                   bool cd_box_clog, double cd_box_x0, const std::vector<std::vector<int>>& coll_groups,
                   bool coll_clog = false,
                   double coll_x0 = 0.06);
std::vector<double> grad_full(const std::vector<std::vector<double>>& cgs,
                              const std::vector<std::vector<double>>& cds, int k_sp, int k_tmp, double duration,
                              ReparamMode reparam, const std::vector<double>& p_stars_xy,
                              const std::vector<double>& t_nodes, const std::vector<double>& s_len,
                              const GridSDF& sdf, double d_wall, double wall_x0, int wall_n_samples,
                              double v_min, double v_max, double vel_beta, double eps,
                              const std::vector<double>& t_coll, const std::vector<AttrConstraint>& attrs,
                              double coll_tau, double pair_beta, double attr_sigma,
                              const std::vector<double>& weights, bool cd_box_clog, double cd_box_x0,
                              const std::vector<std::vector<int>>& coll_groups, bool coll_clog = false,
                   double coll_x0 = 0.06);
std::vector<double> hess_full(const std::vector<std::vector<double>>& cgs,
                              const std::vector<std::vector<double>>& cds, int k_sp, int k_tmp, double duration,
                              ReparamMode reparam, const std::vector<double>& p_stars_xy,
                              const std::vector<double>& t_nodes, const std::vector<double>& s_len,
                              const GridSDF& sdf, double d_wall, double wall_x0, int wall_n_samples,
                              double v_min, double v_max, double vel_beta, double eps,
                              const std::vector<double>& t_coll, const std::vector<AttrConstraint>& attrs,
                              double coll_tau, double pair_beta, double attr_sigma,
                              const std::vector<double>& weights, bool cd_box_clog, double cd_box_x0,
                              const std::vector<std::vector<int>>& coll_groups, bool coll_clog = false,
                   double coll_x0 = 0.06);

/**
 * Free-block energy / gradient / Hessian (freeze subproblems).
 * - Unary only on free_agents; frozen trajs still used as coll/attr partners.
 * - Collision is all-to-all over pairs that touch ≥1 free agent (ignores coll_groups;
 *   no BP/UF/near pre-teams). Frozen–frozen pairs skipped. clog: d²≥τ² exact skip.
 * - energy_free equals energy_full up to a constant (frozen unary + frozen–frozen edges).
 * - grad/hess packed in ascending free_agents order (each agent's full local DOF).
 * - hess_free: dense n_free×n_free row-major (thin wrapper over hess_free_coo).
 * Does not modify energy_full / grad_full / hess_full.
 */
double energy_free(const std::vector<std::vector<double>>& cgs, const std::vector<std::vector<double>>& cds,
                   int k_sp, int k_tmp, double duration, ReparamMode reparam,
                   const std::vector<double>& p_stars_xy, const std::vector<double>& t_nodes,
                   const std::vector<double>& s_len, const GridSDF& sdf, double d_wall, double wall_x0,
                   int wall_n_samples, double v_min, double v_max, double vel_beta, double eps,
                   const std::vector<double>& t_coll, const std::vector<AttrConstraint>& attrs,
                   double coll_tau, double pair_beta, double attr_sigma, const std::vector<double>& weights,
                   bool cd_box_clog, double cd_box_x0, const std::vector<std::vector<int>>& coll_groups,
                   const std::vector<int>& free_agents, const PosCache* pos_cache = nullptr,
                   bool coll_clog = false,
                   double coll_x0 = 0.06);
std::vector<double> grad_free(const std::vector<std::vector<double>>& cgs,
                              const std::vector<std::vector<double>>& cds, int k_sp, int k_tmp, double duration,
                              ReparamMode reparam, const std::vector<double>& p_stars_xy,
                              const std::vector<double>& t_nodes, const std::vector<double>& s_len,
                              const GridSDF& sdf, double d_wall, double wall_x0, int wall_n_samples,
                              double v_min, double v_max, double vel_beta, double eps,
                              const std::vector<double>& t_coll, const std::vector<AttrConstraint>& attrs,
                              double coll_tau, double pair_beta, double attr_sigma,
                              const std::vector<double>& weights, bool cd_box_clog, double cd_box_x0,
                              const std::vector<std::vector<int>>& coll_groups,
                              const std::vector<int>& free_agents, const PosCache* pos_cache = nullptr,
                   bool coll_clog = false,
                   double coll_x0 = 0.06);
std::vector<double> hess_free(const std::vector<std::vector<double>>& cgs,
                              const std::vector<std::vector<double>>& cds, int k_sp, int k_tmp, double duration,
                              ReparamMode reparam, const std::vector<double>& p_stars_xy,
                              const std::vector<double>& t_nodes, const std::vector<double>& s_len,
                              const GridSDF& sdf, double d_wall, double wall_x0, int wall_n_samples,
                              double v_min, double v_max, double vel_beta, double eps,
                              const std::vector<double>& t_coll, const std::vector<AttrConstraint>& attrs,
                              double coll_tau, double pair_beta, double attr_sigma,
                              const std::vector<double>& weights, bool cd_box_clog, double cd_box_x0,
                              const std::vector<std::vector<int>>& coll_groups,
                              const std::vector<int>& free_agents, const PosCache* pos_cache = nullptr,
                   bool coll_clog = false,
                   double coll_x0 = 0.06);

/**
 * COO triplets, duplicates allowed: the consumer sums them (scipy's coo->csc does).
 * `n` is the matrix dimension (n_free), so the caller does not have to recompute it.
 */
struct CooTriplets {
  std::vector<int> rows;
  std::vector<int> cols;
  std::vector<double> vals;
  int n = 0;

  void add(int r, int c, double v) {
    rows.push_back(r);
    cols.push_back(c);
    vals.push_back(v);
  }
  void reserve(size_t m) {
    rows.reserve(m);
    cols.reserve(m);
    vals.reserve(m);
  }
  size_t size() const { return vals.size(); }
};

/**
 * Same assembly as hess_free, but emits COO triplets instead of a dense n_free²
 * matrix. Exact zeros are dropped, so the structural sparsity of the B-spline
 * Jacobians is never materialised. hess_free() densifies this, so the reference
 * and verification paths are unchanged.
 */
CooTriplets hess_free_coo(const std::vector<std::vector<double>>& cgs,
                          const std::vector<std::vector<double>>& cds, int k_sp, int k_tmp, double duration,
                          ReparamMode reparam, const std::vector<double>& p_stars_xy,
                          const std::vector<double>& t_nodes, const std::vector<double>& s_len,
                          const GridSDF& sdf, double d_wall, double wall_x0, int wall_n_samples,
                          double v_min, double v_max, double vel_beta, double eps,
                          const std::vector<double>& t_coll, const std::vector<AttrConstraint>& attrs,
                          double coll_tau, double pair_beta, double attr_sigma,
                          const std::vector<double>& weights, bool cd_box_clog, double cd_box_x0,
                          const std::vector<std::vector<int>>& coll_groups,
                          const std::vector<int>& free_agents, const PosCache* pos_cache = nullptr,
                   bool coll_clog = false,
                   double coll_x0 = 0.06);

/** Newton CCD step limit (same idea as Problem.max_step_size). */
double max_step_size_wall(const std::vector<std::vector<double>>& cgs0,
                          const std::vector<std::vector<double>>& cgs1, int k_sp, const GridSDF& sdf,
                          int wall_n_samples, double dist_tol = 1e-5, int num_checks = 5,
                          int num_iters = 20);

/**
 * Wall + pairwise-collision CCD in one halving search (freeze-aware).
 * - Only `free_agents` move: wall is tested on them, collision on every all-to-all
 *   pair touching >=1 free agent (frozen-frozen pairs can never change distance).
 * - Frozen p(t_coll) is evaluated once and reused for every alpha.
 * - `do_coll=false` (w_coll==0) skips the collision test entirely.
 * Returns the first alpha in {1, 1/2, ...} with no wall and no collision hit.
 */
double max_step_size_ccd(const std::vector<std::vector<double>>& cgs0,
                         const std::vector<std::vector<double>>& cds0,
                         const std::vector<std::vector<double>>& cgs1,
                         const std::vector<std::vector<double>>& cds1, int k_sp, int k_tmp,
                         double duration, ReparamMode reparam, const GridSDF& sdf, int wall_n_samples,
                         const std::vector<double>& t_coll, const std::vector<int>& free_agents,
                         bool do_coll, double dist_tol = 1e-5, int num_checks = 5, int num_iters = 20);

}  // namespace trajopt
