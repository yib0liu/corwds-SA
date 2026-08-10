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

/** Collision: each group is a clique (all i<j inside). Empty → no collision edges. */
double energy_full(const std::vector<std::vector<double>>& cgs, const std::vector<std::vector<double>>& cds,
                   int k_sp, int k_tmp, double duration, ReparamMode reparam,
                   const std::vector<double>& p_stars_xy, const std::vector<double>& t_nodes,
                   const std::vector<double>& s_len, const GridSDF& sdf, double d_wall, double wall_x0,
                   int wall_n_samples, double v_min, double v_max, double vel_beta, double eps,
                   const std::vector<double>& t_coll, const std::vector<AttrConstraint>& attrs,
                   double coll_tau, double pair_beta, double attr_sigma, const std::vector<double>& weights,
                   bool cd_box_clog, double cd_box_x0, const std::vector<std::vector<int>>& coll_groups,
                   bool coll_clog = false);
std::vector<double> grad_full(const std::vector<std::vector<double>>& cgs,
                              const std::vector<std::vector<double>>& cds, int k_sp, int k_tmp, double duration,
                              ReparamMode reparam, const std::vector<double>& p_stars_xy,
                              const std::vector<double>& t_nodes, const std::vector<double>& s_len,
                              const GridSDF& sdf, double d_wall, double wall_x0, int wall_n_samples,
                              double v_min, double v_max, double vel_beta, double eps,
                              const std::vector<double>& t_coll, const std::vector<AttrConstraint>& attrs,
                              double coll_tau, double pair_beta, double attr_sigma,
                              const std::vector<double>& weights, bool cd_box_clog, double cd_box_x0,
                              const std::vector<std::vector<int>>& coll_groups, bool coll_clog = false);
std::vector<double> hess_full(const std::vector<std::vector<double>>& cgs,
                              const std::vector<std::vector<double>>& cds, int k_sp, int k_tmp, double duration,
                              ReparamMode reparam, const std::vector<double>& p_stars_xy,
                              const std::vector<double>& t_nodes, const std::vector<double>& s_len,
                              const GridSDF& sdf, double d_wall, double wall_x0, int wall_n_samples,
                              double v_min, double v_max, double vel_beta, double eps,
                              const std::vector<double>& t_coll, const std::vector<AttrConstraint>& attrs,
                              double coll_tau, double pair_beta, double attr_sigma,
                              const std::vector<double>& weights, bool cd_box_clog, double cd_box_x0,
                              const std::vector<std::vector<int>>& coll_groups, bool coll_clog = false);

/**
 * Free-block energy / gradient / Hessian (freeze subproblems).
 * - Unary only on free_agents; frozen trajs still used as coll/attr partners.
 * - Collision is all-to-all over pairs that touch ≥1 free agent (ignores coll_groups;
 *   no BP/UF/near pre-teams). Frozen–frozen pairs skipped. clog: d²≥τ² exact skip.
 * - energy_free equals energy_full up to a constant (frozen unary + frozen–frozen edges).
 * - grad/hess packed in ascending free_agents order (each agent's full local DOF).
 * - hess_free: dense n_free×n_free row-major.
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
                   const std::vector<int>& free_agents, bool coll_clog = false);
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
                              const std::vector<int>& free_agents, bool coll_clog = false);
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
                              const std::vector<int>& free_agents, bool coll_clog = false);

/** Newton CCD step limit (same idea as Problem.max_step_size). */
double max_step_size_wall(const std::vector<std::vector<double>>& cgs0,
                          const std::vector<std::vector<double>>& cgs1, int k_sp, const GridSDF& sdf,
                          int wall_n_samples, double dist_tol = 1e-5, int num_checks = 5,
                          int num_iters = 20);

}  // namespace trajopt
