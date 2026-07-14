#pragma once
#include <tuple>
#include <vector>

#include "grid_sdf.h"

namespace trajopt {

enum ReparamMode { ReparamSpline = 0, ReparamLinear = 1, ReparamConstant = 2 };

ReparamMode reparam_from_string(const char* s);

std::vector<double> quad_weights(const std::vector<double>& nodes);

/** Per-span wall samples (matches grad_hess._wall_nodes). */
std::vector<double> wall_nodes(int k_sp, int n_cp_sp, const std::vector<double>& U, int wall_n_samples);

// cg: 2*n_cp_sp flat [x0,y0,...]; cd: n_cp_tmp (empty for linear/constant)
// reparam: spline | linear | constant
// Returns flat g (n_cg+n_cd), flat H row-major (n x n)
std::tuple<std::vector<double>, std::vector<double>> grad_hess_velocity(
    const std::vector<double>& cg, const std::vector<double>& cd, int k_sp, int n_cp_sp,
    int k_tmp, int n_cp_tmp, double duration, const std::vector<double>& t_nodes,
    ReparamMode reparam, double v_target, double eps);

std::tuple<std::vector<double>, std::vector<double>> grad_hess_length(
    const std::vector<double>& cg, int k_sp, int n_cp_sp, int n_cd_pad,
    const std::vector<double>& s_nodes);

std::tuple<std::vector<double>, std::vector<double>> grad_hess_target(
    const std::vector<double>& cg, int k_sp, int n_cp_sp, int n_cd_pad, double pstar_x,
    double pstar_y);

std::tuple<std::vector<double>, std::vector<double>> grad_hess_wall(
    const std::vector<double>& cg, int k_sp, int n_cp_sp, int n_cd_pad, const GridSDF& sdf,
    double d_wall, double wall_x0, int wall_n_samples);

// Two-agent E_coll / E_attr: x = [c_g^A,c_d^A,c_g^B,c_d^B], matches Python grad_hess_collision/attraction.
std::tuple<std::vector<double>, std::vector<double>> grad_hess_collision(
    const std::vector<double>& cg_a, const std::vector<double>& cd_a, int k_sp_a, int n_cp_sp_a,
    int k_tmp_a, int n_cp_tmp_a, double duration_a, ReparamMode reparam_a,
    const std::vector<double>& cg_b, const std::vector<double>& cd_b, int k_sp_b, int n_cp_sp_b,
    int k_tmp_b, int n_cp_tmp_b, double duration_b, ReparamMode reparam_b,
    const std::vector<double>& t_nodes, double tau, double beta);

std::tuple<std::vector<double>, std::vector<double>> grad_hess_attraction(
    const std::vector<double>& cg_a, const std::vector<double>& cd_a, int k_sp_a, int n_cp_sp_a,
    int k_tmp_a, int n_cp_tmp_a, double duration_a, ReparamMode reparam_a,
    const std::vector<double>& cg_b, const std::vector<double>& cd_b, int k_sp_b, int n_cp_sp_b,
    int k_tmp_b, int n_cp_tmp_b, double duration_b, ReparamMode reparam_b,
    const std::vector<double>& t_nodes, double sigma, double beta);

/** Box+mono soft penalty on c_d. Returns packed [c_g, c_d] grad/Hess (g_cg=0). */
std::tuple<std::vector<double>, std::vector<double>> grad_hess_cd_penalty(
    const std::vector<double>& cd, int n_cg, double box_weight, double mono_weight);

std::tuple<std::vector<double>, std::vector<double>> analytic_grad_hess_full(
    const std::vector<double>& cg, const std::vector<double>& cd, int k_sp, int n_cp_sp,
    int k_tmp, int n_cp_tmp, double duration, ReparamMode reparam,
    const std::vector<double>& t_nodes, const std::vector<double>& s_nodes, double pstar_x,
    double pstar_y, const GridSDF& sdf, double d_wall, double wall_x0, int wall_n_samples,
    double v_target, const std::vector<double>& cg_other, const std::vector<double>& cd_other,
    int k_sp_other, int n_cp_sp_other, int k_tmp_other, int n_cp_tmp_other, double duration_other,
    ReparamMode reparam_other, const std::vector<double>& t_coll,
    const std::vector<double>& t_attr, double coll_tau, double pair_beta, double attr_sigma,
    const std::vector<double>& weights);

double energy_full(
    const std::vector<double>& cg, const std::vector<double>& cd, int k_sp, int n_cp_sp,
    int k_tmp, int n_cp_tmp, double duration, ReparamMode reparam,
    const std::vector<double>& t_nodes, const std::vector<double>& s_nodes, double pstar_x,
    double pstar_y, const GridSDF& sdf, double d_wall, double wall_x0, int wall_n_samples,
    double v_target, const std::vector<double>& cg_other, const std::vector<double>& cd_other,
    int k_sp_other, int n_cp_sp_other, int k_tmp_other, int n_cp_tmp_other, double duration_other,
    ReparamMode reparam_other, const std::vector<double>& t_coll,
    const std::vector<double>& t_attr, double coll_tau, double pair_beta, double attr_sigma,
    const std::vector<double>& weights, double eps = 1e-12);

}  // namespace trajopt
