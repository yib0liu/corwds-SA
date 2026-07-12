#pragma once
#include <tuple>
#include <vector>

namespace trajopt {

enum ReparamMode { ReparamSpline = 0, ReparamLinear = 1, ReparamConstant = 2 };

ReparamMode reparam_from_string(const char* s);

std::vector<double> quad_weights(const std::vector<double>& nodes);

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

std::tuple<std::vector<double>, std::vector<double>> grad_hess_wall_halfplane(
    const std::vector<double>& cg, int k_sp, int n_cp_sp, int n_cd_pad,
    const std::vector<double>& s_nodes, double wall_x, double d_wall, double wall_x0);

std::tuple<std::vector<double>, std::vector<double>> grad_hess_collision_pair(
    const std::vector<double>& cg_k, const std::vector<double>& cd_k, int k_sp, int n_cp_sp,
    int k_tmp, int n_cp_tmp, double duration, ReparamMode reparam,
    const std::vector<double>& t_nodes, const std::vector<double>& p_l_flat, double tau,
    double beta);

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

std::tuple<std::vector<double>, std::vector<double>> grad_hess_attraction_pair(
    const std::vector<double>& cg_k, const std::vector<double>& cd_k, int k_sp, int n_cp_sp,
    int k_tmp, int n_cp_tmp, double duration, ReparamMode reparam,
    const std::vector<double>& t_nodes, const std::vector<double>& p_l_flat, double sigma,
    double beta);

std::tuple<std::vector<double>, std::vector<double>> analytic_grad_hess_full(
    const std::vector<double>& cg, const std::vector<double>& cd, int k_sp, int n_cp_sp,
    int k_tmp, int n_cp_tmp, double duration, ReparamMode reparam,
    const std::vector<double>& t_nodes, const std::vector<double>& s_nodes, double pstar_x,
    double pstar_y, double wall_x, double d_wall, double wall_x0, double v_target,
    const std::vector<double>& cg_other, const std::vector<double>& cd_other,
    ReparamMode reparam_other, const std::vector<double>& t_coll,
    const std::vector<double>& t_attr, double coll_tau, double pair_beta, double attr_sigma,
    const std::vector<double>& weights);

double energy_full(
    const std::vector<double>& cg, const std::vector<double>& cd, int k_sp, int n_cp_sp,
    int k_tmp, int n_cp_tmp, double duration, ReparamMode reparam,
    const std::vector<double>& t_nodes, const std::vector<double>& s_nodes, double pstar_x,
    double pstar_y, double wall_x, double d_wall, double wall_x0, double v_target,
    const std::vector<double>& cg_other, const std::vector<double>& cd_other,
    ReparamMode reparam_other, const std::vector<double>& t_coll,
    const std::vector<double>& t_attr, double coll_tau, double pair_beta, double attr_sigma,
    const std::vector<double>& weights, double eps = 1e-12);

}  // namespace trajopt
