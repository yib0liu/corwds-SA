#pragma once

#include <array>
#include <vector>
#include <functional>

namespace mathnew {

struct EnergyResult {
    double value = 0.0;
    std::vector<double> gradient;
    std::vector<double> hessian;
};

// SDF evaluated at Q points: F[Q], gradient[Q,2], Hessian[Q,2,2].
struct SDFSamples {
    std::vector<double> value, gradient, hessian;
};
using SDF = std::function<SDFSamples(const std::vector<double>&)>;
SDFSamples circle_sdf(const std::vector<double>& points, const std::vector<double>& centers,
                      double circle_radius, double beta);
double circle_wall_step_size(const std::vector<double>& x0, const std::vector<double>& x1,
                             const std::vector<double>& centers, double circle_radius, double beta,
                             double radius, int samples, int n_g, int n_d, int k_g, double fraction);
EnergyResult wall_energy(const std::vector<double>& cg, const std::vector<double>& cd,
                         const SDF& sdf, double radius, int samples,
                         double activation_distance, int n_g, int n_d, int k_g,
                         int derivative_order = 2);

// IPC Eq. (6): value, first and second derivatives with respect to the gap.
std::array<double, 3> ipc_barrier(double gap, double activation_distance, int derivative_order);

// For kernels with derivative_order: 0 returns value only, 1 adds gradient,
// 2 adds Hessian. Unrequested derivative vectors are empty.

// Integral of IPC Eq. (6) for g and 1-g; fixed cubic time basis.
// samples seeds adaptive quadrature, which refines E/gradient/Hessian together.
EnergyResult time_range_energy(const std::vector<double>& cg, const std::vector<double>& cd,
                              double t1, int samples,
                              double activation_distance = 1e-2, int n_g = 7, int n_d = 7, int derivative_order = 2,
                              double quadrature_rtol = 1e-9, double quadrature_atol = 1e-11);

// Fixed uniform physical-time samples, trapezoidal weights, speed limit > 0.
// C2 for k_g=5; returns derivatives in all spatial and temporal controls.
EnergyResult speed_energy(const std::vector<double>& cg, const std::vector<double>& cd,
                          double t1, int samples, double v_max = 2.,
                          int n_g = 7, int n_d = 7, int k_g = 5, int k_d = 4, int derivative_order = 2);

// C2 soft backward-progress penalty; cubic time map, root-split Gauss-4 integral.
EnergyResult reverse_energy(const std::vector<double>& cg, const std::vector<double>& cd,
                            double t1, int n_g = 7, int n_d = 7, int derivative_order = 2);

// cg contains 2*n_g interleaved planar coordinates; cd contains n_d scalars.
// Full control order: (P0x,P0y,...,P_last_x,P_last_y,d0,...,d_last).
// Gradient size D=2*n_g+n_d; row-major Hessian size D*D.
// samples >= 2 includes s=0 and s=1, giving samples-1 segments.
// Sum of squared chord lengths; zero segments are valid, Hessian is constant.
EnergyResult squared_length_energy(const std::vector<double>& cg, const std::vector<double>& cd,
                                   int samples, int n_g = 7, int n_d = 7, int k = 5, int derivative_order = 2);
// A zero segment makes the requested derivatives undefined and raises an error.
EnergyResult length_energy(const std::vector<double>& cg, const std::vector<double>& cd,
                           int samples, int n_g = 7, int n_d = 7, int k = 5);
// Independent smooth approximation; epsilon is a positive spatial length per chord.
EnergyResult smooth_length_energy(const std::vector<double>& cg, const std::vector<double>& cd,
                                  int samples, double epsilon, int n_g = 7, int n_d = 7, int k = 5);
EnergyResult target_energy(const std::vector<double>& cg, const std::vector<double>& cd,
                           const std::array<double, 2>& target, int n_g = 7, int n_d = 7, int derivative_order = 2);

}  // namespace mathnew
