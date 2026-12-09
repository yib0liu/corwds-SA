#pragma once

#include <array>
#include <vector>

namespace mathnew {

struct EnergyResult {
    double value = 0.0;
    std::vector<double> gradient;
    std::vector<double> hessian;
};

// cg contains 2*n_g interleaved planar coordinates; cd contains n_d scalars.
// Full control order: (P0x,P0y,...,P_last_x,P_last_y,d0,...,d_last).
// Gradient size D=2*n_g+n_d; row-major Hessian size D*D.
// samples >= 2 includes s=0 and s=1, giving samples-1 segments.
// Sum of squared chord lengths; zero segments are valid, Hessian is constant.
EnergyResult squared_length_energy(const std::vector<double>& cg, const std::vector<double>& cd,
                                   int samples, int n_g = 7, int n_d = 7, int k = 5);
// A zero segment makes the requested derivatives undefined and raises an error.
EnergyResult length_energy(const std::vector<double>& cg, const std::vector<double>& cd,
                           int samples, int n_g = 7, int n_d = 7, int k = 5);
// Independent smooth approximation; epsilon is a positive spatial length per chord.
EnergyResult smooth_length_energy(const std::vector<double>& cg, const std::vector<double>& cd,
                                  int samples, double epsilon, int n_g = 7, int n_d = 7, int k = 5);
EnergyResult target_energy(const std::vector<double>& cg, const std::vector<double>& cd,
                           const std::array<double, 2>& target, int n_g = 7, int n_d = 7);

}  // namespace mathnew
