#pragma once

#include <array>
#include <vector>

namespace mathnew {

struct EnergyResult {
    double value = 0.0;
    std::vector<double> gradient;
    std::vector<double> hessian;
};

// cg contains interleaved planar coordinates. n_g=cg.size()/2, n_d=cd.size().
// Full control order: (P0x,P0y,...,P_last_x,P_last_y,d0,...,d_last).
// Gradient size D=2*n_g+n_d; row-major Hessian size D*D.
// samples >= 2 includes s=0 and s=1, giving samples-1 segments.
// A zero segment makes the requested derivatives undefined and raises an error.
EnergyResult length_energy(const std::vector<double>& cg, const std::vector<double>& cd,
                           int samples, int k = 4);
EnergyResult target_energy(const std::vector<double>& cg, const std::vector<double>& cd,
                           const std::array<double, 2>& target);

}  // namespace mathnew
