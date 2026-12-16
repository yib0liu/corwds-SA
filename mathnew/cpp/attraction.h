#pragma once
#include "pair_collision.h"
#include <array>
namespace mathnew {
// Fixed unordered pairs and physical times; derivatives include cross-agent blocks.
PairEnergyResult attraction_energy(const std::vector<double>& controls,
    const std::vector<std::array<int,2>>& pairs, const std::vector<double>& times,
    double t1, double maximum_distance, int n_g, int n_d, int k_g, int derivative_order);
}
