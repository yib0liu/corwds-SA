#pragma once
#include <vector>
#include "energy.h"

namespace mathnew {
struct SparseEntry { int row, column; double value; };
struct PairEnergyResult {
    double value=0.;
    std::vector<double> gradient;
    std::vector<SparseEntry> hessian;
};

// Same physical-time samples for every agent. Returns exact control derivatives
// of the sampled IPC barrier; sparse entries include cross-agent blocks.
PairEnergyResult pair_collision_energy(const std::vector<double>& controls,
    double t1, int samples, double minimum_distance, double activation_distance,
    int n_g, int n_d, int k_g, int derivative_order);

// Restrict the same pair energy to one moving agent. Other positions are fixed
// during this block update, in (other agent, time sample, coordinate) order.
EnergyResult pair_collision_block_energy(const std::vector<double>& cg,
    const std::vector<double>& cd, const std::vector<double>& other_positions,
    double t1, int samples, double minimum_distance, double activation_distance,
    int n_g, int n_d, int k_g, int derivative_order);

// Continuous along the optimization step, at the same fixed physical times.
double pair_collision_step_size(const std::vector<double>& controls0,
    const std::vector<double>& controls1,double t1,int samples,double minimum_distance,
    int n_g,int n_d,int k_g,double fraction);

// One moving agent against cached fixed positions at the same time samples.
double pair_collision_block_step_size(const std::vector<double>& cg0,const std::vector<double>& cd0,
    const std::vector<double>& cg1,const std::vector<double>& cd1,const std::vector<double>& other_positions,
    double t1,int samples,double minimum_distance,int n_g,int n_d,int k_g,double fraction);
}
