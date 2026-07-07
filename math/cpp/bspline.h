#pragma once
#include <vector>

namespace trajopt {

std::vector<double> open_uniform_knots(int n_cp, int k);

int find_span(double u, int p, int n_cp, const std::vector<double>& U);

// Returns (max_deriv+1) x n_cp row-major: ders[d * n_cp + i]
void basis_ders(double u, int k, int n_cp, const std::vector<double>& U, int max_deriv,
                std::vector<double>& ders);

}  // namespace trajopt
