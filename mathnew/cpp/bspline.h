#pragma once

#include <array>
#include <vector>

namespace mathnew {

using Basis = std::array<double, 7>;
using BasisDerivatives = std::array<Basis, 4>;

// Fixed cubic basis with knots [0,0,0,0,1/4,1/2,3/4,1,1,1,1].
// Row r contains d^r N_i(s)/ds^r, for r <= max_deriv; other rows are zero.
// Internal knots select the right polynomial, and s=1 selects the left one.
// Throws std::invalid_argument for s outside [0,1], nonfinite s, or
// max_deriv outside {0,1,2,3}. No argument is clamped.
BasisDerivatives basis_ders(double s, int max_deriv = 3);

// Same configurations as src/bspline.py: 5<=n<=15, k=4 or k=5.
// Evaluate one derivative (0<=derivative<k) from explicit polynomial tables.
std::vector<double> basis_derivative(double s, int n, int k, int derivative = 0);

std::vector<std::vector<double>> basis_ders(double s, int n, int k, int max_deriv);

}  // namespace mathnew
