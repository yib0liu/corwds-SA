#include "bspline.h"

#include <algorithm>
#include <cmath>

namespace trajopt {

std::vector<double> open_uniform_knots(int n_cp, int k) {
  const int inner = n_cp - k;
  std::vector<double> U(static_cast<size_t>(n_cp + k), 0.0);
  for (int i = n_cp; i < n_cp + k; ++i) U[static_cast<size_t>(i)] = 1.0;
  if (inner > 0) {
    for (int i = 1; i <= inner; ++i)
      U[static_cast<size_t>(k + i - 1)] = static_cast<double>(i) / static_cast<double>(inner + 1);
  }
  return U;
}

int find_span(double u, int p, int n_cp, const std::vector<double>& U) {
  constexpr double tol = 1e-10;
  const double u_lo = U[static_cast<size_t>(p)];
  const double u_hi = U[static_cast<size_t>(n_cp)];
  if (u <= u_lo + tol) return p;
  if (u >= u_hi - tol) return n_cp - 1;
  int low = p, high = n_cp;
  int mid = static_cast<int>(std::round((low + high) / 2.0 + tol));
  while (u < U[static_cast<size_t>(mid)] || u >= U[static_cast<size_t>(mid + 1)]) {
    if (u < U[static_cast<size_t>(mid)])
      high = mid;
    else
      low = mid;
    mid = (low + high) / 2;
  }
  return mid;
}

void basis_ders(double u, int k, int n_cp, const std::vector<double>& U, int max_deriv,
                std::vector<double>& ders) {
  const int p = k - 1;
  const int order = max_deriv + 1;
  ders.assign(static_cast<size_t>(order * n_cp), 0.0);
  // Domain [U[p], U[n_cp]] (unit interval for traj; world coords for FITPACK SDF)
  u = std::clamp(u, U[static_cast<size_t>(p)], U[static_cast<size_t>(n_cp)]);
  const int span = find_span(u, p, n_cp, U);

  std::vector<double> ndu(static_cast<size_t>((p + 1) * (p + 1)), 0.0);
  auto NDU = [&](int i, int j) -> double& { return ndu[static_cast<size_t>(i * (p + 1) + j)]; };
  NDU(0, 0) = 1.0;
  std::vector<double> left(p + 1), right(p + 1);
  for (int j = 1; j <= p; ++j) {
    left[static_cast<size_t>(j)] = u - U[static_cast<size_t>(span + 1 - j)];
    right[static_cast<size_t>(j)] = U[static_cast<size_t>(span + j)] - u;
    double saved = 0.0;
    for (int r = 0; r < j; ++r) {
      NDU(j, r) = right[static_cast<size_t>(r + 1)] + left[static_cast<size_t>(j - r)];
      const double temp = NDU(r, j - 1) / NDU(j, r);
      NDU(r, j) = saved + right[static_cast<size_t>(r + 1)] * temp;
      saved = left[static_cast<size_t>(j - r)] * temp;
    }
    NDU(j, j) = saved;
  }

  std::vector<double> local_ders(static_cast<size_t>(order * (p + 1)), 0.0);
  auto LD = [&](int d, int j) -> double& {
    return local_ders[static_cast<size_t>(d * (p + 1) + j)];
  };
  for (int j = 0; j <= p; ++j) LD(0, j) = NDU(j, p);

  std::vector<double> a0(p + 1, 0.0), a1(p + 1, 0.0);
  for (int r = 0; r <= p; ++r) {
    double* s1 = a0.data();
    double* s2 = a1.data();
    s1[0] = 1.0;
    for (int d = 1; d <= max_deriv; ++d) {
      double dd = 0.0;
      const int rk = r - d;
      const int pk = p - d;
      if (r >= d) {
        s2[0] = s1[0] / NDU(pk + 1, rk);
        dd = s2[0] * NDU(rk, pk);
      }
      const int j1 = std::max(1, -rk);
      const int j2 = std::min(d - 1, p - r);
      for (int j = j1; j <= j2; ++j) {
        s2[j] = (s1[j] - s1[j - 1]) / NDU(pk + 1, rk + j);
        dd += s2[j] * NDU(rk + j, pk);
      }
      if (r <= pk) {
        s2[d] = -s1[d - 1] / NDU(pk + 1, r);
        dd += s2[d] * NDU(r, pk);
      }
      LD(d, r) = dd;
      std::swap(s1, s2);
    }
  }

  double rfac = static_cast<double>(p);
  for (int d = 1; d <= max_deriv; ++d) {
    for (int j = 0; j <= p; ++j) LD(d, j) *= rfac;
    rfac *= static_cast<double>(p - d);
  }

  for (int j = 0; j <= p; ++j) {
    const int cp = span - p + j;
    if (cp < 0 || cp >= n_cp) continue;
    for (int d = 0; d < order; ++d) ders[static_cast<size_t>(d * n_cp + cp)] = LD(d, j);
  }
}

}  // namespace trajopt
