#include "grid_sdf.h"

#include <algorithm>
#include <cmath>

namespace trajopt {

GridSDF GridSDF::from_arrays(const std::vector<double>& planes_flat, int n_rows, int n_cols,
                             const std::vector<double>& xs_in, const std::vector<double>& ys_in,
                             double world_size_in) {
  GridSDF sdf;
  sdf.n_plane_rows = n_rows;
  sdf.n_plane_cols = n_cols;
  sdf.planes = planes_flat;
  sdf.xs = xs_in;
  sdf.ys = ys_in;
  sdf.world_size = world_size_in;
  return sdf;
}

void GridSDF::cell_indices(const Vec2& gamma, int& i, int& j, double& x, double& y) const {
  x = std::clamp(gamma.x, xs.front(), xs.back());
  y = std::clamp(gamma.y, ys.front(), ys.back());
  const auto j_it = std::upper_bound(xs.begin(), xs.end(), x);
  const auto i_it = std::upper_bound(ys.begin(), ys.end(), y);
  j = static_cast<int>(j_it - xs.begin()) - 1;
  i = static_cast<int>(i_it - ys.begin()) - 1;
  j = std::clamp(j, 0, n_plane_cols - 1);
  i = std::clamp(i, 0, n_plane_rows - 1);
}

double GridSDF::distance(const Vec2& gamma) const {
  int i = 0, j = 0;
  double x = 0.0, y = 0.0;
  cell_indices(gamma, i, j, x, y);
  const size_t base = static_cast<size_t>((i * n_plane_cols + j) * 3);
  return planes[base] + planes[base + 1] * x + planes[base + 2] * y;
}

Vec2 GridSDF::grad(const Vec2& gamma) const {
  int i = 0, j = 0;
  double x = 0.0, y = 0.0;
  cell_indices(gamma, i, j, x, y);
  const size_t base = static_cast<size_t>((i * n_plane_cols + j) * 3);
  return {planes[base + 1], planes[base + 2]};
}

}  // namespace trajopt
