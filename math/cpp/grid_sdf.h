#pragma once

#include <vector>

#include "math_vec.h"

namespace trajopt {

/** Piecewise-linear grid SDF (matches math/grid_sdf.py GridSDF). */
struct GridSDF {
  int n_plane_rows = 0;
  int n_plane_cols = 0;
  std::vector<double> planes;  // row-major (n_plane_rows, n_plane_cols, 3): a, bx, cy
  std::vector<double> xs;
  std::vector<double> ys;
  double world_size = 0.0;

  static GridSDF from_arrays(const std::vector<double>& planes_flat, int n_rows, int n_cols,
                             const std::vector<double>& xs_in, const std::vector<double>& ys_in,
                             double world_size_in);

  void cell_indices(const Vec2& gamma, int& i, int& j, double& x, double& y) const;
  double distance(const Vec2& gamma) const;
  Vec2 grad(const Vec2& gamma) const;
};

}  // namespace trajopt
