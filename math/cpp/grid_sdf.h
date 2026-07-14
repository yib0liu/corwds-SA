#pragma once

#include <vector>

#include "math_vec.h"

namespace trajopt {

enum class SdfInterpMode { Bilinear = 0, Bicubic = 1 };

/**
 * Grid SDF matching math/grid_sdf.py:
 * - Bilinear: vertex samples (BilinearGridSDF)
 * - Bicubic: scipy RectBivariateSpline FITPACK knots/coeffs (BicubicGridSDF)
 */
struct GridSDF {
  SdfInterpMode mode = SdfInterpMode::Bilinear;

  // bilinear
  int n_rows = 0;
  int n_cols = 0;
  std::vector<double> vertex;  // row-major (n_rows, n_cols)
  std::vector<double> xs;
  std::vector<double> ys;

  // bicubic (FITPACK / RectBivariateSpline)
  int kx = 3;  // degree
  int ky = 3;
  int ncx = 0;
  int ncy = 0;
  std::vector<double> tx;
  std::vector<double> ty;
  std::vector<double> coeffs;  // C-order (ncx, ncy): c[i*ncy + j]

  double world_size = 0.0;

  static GridSDF from_bilinear(const std::vector<double>& vertex_flat, int n_rows, int n_cols,
                               const std::vector<double>& xs_in, const std::vector<double>& ys_in,
                               double world_size_in);

  static GridSDF from_bicubic(const std::vector<double>& tx_in, const std::vector<double>& ty_in,
                              const std::vector<double>& coeffs_in, int kx_in, int ky_in,
                              double world_size_in);

  /** Deprecated alias → from_bilinear. */
  static GridSDF from_arrays(const std::vector<double>& vertex_flat, int n_rows, int n_cols,
                             const std::vector<double>& xs_in, const std::vector<double>& ys_in,
                             double world_size_in) {
    return from_bilinear(vertex_flat, n_rows, n_cols, xs_in, ys_in, world_size_in);
  }

  void eval(const Vec2& gamma, double& dist, Vec2& g, double& hxx, double& hxy, double& hyy) const;
  double distance(const Vec2& gamma) const;
  Vec2 grad(const Vec2& gamma) const;
  void hess(const Vec2& gamma, double& hxx, double& hxy, double& hyy) const;
};

}  // namespace trajopt
