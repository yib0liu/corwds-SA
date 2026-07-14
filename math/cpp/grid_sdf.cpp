#include "grid_sdf.h"

#include <algorithm>
#include <cmath>

#include "bspline.h"

namespace trajopt {

GridSDF GridSDF::from_bilinear(const std::vector<double>& vertex_flat, int n_rows, int n_cols,
                               const std::vector<double>& xs_in, const std::vector<double>& ys_in,
                               double world_size_in) {
  GridSDF sdf;
  sdf.mode = SdfInterpMode::Bilinear;
  sdf.n_rows = n_rows;
  sdf.n_cols = n_cols;
  sdf.vertex = vertex_flat;
  sdf.xs = xs_in;
  sdf.ys = ys_in;
  sdf.world_size = world_size_in;
  return sdf;
}

GridSDF GridSDF::from_bicubic(const std::vector<double>& tx_in, const std::vector<double>& ty_in,
                              const std::vector<double>& coeffs_in, int kx_in, int ky_in,
                              double world_size_in) {
  GridSDF sdf;
  sdf.mode = SdfInterpMode::Bicubic;
  sdf.kx = kx_in;
  sdf.ky = ky_in;
  sdf.tx = tx_in;
  sdf.ty = ty_in;
  sdf.ncx = static_cast<int>(tx_in.size()) - kx_in - 1;
  sdf.ncy = static_cast<int>(ty_in.size()) - ky_in - 1;
  sdf.coeffs = coeffs_in;
  sdf.world_size = world_size_in;
  return sdf;
}

static void bilinear_coefs(const GridSDF& sdf, const Vec2& gamma, int& ix0, int& iy0, double& tx,
                           double& ty, double& scale_x, double& scale_y, double& v00, double& v10,
                           double& v01, double& v11) {
  const double x = std::clamp(gamma.x, sdf.xs.front(), sdf.xs.back());
  const double y = std::clamp(gamma.y, sdf.ys.front(), sdf.ys.back());
  const double fx = (x - sdf.xs.front()) / (sdf.xs.back() - sdf.xs.front()) * (sdf.n_cols - 1);
  const double fy = (y - sdf.ys.front()) / (sdf.ys.back() - sdf.ys.front()) * (sdf.n_rows - 1);
  const double ix = std::clamp(fx, 0.0, static_cast<double>(sdf.n_cols) - 1.001);
  const double iy = std::clamp(fy, 0.0, static_cast<double>(sdf.n_rows) - 1.001);
  ix0 = static_cast<int>(std::floor(ix));
  iy0 = static_cast<int>(std::floor(iy));
  tx = ix - ix0;
  ty = iy - iy0;
  scale_x = (sdf.n_cols - 1) / (sdf.xs.back() - sdf.xs.front());
  scale_y = (sdf.n_rows - 1) / (sdf.ys.back() - sdf.ys.front());
  const auto at = [&](int r, int c) {
    return sdf.vertex[static_cast<size_t>(r * sdf.n_cols + c)];
  };
  v00 = at(iy0, ix0);
  v10 = at(iy0 + 1, ix0);
  v01 = at(iy0, ix0 + 1);
  v11 = at(iy0 + 1, ix0 + 1);
}

static void eval_bilinear(const GridSDF& sdf, const Vec2& gamma, double& dist, Vec2& g, double& hxx,
                          double& hxy, double& hyy) {
  int ix0 = 0, iy0 = 0;
  double tx = 0, ty = 0, sx = 0, sy = 0, v00 = 0, v10 = 0, v01 = 0, v11 = 0;
  bilinear_coefs(sdf, gamma, ix0, iy0, tx, ty, sx, sy, v00, v10, v01, v11);
  dist = (1 - tx) * (1 - ty) * v00 + (1 - tx) * ty * v10 + tx * (1 - ty) * v01 + tx * ty * v11;
  const double cross = v11 - v01 - v10 + v00;
  g = {((v01 - v00) + ty * cross) * sx, ((v10 - v00) + tx * cross) * sy};
  hxx = 0.0;
  hyy = 0.0;
  hxy = cross * sx * sy;
}

static void eval_bicubic(const GridSDF& sdf, const Vec2& gamma, double& dist, Vec2& g, double& hxx,
                         double& hxy, double& hyy) {
  // Project k_order convention: k = degree + 1 (matches trajopt::basis_ders)
  const int kox = sdf.kx + 1;
  const int koy = sdf.ky + 1;
  std::vector<double> bx, by;
  basis_ders(gamma.x, kox, sdf.ncx, sdf.tx, 2, bx);
  basis_ders(gamma.y, koy, sdf.ncy, sdf.ty, 2, by);
  const auto Bx = [&](int d, int i) { return bx[static_cast<size_t>(d * sdf.ncx + i)]; };
  const auto By = [&](int d, int j) { return by[static_cast<size_t>(d * sdf.ncy + j)]; };
  const auto C = [&](int i, int j) {
    return sdf.coeffs[static_cast<size_t>(i * sdf.ncy + j)];
  };

  dist = 0.0;
  double dx = 0.0, dy = 0.0, dxx = 0.0, dyy = 0.0, dxy = 0.0;
  for (int i = 0; i < sdf.ncx; ++i) {
    const double b0 = Bx(0, i), b1 = Bx(1, i), b2 = Bx(2, i);
    if (b0 == 0.0 && b1 == 0.0 && b2 == 0.0) continue;
    for (int j = 0; j < sdf.ncy; ++j) {
      const double c = C(i, j);
      if (c == 0.0) continue;
      const double c0 = By(0, j), c1 = By(1, j), c2 = By(2, j);
      dist += b0 * c * c0;
      dx += b1 * c * c0;
      dy += b0 * c * c1;
      dxx += b2 * c * c0;
      dyy += b0 * c * c2;
      dxy += b1 * c * c1;
    }
  }
  g = {dx, dy};
  hxx = dxx;
  hyy = dyy;
  hxy = dxy;
}

void GridSDF::eval(const Vec2& gamma, double& dist, Vec2& g, double& hxx, double& hxy,
                   double& hyy) const {
  if (mode == SdfInterpMode::Bicubic)
    eval_bicubic(*this, gamma, dist, g, hxx, hxy, hyy);
  else
    eval_bilinear(*this, gamma, dist, g, hxx, hxy, hyy);
}

double GridSDF::distance(const Vec2& gamma) const {
  double d = 0, hxx = 0, hxy = 0, hyy = 0;
  Vec2 g;
  eval(gamma, d, g, hxx, hxy, hyy);
  return d;
}

Vec2 GridSDF::grad(const Vec2& gamma) const {
  double d = 0, hxx = 0, hxy = 0, hyy = 0;
  Vec2 g;
  eval(gamma, d, g, hxx, hxy, hyy);
  return g;
}

void GridSDF::hess(const Vec2& gamma, double& hxx, double& hxy, double& hyy) const {
  double d = 0;
  Vec2 g;
  eval(gamma, d, g, hxx, hxy, hyy);
}

}  // namespace trajopt
