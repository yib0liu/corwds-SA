#include "bspline.h"
#include "quartic_coefficients.h"

#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

namespace mathnew {

BasisDerivatives basis_ders(double s, int max_deriv) {
    if (max_deriv < 0 || max_deriv > 3) {
        throw std::invalid_argument(
            "Expected max_deriv in {0,1,2,3}, got " + std::to_string(max_deriv));
    }
    if (!std::isfinite(s) || s < 0.0 || s > 1.0) {
        std::ostringstream message;
        message << "Expected finite s in [0,1], got "
                << std::setprecision(std::numeric_limits<double>::max_digits10) << s;
        throw std::invalid_argument(message.str());
    }

    const int span = s < 0.25 ? 0 : s < 0.5 ? 1 : s < 0.75 ? 2 : 3;
    const double u = 4.0*s - span;
    const double v = 1.0 - u;

    // Local powers avoid subtracting large global-polynomial terms near 1.
    // coefficients[span][j] = (a0,a1,a2,a3) for N_{span+j}(s) in u=4s-span.
    constexpr double coefficients[4][4][4] = {
        {
            {1.0, -3.0, 3.0, -1.0},
            {0.0, 3.0, -9.0/2.0, 7.0/4.0},
            {0.0, 0.0, 3.0/2.0, -11.0/12.0},
            {0.0, 0.0, 0.0, 1.0/6.0},
        },
        {
            {1.0/4.0, -3.0/4.0, 3.0/4.0, -1.0/4.0},
            {7.0/12.0, 1.0/4.0, -5.0/4.0, 7.0/12.0},
            {1.0/6.0, 1.0/2.0, 1.0/2.0, -1.0/2.0},
            {0.0, 0.0, 0.0, 1.0/6.0},
        },
        {
            {1.0/6.0, -1.0/2.0, 1.0/2.0, -1.0/6.0},
            {2.0/3.0, 0.0, -1.0, 1.0/2.0},
            {1.0/6.0, 1.0/2.0, 1.0/2.0, -7.0/12.0},
            {0.0, 0.0, 0.0, 1.0/4.0},
        },
        {
            {1.0/6.0, -1.0/2.0, 1.0/2.0, -1.0/6.0},
            {7.0/12.0, -1.0/4.0, -5.0/4.0, 11.0/12.0},
            {1.0/4.0, 3.0/4.0, 3.0/4.0, -7.0/4.0},
            {0.0, 0.0, 0.0, 1.0},
        },
    };

    BasisDerivatives result{};
    for (int j = 0; j < 4; ++j) {
        const auto& a = coefficients[span][j];
        result[0][span+j] = ((a[3]*u + a[2])*u + a[1])*u + a[0];
        if (max_deriv >= 1) {
            result[1][span+j] = 4.0*((3.0*a[3]*u + 2.0*a[2])*u + a[1]);
        }
        if (max_deriv >= 2) {
            result[2][span+j] = 16.0*(6.0*a[3]*u + 2.0*a[2]);
        }
        if (max_deriv >= 3) {
            result[3][span+j] = 384.0*a[3];
        }
    }

    // Factored vanishing weights preserve nonnegativity near span boundaries
    // and give exactly e0/e6 at the clamped endpoints, without renormalization.
    result[0][span] = coefficients[span][0][0]*v*v*v;
    if (span == 3) {
        result[0][4] = v*v*(1.5 - (11.0/12.0)*v);
        result[0][5] = v*(3.0 + v*(-4.5 + 1.75*v));
    }
    return result;
}

std::vector<double> basis_derivative(double s, int n, int k, int derivative) {
    if (!((n == 7 && k == 4) || (n >= 5 && n <= 15 && k == 5)))
        throw std::invalid_argument("Supported: (n=7,k=4) or (n=5..15,k=5); got n=" +
                                    std::to_string(n) + ", k=" + std::to_string(k));
    if (derivative < 0 || derivative >= k)
        throw std::invalid_argument("Expected derivative in 0.." + std::to_string(k-1) +
                                    ", got " + std::to_string(derivative));
    if (!std::isfinite(s) || s < 0. || s > 1.)
        throw std::invalid_argument("Expected finite s in [0,1], got " + std::to_string(s));
    if (k == 4) {
        const auto values = basis_ders(s, derivative)[derivative];
        return {values.begin(), values.end()};
    }
    std::vector<double> result(n, 0.);
    if (derivative == 0 && (s == 0. || s == 1.)) {
        result[s == 0. ? 0 : n-1] = 1.;
        return result;
    }
    const int spans = n - k + 1;
    int span = 0;
    while (span < spans-1 && s >= double(span+1)/spans) ++span;
    const double u = spans*s - span;
    const int offset = (n-5)*(n-4)/2;
    const auto& coefficients = quartic_coefficients[offset+span];
    for (int i = 0; i < k; ++i) {
        double value = 0.;
        for (int power = k-1; power >= derivative; --power) {
            double coefficient = coefficients[i][power];
            for (int d = 0; d < derivative; ++d) coefficient *= (power-d)*spans;
            value = value*u + coefficient;
        }
        result[span+i] = value;
    }
    return result;
}

}  // namespace mathnew
