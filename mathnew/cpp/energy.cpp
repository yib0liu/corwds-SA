#include "energy.h"
#include "bspline.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace mathnew {

EnergyResult squared_length_energy(const std::vector<double>& cg, const std::vector<double>& cd,
                                   int samples, int n_g, int n_d, int k) {
    if (samples < 2)
        throw std::invalid_argument("Expected samples >= 2, got " + std::to_string(samples));
    if (n_g < 1 || cg.size() != static_cast<size_t>(2*n_g) ||
        n_d < 0 || cd.size() != static_cast<size_t>(n_d))
        throw std::invalid_argument("Expected c_g/c_d sizes " + std::to_string(2*n_g) + "/" +
                                    std::to_string(n_d) + ", got " + std::to_string(cg.size()) + "/" + std::to_string(cd.size()));
    const int dimension = 2*n_g+n_d;
    EnergyResult result{0., std::vector<double>(dimension, 0.),
                        std::vector<double>(dimension*dimension, 0.)};
    auto previous = basis_derivative(0., n_g, k);
    for (int j = 1; j < samples; ++j) {
        const auto current = basis_derivative(double(j)/(samples-1), n_g, k);
        std::vector<double> b(n_g, 0.);
        double dx = 0., dy = 0.;
        // Enforce sum b_i = 0 so translated constant curves stay exact.
        for (int i = 1; i < n_g; ++i) {
            b[i] = current[i] - previous[i];
            b[0] -= b[i];
            dx += b[i]*(cg[2*i] - cg[0]);
            dy += b[i]*(cg[2*i+1] - cg[1]);
        }
        if (!std::isfinite(dx) || !std::isfinite(dy))
            throw std::invalid_argument("Expected finite chord displacement at segment " + std::to_string(j));
        result.value += dx*dx + dy*dy;
        for (int i = 0; i < n_g; ++i) {
            result.gradient[2*i] += 2*b[i]*dx;
            result.gradient[2*i+1] += 2*b[i]*dy;
            for (int h = 0; h < n_g; ++h)
                for (int a = 0; a < 2; ++a)
                    result.hessian[(2*i+a)*dimension+2*h+a] += 2*b[i]*b[h];
        }
        previous = current;
    }
    if (!std::isfinite(result.value))
        throw std::overflow_error("Squared length energy exceeds float64 range");
    for (double entry : result.gradient)
        if (!std::isfinite(entry))
            throw std::overflow_error("Squared length gradient exceeds float64 range");
    return result;
}

EnergyResult length_energy(const std::vector<double>& cg, const std::vector<double>& cd,
                           int samples, int n_g, int n_d, int k) {
    if (samples < 2)
        throw std::invalid_argument("Expected samples >= 2, got " + std::to_string(samples));

    if (n_g < 1 || cg.size() != static_cast<size_t>(2*n_g) ||
        n_d < 0 || cd.size() != static_cast<size_t>(n_d))
        throw std::invalid_argument("Expected c_g/c_d sizes " + std::to_string(2*n_g) + "/" +
                                    std::to_string(n_d) + ", got " + std::to_string(cg.size()) + "/" + std::to_string(cd.size()));
    const int dimension = 2*n_g+n_d;
    EnergyResult result{0., std::vector<double>(dimension, 0.),
                        std::vector<double>(dimension*dimension, 0.)};
    auto previous = basis_derivative(0.0, n_g, k);
    for (int j = 1; j < samples; ++j) {
        const auto current = basis_derivative(double(j) / (samples - 1), n_g, k);
        std::vector<double> b(n_g, 0.);
        double dx = 0.0, dy = 0.0;
        // sum b_i = 0: subtract a common origin so constant curves stay exact.
        for (int i = 1; i < n_g; ++i) {
            b[i] = current[i] - previous[i];
            b[0] -= b[i];
            dx += b[i] * (cg[2*i] - cg[0]);
            dy += b[i] * (cg[2*i+1] - cg[1]);
        }
        const double length = std::hypot(dx, dy);
        if (!std::isfinite(length) || length == 0.0)
            throw std::invalid_argument(
                "Length derivatives require finite positive segment length; segment " +
                std::to_string(j) + " has length " + std::to_string(length));

        result.value += length;
        const double ux = dx / length, uy = dy / length;
        // In 2D, I-u*u^T = v*v^T with v=(-uy,ux); avoids 1-ux*ux cancellation.
        const double curvature[2][2] = {
            {uy*uy / length, -ux*uy / length},
            {-ux*uy / length, ux*ux / length},
        };
        for (int i = 0; i < n_g; ++i) {
            result.gradient[2*i] += b[i] * ux;
            result.gradient[2*i+1] += b[i] * uy;
            for (int h = 0; h < n_g; ++h)
                for (int a = 0; a < 2; ++a)
                    for (int c = 0; c < 2; ++c)
                        result.hessian[(2*i+a)*dimension + 2*h+c] += b[i]*b[h]*curvature[a][c];
        }
        previous = current;
    }
    // Extremely small or large geometry can exceed float64 derivative/value range.
    if (!std::isfinite(result.value))
        throw std::overflow_error("Length energy exceeds float64 range");
    for (double entry : result.hessian)
        if (!std::isfinite(entry))
            throw std::overflow_error("Length Hessian exceeds float64 range");
    return result;
}

EnergyResult smooth_length_energy(const std::vector<double>& cg, const std::vector<double>& cd,
                                  int samples, double epsilon, int n_g, int n_d, int k) {
    if (samples < 2)
        throw std::invalid_argument("Expected samples >= 2, got " + std::to_string(samples));
    if (!std::isfinite(epsilon) || epsilon <= 0.)
        throw std::invalid_argument("Expected finite epsilon > 0, got " + std::to_string(epsilon));
    if (n_g < 1 || cg.size() != static_cast<size_t>(2*n_g) ||
        n_d < 0 || cd.size() != static_cast<size_t>(n_d))
        throw std::invalid_argument("Expected c_g/c_d sizes " + std::to_string(2*n_g) + "/" +
                                    std::to_string(n_d) + ", got " + std::to_string(cg.size()) + "/" + std::to_string(cd.size()));
    const int dimension = 2*n_g+n_d;
    EnergyResult result{0., std::vector<double>(dimension, 0.),
                        std::vector<double>(dimension*dimension, 0.)};
    auto previous = basis_derivative(0., n_g, k);
    for (int j = 1; j < samples; ++j) {
        const auto current = basis_derivative(double(j)/(samples-1), n_g, k);
        std::vector<double> b(n_g, 0.);
        double dx = 0., dy = 0.;
        for (int i = 1; i < n_g; ++i) {
            b[i] = current[i] - previous[i];
            b[0] -= b[i];
            dx += b[i]*(cg[2*i] - cg[0]);
            dy += b[i]*(cg[2*i+1] - cg[1]);
        }
        const double length = std::hypot(dx, dy), q = std::hypot(length, epsilon);
        if (!std::isfinite(q))
            throw std::invalid_argument("Expected finite smoothed segment length, got " + std::to_string(q));
        // Rationalized q-epsilon avoids subtracting nearly equal numbers.
        result.value += length*(length/q)/(1.+epsilon/q);
        const double ux = dx/q, uy = dy/q, e = epsilon/q;
        const double curvature[2][2] = {
            {(uy*uy+e*e)/q, -ux*uy/q},
            {-ux*uy/q, (ux*ux+e*e)/q},
        };
        for (int i = 0; i < n_g; ++i) {
            result.gradient[2*i] += b[i]*ux;
            result.gradient[2*i+1] += b[i]*uy;
            for (int h = 0; h < n_g; ++h)
                for (int a = 0; a < 2; ++a)
                    for (int c = 0; c < 2; ++c)
                        result.hessian[(2*i+a)*dimension+2*h+c] += b[i]*b[h]*curvature[a][c];
        }
        previous = current;
    }
    if (!std::isfinite(result.value))
        throw std::overflow_error("Smoothed length energy exceeds float64 range");
    for (double entry : result.hessian)
        if (!std::isfinite(entry))
            throw std::overflow_error("Smoothed length Hessian exceeds float64 range");
    return result;
}

EnergyResult target_energy(const std::vector<double>& cg, const std::vector<double>& cd,
                           const std::array<double, 2>& target, int n_g, int n_d) {
    if (n_g < 1 || cg.size() != static_cast<size_t>(2*n_g) ||
        n_d < 0 || cd.size() != static_cast<size_t>(n_d))
        throw std::invalid_argument("Expected c_g/c_d sizes " + std::to_string(2*n_g) + "/" +
                                    std::to_string(n_d) + ", got " + std::to_string(cg.size()) + "/" + std::to_string(cd.size()));
    const int dimension = 2*n_g+n_d;
    EnergyResult result{0., std::vector<double>(dimension, 0.),
                        std::vector<double>(dimension*dimension, 0.)};
    for (int a = 0; a < 2; ++a) {
        const double difference = cg[2*(n_g-1)+a] - target[a];
        if (!std::isfinite(difference))
            throw std::invalid_argument("Expected finite target residual, got " + std::to_string(difference));
        result.value += 0.5 * difference * difference;
        result.gradient[2*(n_g-1)+a] = difference;
        result.hessian[(2*(n_g-1)+a)*dimension + 2*(n_g-1)+a] = 1.0;
    }
    if (!std::isfinite(result.value))
        throw std::overflow_error("Target energy exceeds float64 range");
    return result;
}

}  // namespace mathnew
