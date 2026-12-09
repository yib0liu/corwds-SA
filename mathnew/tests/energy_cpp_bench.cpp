// Benchmark bindings only. Native calls use unchanged math/cpp energy kernels.
// length_matched uses unchanged legacy basis + newly assembled norm derivatives;
// it is NOT a pre-existing legacy energy implementation.
#include <algorithm>
#include <cmath>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include "bspline.h"
#include "grad_hess_core.h"

namespace py = pybind11;
using Array = py::array_t<double, py::array::c_style>;

py::tuple outputs(double E, const std::vector<double>& g, const std::vector<double>& H,
                  double scale = 1.) {
    Array gradient(21), hessian(std::vector<py::ssize_t>{21,21});
    for (int i=0; i<21; ++i) gradient.mutable_data()[i] = scale*g[i];
    for (int i=0; i<441; ++i) hessian.mutable_data()[i] = scale*H[i];
    return py::make_tuple(scale*E, gradient, hessian);
}

PYBIND11_MODULE(_energy_cpp_bench, m) {
    m.def("length_native", [](Array controls, int samples) {
        std::vector<double> cg(controls.data(), controls.data()+14), nodes(samples);
        for (int j=0; j<samples; ++j) nodes[j] = double(j)/(samples-1);
        return outputs(trajopt::energy_length(cg,4,7,nodes),
                       trajopt::grad_length(cg,4,7,7,nodes),
                       trajopt::hess_length(cg,4,7,7,nodes));
    });
    m.def("target_native_half", [](Array controls, Array target) {
        std::vector<double> cg(controls.data(), controls.data()+14);
        const double x=target.data()[0], y=target.data()[1];
        return outputs(trajopt::energy_target(cg,4,7,x,y),
                       trajopt::grad_target(cg,4,7,7,x,y),
                       trajopt::hess_target(cg,4,7,7,x,y), .5);
    });
    m.def("length_matched", [](Array controls, int samples) {
        const auto U = trajopt::open_uniform_knots(7,4);
        std::vector<double> previous, current, g(21,0.), H(441,0.);
        trajopt::basis_ders(0.,4,7,U,0,previous);
        double E=0.;
        const double* cg=controls.data();
        for (int j=1; j<samples; ++j) {
            trajopt::basis_ders(double(j)/(samples-1),4,7,U,0,current);
            double b[7]{}, dx=0., dy=0.;
            for (int i=1; i<7; ++i) {
                b[i]=current[i]-previous[i]; b[0]-=b[i];
                dx+=b[i]*(cg[2*i]-cg[0]); dy+=b[i]*(cg[2*i+1]-cg[1]);
            }
            const double length=std::hypot(dx,dy), ux=dx/length, uy=dy/length;
            if (!(length>0.) || !std::isfinite(length)) throw py::value_error("Invalid fixture segment");
            E+=length;
            const double C[2][2]={{uy*uy/length,-ux*uy/length},{-ux*uy/length,ux*ux/length}};
            for (int i=0; i<7; ++i) {
                g[2*i]+=b[i]*ux; g[2*i+1]+=b[i]*uy;
                for (int h=0; h<7; ++h)
                    for (int a=0; a<2; ++a)
                        for (int c=0; c<2; ++c)
                            H[(2*i+a)*21+2*h+c]+=b[i]*b[h]*C[a][c];
            }
            previous=current;
        }
        return outputs(E,g,H);
    });
}
