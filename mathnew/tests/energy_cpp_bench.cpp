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
    const int D=g.size();
    Array gradient(D), hessian(std::vector<py::ssize_t>{D,D});
    for (int i=0; i<D; ++i) gradient.mutable_data()[i] = scale*g[i];
    for (int i=0; i<D*D; ++i) hessian.mutable_data()[i] = scale*H[i];
    return py::make_tuple(scale*E, gradient, hessian);
}

PYBIND11_MODULE(_energy_cpp_bench, m) {
    m.def("speed_native", [](Array controls, Array time_controls, double duration,
                              int samples, double v_max, double beta, int ng, int nd, int kg, int kd) {
        std::vector<double> cg(controls.data(), controls.data()+2*ng);
        std::vector<double> cd(time_controls.data(), time_controls.data()+nd), nodes(samples);
        for (int j=0; j<samples; ++j) nodes[j] = duration*(double(j)/(samples-1));
        // Select the configured legacy box model; invoke its existing kernels unchanged.
        trajopt::set_vel_b1(false, 100.);
        return outputs(trajopt::energy_velocity(cg,cd,kg,ng,kd,nd,duration,nodes,trajopt::ReparamSpline,v_max,beta,1e-12),
                       trajopt::grad_velocity(cg,cd,kg,ng,kd,nd,duration,nodes,trajopt::ReparamSpline,v_max,beta,1e-12),
                       trajopt::hess_velocity(cg,cd,kg,ng,kd,nd,duration,nodes,trajopt::ReparamSpline,v_max,beta,1e-12));
    });
    m.def("length_native", [](Array controls, int samples, int ng, int nd, int k) {
        std::vector<double> cg(controls.data(), controls.data()+2*ng), nodes(samples);
        for (int j=0; j<samples; ++j) nodes[j] = double(j)/(samples-1);
        return outputs(trajopt::energy_length(cg,k,ng,nodes),
                       trajopt::grad_length(cg,k,ng,nd,nodes),
                       trajopt::hess_length(cg,k,ng,nd,nodes));
    });
    m.def("target_native_half", [](Array controls, Array target, int ng, int nd, int k) {
        std::vector<double> cg(controls.data(), controls.data()+2*ng);
        const double x=target.data()[0], y=target.data()[1];
        return outputs(trajopt::energy_target(cg,k,ng,x,y),
                       trajopt::grad_target(cg,k,ng,nd,x,y),
                       trajopt::hess_target(cg,k,ng,nd,x,y), .5);
    });
    m.def("length_matched", [](Array controls, int samples, int ng, int nd, int k) {
        const auto U = trajopt::open_uniform_knots(ng,k);
        const int D=2*ng+nd;
        std::vector<double> previous, current, g(D,0.), H(D*D,0.);
        trajopt::basis_ders(0.,k,ng,U,0,previous);
        double E=0.;
        const double* cg=controls.data();
        for (int j=1; j<samples; ++j) {
            trajopt::basis_ders(double(j)/(samples-1),k,ng,U,0,current);
            std::vector<double> b(ng,0.);
            double dx=0., dy=0.;
            for (int i=1; i<ng; ++i) {
                b[i]=current[i]-previous[i]; b[0]-=b[i];
                dx+=b[i]*(cg[2*i]-cg[0]); dy+=b[i]*(cg[2*i+1]-cg[1]);
            }
            const double length=std::hypot(dx,dy), ux=dx/length, uy=dy/length;
            if (!(length>0.) || !std::isfinite(length)) throw py::value_error("Invalid fixture segment");
            E+=length;
            const double C[2][2]={{uy*uy/length,-ux*uy/length},{-ux*uy/length,ux*ux/length}};
            for (int i=0; i<ng; ++i) {
                g[2*i]+=b[i]*ux; g[2*i+1]+=b[i]*uy;
                for (int h=0; h<ng; ++h)
                    for (int a=0; a<2; ++a)
                        for (int c=0; c<2; ++c)
                            H[(2*i+a)*D+2*h+c]+=b[i]*b[h]*C[a][c];
            }
            previous=current;
        }
        return outputs(E,g,H);
    });
}
