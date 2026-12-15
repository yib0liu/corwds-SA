#include "energy.h"
#include "bspline.h"
#include "reparam_curve.h"
#include "cubic_coefficients.h"

#include <boost/multiprecision/cpp_bin_float.hpp>

#include <cmath>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace mathnew {

SDFSamples circle_sdf(const std::vector<double>& points, const std::vector<double>& centers,
                      double circle_radius, double beta) {
    if (points.size()%2 || centers.empty() || centers.size()%2 ||
        !std::isfinite(circle_radius) || circle_radius<=0. || !std::isfinite(beta) || beta<=0.)
        throw std::invalid_argument("Circle SDF requires planar points/centers and positive finite radius/beta");
    for(double c:centers) if(!std::isfinite(c)) throw std::invalid_argument("Nonfinite circle center");
    const size_t Q=points.size()/2, M=centers.size()/2;
    SDFSamples out{std::vector<double>(Q),std::vector<double>(2*Q),std::vector<double>(4*Q)};
    std::vector<double> rho(M),ux(M),uy(M),weights(M);
    for(size_t q=0;q<Q;++q) {
        double minimum=std::numeric_limits<double>::infinity();
        for(size_t m=0;m<M;++m) {
            const double dx=points[2*q]-centers[2*m], dy=points[2*q+1]-centers[2*m+1];
            rho[m]=std::hypot(dx,dy);
            if(!std::isfinite(rho[m]) || rho[m]<=0.)
                throw std::invalid_argument("Circle SDF derivatives require finite points away from circle centers");
            ux[m]=dx/rho[m];uy[m]=dy/rho[m];
            minimum=std::min(minimum,rho[m]-circle_radius);
        }
        double total=0.;
        for(size_t m=0;m<M;++m) {
            weights[m]=std::exp(-beta*((rho[m]-circle_radius)-minimum));total+=weights[m];
        }
        out.value[q]=minimum-std::log(total)/beta;
        double gx=0.,gy=0.,hxx=0.,hxy=0.,hyy=0.;
        for(size_t m=0;m<M;++m) {
            weights[m]/=total;gx+=weights[m]*ux[m];gy+=weights[m]*uy[m];
        }
        for(size_t m=0;m<M;++m) {
            const double a=weights[m], x=ux[m],y=uy[m],dx=x-gx,dy=y-gy;
            // Weighted centered products are the softmin covariance term.
            hxx+=a*(y*y/rho[m]-beta*dx*dx);
            hxy+=a*(-x*y/rho[m]-beta*dx*dy);
            hyy+=a*(x*x/rho[m]-beta*dy*dy);
        }
        out.gradient[2*q]=gx;out.gradient[2*q+1]=gy;
        out.hessian[4*q]=hxx;out.hessian[4*q+1]=hxy;
        out.hessian[4*q+2]=hxy;out.hessian[4*q+3]=hyy;
    }
    for(double v:out.value) if(!std::isfinite(v)) throw std::overflow_error("Nonfinite circle SDF");
    for(double v:out.hessian) if(!std::isfinite(v)) throw std::overflow_error("Nonfinite circle SDF Hessian");
    return out;
}

double circle_wall_step_size(const std::vector<double>& x0, const std::vector<double>& x1,
                             const std::vector<double>& centers, double circle_radius, double beta,
                             double radius, int samples, int n_g, int n_d, int k_g, double fraction) {
    const int D=2*n_g+n_d;
    if(n_g<5 || n_d<0 || D<=0 || x0.size()!=x1.size() || x0.size()%D || samples<2 ||
       !std::isfinite(radius) || radius<0. || !std::isfinite(fraction) || fraction<=0. || fraction>=1.)
        throw std::invalid_argument("Invalid sampled circle CCD controls, radius, samples or fraction");
    const size_t agents=x0.size()/D, Q=agents*samples;
    std::vector<double> points(2*Q,0.),motion(2*Q,0.),speed(Q);
    for(int q=0;q<samples;++q) {
        const auto N=basis_derivative(double(q)/(samples-1),n_g,k_g);
        for(size_t a=0;a<agents;++a) for(int i=0;i<n_g;++i) for(int c=0;c<2;++c) {
            const size_t p=2*(a*samples+q)+c;
            points[p]+=N[i]*x0[a*D+2*i+c];
            motion[p]+=N[i]*(x1[a*D+2*i+c]-x0[a*D+2*i+c]);
        }
    }
    for(size_t q=0;q<Q;++q) {
        speed[q]=std::hypot(motion[2*q],motion[2*q+1]);
        if(!std::isfinite(speed[q])) throw std::invalid_argument("Nonfinite sampled wall displacement");
    }
    // F is 1-Lipschitz and Hess(F) >= -beta I. Each sampled point moves
    // affinely, so both gap-|v|h and gap+grad(F).v*h-beta*|v|^2*h^2/2
    // are global lower bounds. The second permits motion away from a wall
    // even when the starting gap is too small for distance-only advancement.
    double alpha=0.;
    std::vector<double> trial(points.size());
    for(int iteration=0;iteration<100;++iteration) {
        for(size_t j=0;j<points.size();++j) trial[j]=points[j]+alpha*motion[j];
        const auto field=circle_sdf(trial,centers,circle_radius,beta);
        long double bound=std::numeric_limits<long double>::infinity();
        for(size_t q=0;q<Q;++q) {
            const double gap=field.value[q]-radius;
            if(gap<=0.) {
                if(alpha==0.) throw std::invalid_argument("Initial sampled circle wall gap must be positive");
                return fraction*alpha;
            }
            if(speed[q]>0.) {
                const long double slope=(long double)field.gradient[2*q]*motion[2*q]+(long double)field.gradient[2*q+1]*motion[2*q+1];
                const long double curvature=(long double)beta*speed[q]*speed[q];
                const long double root=std::hypot(slope,std::sqrt(2*curvature*gap));
                const long double quadratic=slope>=0. ? (slope+root)/curvature : 2*gap/(root-slope);
                bound=std::min(bound,std::max((long double)gap/speed[q],quadratic));
            }
        }
        if(bound>1.-alpha) return 1.;
        const double advance=fraction*bound;
        if(alpha+advance==alpha) return fraction*alpha;
        alpha+=advance;
    }
    return fraction*alpha;
}


std::array<double, 3> ipc_barrier(double d, double h, int derivative_order) {
    if (!std::isfinite(d) || d <= 0.)
        throw std::invalid_argument("IPC barrier gap must be finite and positive, got "+std::to_string(d));
    if (d >= h) return {0., 0., 0.};
    const double delta = d-h, log_ratio = std::log(d)-std::log(h);
    return {-delta*delta*log_ratio,
            derivative_order >= 1 ? -2*delta*log_ratio-delta*delta/d : 0.,
            derivative_order >= 2 ? -2*log_ratio-4*delta/d+(delta/d)*(delta/d) : 0.};
}

EnergyResult wall_energy(const std::vector<double>& cg, const std::vector<double>& cd,
                         const SDF& sdf, double radius, int samples,
                         double h, int n_g, int n_d, int k_g, int derivative_order) {
    if (samples<2 || n_d<0 || cg.size()!=size_t(2*n_g) || cd.size()!=size_t(n_d) ||
        derivative_order<0 || derivative_order>2 || !std::isfinite(radius) || radius<0. ||
        !std::isfinite(h) || h<=0.)
        throw std::invalid_argument("Invalid SDF wall controls, samples, radius or activation distance");
    std::vector<std::vector<double>> N;
    std::vector<double> points(2*samples,0.);
    for (int q=0; q<samples; ++q) {
        N.push_back(basis_derivative(double(q)/(samples-1),n_g,k_g));
        for (int i=0; i<n_g; ++i) for (int a=0; a<2; ++a)
            points[2*q+a]+=N.back()[i]*cg[2*i+a];
    }
    for (double x:points) if (!std::isfinite(x)) throw std::invalid_argument("Nonfinite SDF query position");
    const auto F=sdf(points);
    if (F.value.size()!=size_t(samples) || F.gradient.size()!=size_t(2*samples) || F.hessian.size()!=size_t(4*samples))
        throw std::invalid_argument("SDF must return F[Q], gradient[Q,2], Hessian[Q,2,2]");
    for (double x:F.gradient) if (!std::isfinite(x)) throw std::invalid_argument("Nonfinite SDF gradient");
    for (double x:F.hessian) if (!std::isfinite(x)) throw std::invalid_argument("Nonfinite SDF Hessian");
    const int D=2*n_g+n_d;
    EnergyResult result{0.,std::vector<double>(derivative_order>=1?D:0,0.),
                          std::vector<double>(derivative_order>=2?D*D:0,0.)};
    for (int q=0; q<samples; ++q) {
        const auto b=ipc_barrier(F.value[q]-radius,h,derivative_order);
        const double w=(q==0 || q==samples-1?.5:1.)/(samples-1);
        result.value+=w*b[0];
        for (int i=0; derivative_order>=1 && i<n_g; ++i) for (int a=0; a<2; ++a) {
            result.gradient[2*i+a]+=w*N[q][i]*b[1]*F.gradient[2*q+a];
            for (int j=0; derivative_order>=2 && j<n_g; ++j) for (int c=0; c<2; ++c)
                result.hessian[(2*i+a)*D+2*j+c]+=w*N[q][i]*N[q][j]*
                    (b[2]*F.gradient[2*q+a]*F.gradient[2*q+c]+b[1]*F.hessian[4*q+2*a+c]);
        }
    }
    if (!std::isfinite(result.value)) throw std::overflow_error("Nonfinite SDF wall energy");
    for (double x:result.gradient) if (!std::isfinite(x)) throw std::overflow_error("Nonfinite SDF wall gradient");
    for (double x:result.hessian) if (!std::isfinite(x)) throw std::overflow_error("Nonfinite SDF wall Hessian");
    return result;
}

namespace {

using RangeIntegral = std::array<long double, 21>; // E, four local gradients, 4x4 Hessian.

template <typename T>
T polynomial(const std::array<T, 4>& p, const T& u) {
    return ((p[3]*u+p[2])*u+p[1])*u+p[0];
}

// Both rules integrate the same analytic derivative integrands. Geometry-based
// subdivisions below resolve narrow peaks before estimating quadrature error.
constexpr long double gauss8_x[] = {
    -.960289856497536176L,-.796666477413626728L,-.525532409916328991L,-.18343464249564978L,
     .18343464249564978L,.525532409916328991L,.796666477413626728L,.960289856497536176L};
constexpr long double gauss8_w[] = {
    .101228536290376689L,.222381034453374343L,.313706645877887047L,.362683783378361768L,
    .362683783378361768L,.313706645877887047L,.222381034453374343L,.101228536290376689L};
constexpr long double gauss16_x[] = {
    -.989400934991649939L,-.9445750230732326L,-.865631202387831755L,-.755404408355002999L,
    -.617876244402643771L,-.45801677765722737L,-.281603550779258915L,-.0950125098376374544L,
     .0950125098376374544L,.281603550779258915L,.45801677765722737L,.617876244402643771L,
     .755404408355002999L,.865631202387831755L,.9445750230732326L,.989400934991649939L};
constexpr long double gauss16_w[] = {
    .0271524594117540374L,.0622535239386477063L,.0951585116824925914L,.12462897125553403L,
    .149595988816576764L,.169156519395002619L,.182603415044923612L,.189450610455068585L,
    .189450610455068585L,.182603415044923612L,.169156519395002619L,.149595988816576764L,
    .12462897125553403L,.0951585116824925914L,.0622535239386477063L,.0271524594117540374L};

template <typename Integrand>
RangeIntegral integrate_range(const Integrand& f, long double left, long double right,
                              long double absolute_density, long double relative_tolerance, int depth=0) {
    const long double half=(right-left)/2, middle=left+half;
    RangeIntegral low{}, high{};
    for (int q=0; q<8; ++q) {
        const auto v=f(middle+half*gauss8_x[q]);
        for (int j=0; j<21; ++j) low[j]+=half*gauss8_w[q]*v[j];
    }
    for (int q=0; q<16; ++q) {
        const auto v=f(middle+half*gauss16_x[q]);
        for (int j=0; j<21; ++j) high[j]+=half*gauss16_w[q]*v[j];
    }
    bool accepted=true;
    for (int j=0; j<21; ++j) {
        if (!std::isfinite(high[j])) throw std::overflow_error("Nonfinite time-range integral");
        if (std::abs(high[j]-low[j])>absolute_density*(right-left)+relative_tolerance*std::abs(high[j]))
            accepted=false;
    }
    if (accepted) return high;
    if (depth>=24 || middle==left || middle==right)
        throw std::runtime_error("Time-range quadrature failed to reach requested accuracy");
    auto first=integrate_range(f,left,middle,absolute_density,relative_tolerance,depth+1);
    const auto second=integrate_range(f,middle,right,absolute_density,relative_tolerance,depth+1);
    for (int j=0; j<21; ++j) first[j]+=second[j];
    return first;
}

} // namespace

EnergyResult time_range_energy(const std::vector<double>& cg, const std::vector<double>& cd,
                              double t1, int samples,
                              double activation_distance, int n_g, int n_d, int derivative_order,
                              double quadrature_rtol, double quadrature_atol) {
    if (derivative_order < 0 || derivative_order > 2)
        throw std::invalid_argument("Expected derivative_order in 0..2, got " + std::to_string(derivative_order));
    if (samples < 2 || !std::isfinite(t1) || t1 <= 0.)
        throw std::invalid_argument("Expected samples >= 2 and finite t1 > 0");
    if (!std::isfinite(activation_distance) || activation_distance <= 0.)
        throw std::invalid_argument("Expected positive finite activation distance, got " + std::to_string(activation_distance));
    if (n_g < 1 || cg.size() != size_t(2*n_g) || n_d < 5 || n_d > 15 || cd.size() != size_t(n_d))
        throw std::invalid_argument("Time-range energy control sizes disagree with n_g, n_d");
    if (!std::isfinite(quadrature_rtol) || quadrature_rtol<=0. ||
        !std::isfinite(quadrature_atol) || quadrature_atol<=0.)
        throw std::invalid_argument("Time-range quadrature tolerances must be finite and positive");
    for (double d:cd) if (!std::isfinite(d)) throw std::invalid_argument("Nonfinite time control");
    const int D = 2*n_g+n_d;
    EnergyResult result{0., std::vector<double>(derivative_order >= 1 ? D : 0, 0.),
                       std::vector<double>(derivative_order >= 2 ? D*D : 0, 0.)};
    const long double h=activation_distance;
    const int spans=n_d-3, offset=(n_d-5)*(n_d-2)/2;
    for (int span=0; span<spans; ++span) for (int side=0; side<2; ++side) {
        const auto& table=cubic_coefficients[offset+span];
        const auto& reverse_table=cubic_coefficients[offset+spans-1-span];
        // Accurate constants at narrow minima; quadrature itself stays long double.
        // Endpoint Horner evaluation can lose 1e-19 while a trial gap is 1e-13.
        using Quad=boost::multiprecision::cpp_bin_float_quad;
        std::array<Quad,4> controls{},p{},reverse{};
        for (int j=0; j<4; ++j) controls[j]=side==0 ? Quad(cd[span+j]) : Quad(1)-cd[span+j];
        for (int power=0; power<4; ++power) for (int j=1; j<4; ++j) {
            p[power]+=(controls[j]-controls[0])*table[j][power];
            reverse[power]+=(controls[3-j]-controls[3])*reverse_table[j][power];
        }
        p[0]+=controls[0]; reverse[0]+=controls[3];
        auto endpoint_gap=[&](long double u) {
            return (u<=.5L ? polynomial(p,Quad(u)) : polynomial(reverse,Quad(1)-u)).convert_to<long double>();
        };
        std::vector<long double> cuts{0.L,.5L,1.L};
        for (int reflected=0; reflected<2; ++reflected) {
            const auto& coeff=reflected?reverse:p;
            const Quad a=3*coeff[3], b=2*coeff[2], c=coeff[1], discriminant=b*b-4*a*c;
            auto add_root=[&](const Quad& root) {
                const long double u=(reflected?Quad(1)-root:root).convert_to<long double>();
                if (u>0 && u<1 && (reflected?u>.5L:u<=.5L)) cuts.push_back(u);
            };
            if (a==0) {if (b!=0) add_root(-c/b);}
            else if (discriminant>=0) {
                const Quad sqrt_discriminant=sqrt(discriminant);
                const Quad q=-Quad(.5)*(b+(b>=0?sqrt_discriminant:-sqrt_discriminant));
                add_root(q/a); if (q!=0) add_root(c/q);
            }
        }
        // The user's sample count seeds the mesh; it no longer limits coverage.
        for (int q=1; q<samples-1; ++q) {
            const long double u=(long double)q*spans/(samples-1)-span;
            if (u>0 && u<1) cuts.push_back(u);
        }
        std::sort(cuts.begin(),cuts.end());
        cuts.erase(std::unique(cuts.begin(),cuts.end()),cuts.end());
        for (long double u:cuts) if (!(endpoint_gap(u)>0) || !std::isfinite(endpoint_gap(u)))
            throw std::invalid_argument("Time-range barrier requires a positive gap over the entire time interval");
        std::array<long double,4> centered{};
        long double anchor=0;
        bool reflected=false;
        // Integrate in distance from the minimum, including the Gauss nodes.
        // Forming u near 1 and then subtracting the anchor loses tiny offsets.
        auto gap=[&](long double z) {return polynomial(centered,z);};
        auto integrand=[&](long double z) {
            RangeIntegral v{};
            const long double d=gap(z);
            if (!(d>0)) throw std::invalid_argument("Nonpositive time-range gap during quadrature");
            if (d>=h) return v;
            const long double delta=d-h, log_ratio=std::log(d/h), weight=(long double)t1/spans;
            const long double first=(-2*delta*log_ratio-delta*delta/d)*weight*(side==0?1:-1);
            const long double second=(-2*log_ratio-4*delta/d+(delta/d)*(delta/d))*weight;
            v[0]=-delta*delta*log_ratio*weight;
            long double T[4]{};
            const auto& coeff=reflected?reverse_table:table;
            const long double x=reflected?(1-anchor)-z:anchor+z;
            long double sum=0;
            for (int j=1; j<4; ++j) {
                const long double value=((coeff[j][3]*x+coeff[j][2])*x+coeff[j][1])*x+coeff[j][0];
                T[reflected?3-j:j]=value;sum+=value;
            }
            T[reflected?3:0]=1-sum;
            for (int j=0; j<4; ++j) {
                v[1+j]=first*T[j];
                for (int k=0; k<4; ++k) v[5+4*j+k]=second*T[j]*T[k];
            }
            return v;
        };
        RangeIntegral integrated{};
        for (size_t interval=1; interval<cuts.size(); ++interval) {
            const long double left=cuts[interval-1], right=cuts[interval];
            reflected=(left+right)/2>.5L;
            const auto& coeff=reflected?reverse:p;
            const long double dl=polynomial(coeff,reflected?Quad(1)-left:Quad(left)).convert_to<long double>();
            const long double dr=polynomial(coeff,reflected?Quad(1)-right:Quad(right)).convert_to<long double>();
            if (dl<=0 || dr<=0)
                throw std::invalid_argument("Nonpositive time-range gap at an interval endpoint");
            const long double minimum=std::min(dl,dr), maximum=std::max(dl,dr);
            if (minimum>=h) continue;
            anchor=dl<=dr?left:right;
            const Quad x=reflected?Quad(1)-anchor:Quad(anchor);
            centered[0]=polynomial(coeff,x).convert_to<long double>();
            centered[1]=((coeff[1]+x*(2*coeff[2]+3*x*coeff[3]))*(reflected?-1:1)).convert_to<long double>();
            centered[2]=(coeff[2]+3*x*coeff[3]).convert_to<long double>();
            centered[3]=(coeff[3]*(reflected?-1:1)).convert_to<long double>();
            const bool increasing=dr>=dl;
            auto crossing=[&](long double level) {
                long double lo=left-anchor,hi=right-anchor;
                for (int iteration=0; iteration<80; ++iteration) {
                    const long double mid=lo+(hi-lo)/2;
                    if (mid==lo || mid==hi) break;
                    if ((gap(mid)<level)==increasing) lo=mid; else hi=mid;
                }
                return lo+(hi-lo)/2;
            };
            std::vector<long double> cells{left-anchor,right-anchor};
            if (maximum>h) cells[increasing?1:0]=crossing(h);
            // A peak narrower than either Gaussian rule is still resolved:
            // each active cell spans at most a factor two in boundary gap.
            for (long double level=2*minimum; level<std::min(h,maximum); level*=2)
                cells.push_back(crossing(level));
            std::sort(cells.begin(),cells.end());
            cells.erase(std::unique(cells.begin(),cells.end()),cells.end());
            for (size_t cell=1; cell<cells.size(); ++cell) {
                const auto value=integrate_range(integrand,cells[cell-1],cells[cell],
                                                 (long double)quadrature_atol/(2*spans),quadrature_rtol);
                for (int j=0; j<21; ++j) integrated[j]+=value[j];
            }
        }
        result.value+=(double)integrated[0];
        for (int j=0; derivative_order>=1 && j<4; ++j) {
            result.gradient[2*n_g+span+j]+=(double)integrated[1+j];
            for (int k=0; derivative_order>=2 && k<4; ++k)
                result.hessian[(2*n_g+span+j)*D+2*n_g+span+k]+=(double)integrated[5+4*j+k];
        }
    }
    if (!std::isfinite(result.value)) throw std::overflow_error("Nonfinite time-range barrier");
    for (double v : result.gradient)
        if (!std::isfinite(v)) throw std::overflow_error("Nonfinite time-range gradient");
    for (double v : result.hessian)
        if (!std::isfinite(v)) throw std::overflow_error("Nonfinite time-range Hessian");
    return result;
}

EnergyResult speed_energy(const std::vector<double>& cg, const std::vector<double>& cd,
                          double t1, int samples, double v_max,
                          int n_g, int n_d, int k_g, int k_d, int derivative_order) {
    if (derivative_order < 0 || derivative_order > 2)
        throw std::invalid_argument("Expected derivative_order in 0..2, got " + std::to_string(derivative_order));
    if (samples < 2)
        throw std::invalid_argument("Expected samples >= 2, got " + std::to_string(samples));
    if (!std::isfinite(t1) || t1 <= 0.)
        throw std::invalid_argument("Expected finite t1 > 0, got " + std::to_string(t1));
    if (!std::isfinite(v_max) || v_max <= 0.)
        throw std::invalid_argument("Expected finite v_max > 0, got " + std::to_string(v_max));
    if (!std::isfinite(v_max*v_max))
        throw std::overflow_error("Squared speed limit exceeds float64 range");
    if (n_g < 1 || cg.size() != static_cast<size_t>(2*n_g) ||
        n_d < 0 || cd.size() != static_cast<size_t>(n_d))
        throw std::invalid_argument("Expected c_g/c_d sizes " + std::to_string(2*n_g) + "/" +
                                    std::to_string(n_d) + ", got " + std::to_string(cg.size()) + "/" + std::to_string(cd.size()));
    const int D = 2*n_g+n_d;
    EnergyResult result{0., std::vector<double>(derivative_order >= 1 ? D : 0, 0.),
                       std::vector<double>(derivative_order >= 2 ? D*D : 0, 0.)};
    for (int q = 0; q < samples; ++q) {
        const double t = t1*(double(q)/(samples-1));
        const double w = (t1/(samples-1))*((q == 0 || q == samples-1) ? .5 : 1.);
        const auto [parameters, T] = time_spline(t, cd, t1, n_d, k_d);
        const auto [s, st] = parameters;
        // Share spatial basis and curve derivatives; only velocity enters this energy.
        const auto N1 = basis_derivative(s, n_g, k_g, 1);
        double gamma_s[2]{};
        for (int i = 0; i < n_g; ++i)
            for (int a = 0; a < 2; ++a) gamma_s[a] += N1[i]*cg[2*i+a];
        const double vx = gamma_s[0]*st, vy = gamma_s[1]*st;
        const double r = vx*vx + vy*vy - v_max*v_max;
        if (!std::isfinite(r))
            throw std::overflow_error("Squared speed residual is nonfinite at sample " + std::to_string(q));
        if (r <= 0.) continue;
        result.value += w*r*r*r/3.;
        if (derivative_order == 0) continue;
        const auto N2 = basis_derivative(s, n_g, k_g, 2);
        double gamma_ss[2]{}, gamma_sss[2]{};
        for (int i = 0; i < n_g; ++i)
            for (int a = 0; a < 2; ++a) gamma_ss[a] += N2[i]*cg[2*i+a];
        if (derivative_order >= 2) {
            const auto N3 = basis_derivative(s, n_g, k_g, 3);
            for (int i = 0; i < n_g; ++i)
                for (int a = 0; a < 2; ++a) gamma_sss[a] += N3[i]*cg[2*i+a];
        }
        std::vector<double> J(2*D, 0.);
        for (int i = 0; i < n_g; ++i)
            for (int a = 0; a < 2; ++a) J[a*D+2*i+a] = N1[i]*st;
        for (int j = 0; j < n_d; ++j)
            for (int a = 0; a < 2; ++a)
                J[a*D+2*n_g+j] = gamma_ss[a]*st*T[0][j]+gamma_s[a]*T[1][j];
        std::vector<double> Jv(D);
        for (int i = 0; i < D; ++i) Jv[i] = vx*J[i] + vy*J[D+i];
        for (int i = 0; i < D; ++i) {
            result.gradient[i] += 2*w*r*r*Jv[i];
            for (int j = 0; derivative_order >= 2 && j < D; ++j) {
                // Contract v_a * H(v_a) directly, without four dense curve Hessians.
                double vxH = 0., vyH = 0.;
                if (i >= 2*n_g && j >= 2*n_g) {
                    const int a = i-2*n_g, b = j-2*n_g;
                    const double TT = T[0][a]*T[0][b];
                    const double TtT = T[1][a]*T[0][b]+T[0][a]*T[1][b];
                    vxH = vx*(gamma_sss[0]*st*TT+gamma_ss[0]*TtT);
                    vyH = vy*(gamma_sss[1]*st*TT+gamma_ss[1]*TtT);
                } else if ((i < 2*n_g) != (j < 2*n_g)) {
                    const int spatial = i < 2*n_g ? i : j;
                    const int temporal = (i < 2*n_g ? j : i)-2*n_g;
                    const double mixed = N2[spatial/2]*st*T[0][temporal]+N1[spatial/2]*T[1][temporal];
                    if (spatial%2 == 0) vxH = vx*mixed;
                    else vyH = vy*mixed;
                }
                result.hessian[i*D+j] += 8*w*r*Jv[i]*Jv[j] + 2*w*r*r*(
                    J[i]*J[j] + J[D+i]*J[D+j] + vxH + vyH);
            }
        }
    }
    if (!std::isfinite(result.value))
        throw std::overflow_error("Speed energy exceeds float64 range");
    for (double entry : result.gradient)
        if (!std::isfinite(entry)) throw std::overflow_error("Speed gradient exceeds float64 range");
    for (double entry : result.hessian)
        if (!std::isfinite(entry)) throw std::overflow_error("Speed Hessian exceeds float64 range");
    return result;
}

EnergyResult reverse_energy(const std::vector<double>& cg, const std::vector<double>& cd,
                            double t1, int n_g, int n_d, int derivative_order) {
    if (!std::isfinite(t1) || t1 <= 0. || n_d < 5 || n_d > 15 || n_g < 1 ||
        cg.size() != size_t(2*n_g) || cd.size() != size_t(n_d) ||
        derivative_order < 0 || derivative_order > 2)
        throw std::invalid_argument("Invalid reverse energy duration, control sizes or derivative order");
    for (double d : cd) if (!std::isfinite(d)) throw std::invalid_argument("Nonfinite time control");
    const int D=2*n_g+n_d, spans=n_d-3, offset=(n_d-5)*(n_d-2)/2;
    EnergyResult result{0., std::vector<double>(derivative_order >= 1 ? D : 0, 0.),
                       std::vector<double>(derivative_order >= 2 ? D*D : 0, 0.)};
    constexpr long double nodes[]{-.861136311594052575224L, -.339981043584856264803L,
                                  .339981043584856264803L, .861136311594052575224L};
    constexpr long double weights[]{.347854845137453857373L, .652145154862546142627L,
                                    .652145154862546142627L, .347854845137453857373L};
    for (int span=0; span<spans; ++span) {
        const auto& table=cubic_coefficients[offset+span];
        long double controls[4]{}, poly[4]{};
        for (int j=1; j<4; ++j) {
            controls[j]=static_cast<long double>(cd[span+j])-cd[span];
            for (int power=1; power<4; ++power) poly[power]+=controls[j]*table[j][power];
        }
        const long double a=3*poly[3], b=2*poly[2], c=poly[1];
        std::vector<long double> cuts{0.L, 1.L};
        auto add_root=[&](long double root) {if (root>0.L && root<1.L) cuts.push_back(root);};
        if (a==0.L) {if (b!=0.L) add_root(-c/b);}
        else if (b*b-4*a*c>=0.L) {
            const long double q=-.5L*(b+std::copysign(std::sqrt(b*b-4*a*c), b));
            add_root(q/a);
            if (q!=0.L) add_root(c/q);
        }
        std::sort(cuts.begin(), cuts.end());
        cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
        for (size_t interval=1; interval<cuts.size(); ++interval) {
            const long double middle=(cuts[interval-1]+cuts[interval])/2;
            const long double half=(cuts[interval]-cuts[interval-1])/2;
            if ((a*middle+b)*middle+c>=0.L) continue;
            for (int q=0; q<4; ++q) {
                const long double u=middle+half*nodes[q], w=weights[q]*half*t1/spans;
                long double Tt[4]{}, rate=0.L;
                for (int j=1; j<4; ++j) {
                    Tt[j]=(table[j][1]+2*u*table[j][2]+3*u*u*table[j][3])*spans/t1;
                    Tt[0]-=Tt[j];
                    rate+=Tt[j]*controls[j];
                }
                result.value+=static_cast<double>(-w*rate*rate*rate/3);
                if (derivative_order==0) continue;
                for (int j=0; j<4; ++j) {
                    result.gradient[2*n_g+span+j]+=static_cast<double>(-w*rate*rate*Tt[j]);
                    if (derivative_order>=2) for (int h=0; h<4; ++h)
                        result.hessian[(2*n_g+span+j)*D+2*n_g+span+h]+=
                            static_cast<double>(-2*w*rate*Tt[j]*Tt[h]);
                }
            }
        }
    }
    if (!std::isfinite(result.value)) throw std::overflow_error("Nonfinite reverse energy");
    for (double v:result.gradient) if (!std::isfinite(v)) throw std::overflow_error("Nonfinite reverse gradient");
    for (double v:result.hessian) if (!std::isfinite(v)) throw std::overflow_error("Nonfinite reverse Hessian");
    return result;
}

EnergyResult squared_length_energy(const std::vector<double>& cg, const std::vector<double>& cd,
                                   int samples, int n_g, int n_d, int k, int derivative_order) {
    if (derivative_order < 0 || derivative_order > 2)
        throw std::invalid_argument("Expected derivative_order in 0..2, got " + std::to_string(derivative_order));
    if (samples < 2)
        throw std::invalid_argument("Expected samples >= 2, got " + std::to_string(samples));
    if (n_g < 1 || cg.size() != static_cast<size_t>(2*n_g) ||
        n_d < 0 || cd.size() != static_cast<size_t>(n_d))
        throw std::invalid_argument("Expected c_g/c_d sizes " + std::to_string(2*n_g) + "/" +
                                    std::to_string(n_d) + ", got " + std::to_string(cg.size()) + "/" + std::to_string(cd.size()));
    const int dimension = 2*n_g+n_d;
    EnergyResult result{0., std::vector<double>(derivative_order >= 1 ? dimension : 0, 0.),
                        std::vector<double>(derivative_order >= 2 ? dimension*dimension : 0, 0.)};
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
        for (int i = 0; derivative_order >= 1 && i < n_g; ++i) {
            result.gradient[2*i] += 2*b[i]*dx;
            result.gradient[2*i+1] += 2*b[i]*dy;
            for (int h = 0; derivative_order >= 2 && h < n_g; ++h)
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
                           const std::array<double, 2>& target, int n_g, int n_d, int derivative_order) {
    if (derivative_order < 0 || derivative_order > 2)
        throw std::invalid_argument("Expected derivative_order in 0..2, got " + std::to_string(derivative_order));
    if (n_g < 1 || cg.size() != static_cast<size_t>(2*n_g) ||
        n_d < 0 || cd.size() != static_cast<size_t>(n_d))
        throw std::invalid_argument("Expected c_g/c_d sizes " + std::to_string(2*n_g) + "/" +
                                    std::to_string(n_d) + ", got " + std::to_string(cg.size()) + "/" + std::to_string(cd.size()));
    const int dimension = 2*n_g+n_d;
    EnergyResult result{0., std::vector<double>(derivative_order >= 1 ? dimension : 0, 0.),
                        std::vector<double>(derivative_order >= 2 ? dimension*dimension : 0, 0.)};
    for (int a = 0; a < 2; ++a) {
        const double difference = cg[2*(n_g-1)+a] - target[a];
        if (!std::isfinite(difference))
            throw std::invalid_argument("Expected finite target residual, got " + std::to_string(difference));
        result.value += 0.5 * difference * difference;
        if (derivative_order >= 1) result.gradient[2*(n_g-1)+a] = difference;
        if (derivative_order >= 2) result.hessian[(2*(n_g-1)+a)*dimension + 2*(n_g-1)+a] = 1.0;
    }
    if (!std::isfinite(result.value))
        throw std::overflow_error("Target energy exceeds float64 range");
    return result;
}

}  // namespace mathnew
