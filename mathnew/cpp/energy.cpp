#include "energy.h"
#include "bspline.h"
#include "reparam_curve.h"
#include "cubic_coefficients.h"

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
    const auto initial=circle_sdf(points,centers,circle_radius,beta);
    std::vector<double> active_points,active_motion,active_speed;
    SDFSamples field;
    for(size_t q=0;q<Q;++q) {
        const double gap=initial.value[q]-radius;
        if(gap<=0.) throw std::invalid_argument("Initial sampled circle wall gap must be positive");
        // Every point is validated above. A 1-Lipschitz field guarantees that
        // gap > full displacement stays positive throughout the entire step.
        // Roundoff padding only makes this exclusion more conservative.
        const double padding=64*std::numeric_limits<double>::epsilon()*
            std::max({1.,std::abs(points[2*q]),std::abs(points[2*q+1]),gap,speed[q]});
        if(gap>speed[q]+padding) continue;
        active_speed.push_back(speed[q]);field.value.push_back(initial.value[q]);
        for(int c=0;c<2;++c) {
            active_points.push_back(points[2*q+c]);active_motion.push_back(motion[2*q+c]);
            field.gradient.push_back(initial.gradient[2*q+c]);
        }
    }
    if(active_speed.empty()) return 1.;
    points=std::move(active_points);motion=std::move(active_motion);speed=std::move(active_speed);
    double alpha=0.;
    std::vector<double> trial(points.size());
    for(int iteration=0;iteration<100;++iteration) {
        if(iteration>0) {
            for(size_t j=0;j<points.size();++j) trial[j]=points[j]+alpha*motion[j];
            field=circle_sdf(trial,centers,circle_radius,beta);
        }
        long double bound=std::numeric_limits<long double>::infinity();
        for(size_t q=0;q<speed.size();++q) {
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

EnergyResult time_range_energy(const std::vector<double>& cg, const std::vector<double>& cd,
                              double t1, int samples, double activation_distance,
                              int n_g, int n_d, int derivative_order,
                              const std::vector<double>& time_nodes) {
    if (samples<2 || !std::isfinite(t1) || t1<=0. || derivative_order<0 || derivative_order>2 ||
        !std::isfinite(activation_distance) || activation_distance<=0. ||
        n_g<1 || cg.size()!=size_t(2*n_g) || n_d<5 || n_d>15 || cd.size()!=size_t(n_d))
        throw std::invalid_argument("Invalid sampled time-range settings or controls");
    for (double d:cd) if (!std::isfinite(d)) throw std::invalid_argument("Nonfinite time control");
    auto nodes=time_nodes;
    if (nodes.empty()) {
        nodes.resize(samples);
        for (int q=0;q<samples;++q) nodes[q]=(t1*(double(q)/(samples-1)))/t1;
    }
    if (nodes.size()<2 || nodes.front()!=0. || nodes.back()!=1.)
        throw std::invalid_argument("time_nodes must include 0 and 1");
    for (size_t q=0;q<nodes.size();++q)
        if (!std::isfinite(nodes[q]) || (q && nodes[q]<=nodes[q-1]))
            throw std::invalid_argument("time_nodes must be finite and strictly increasing");
    const int D=2*n_g+n_d, spans=n_d-3, offset=(n_d-5)*(n_d-2)/2;
    EnergyResult result{0.,std::vector<double>(derivative_order>=1?D:0,0.),
                          std::vector<double>(derivative_order>=2?D*D:0,0.)};
    const long double h=activation_distance;
    long double value=0.;
    std::vector<long double> gradient(n_d,0.),hessian(n_d*n_d,0.);
    for (size_t q=0;q<nodes.size();++q) {
        int span=0;
        while (span<spans-1 && nodes[q]>=double(span+1)/spans) ++span;
        const long double u=(long double)nodes[q]*spans-span;
        const auto& table=cubic_coefficients[offset+span];
        long double T[4]{},sum=0.;
        for (int j=1;j<4;++j) {
            T[j]=((table[j][3]*u+table[j][2])*u+table[j][1])*u+table[j][0];sum+=T[j];
        }
        T[0]=1-sum;
        long double displacement=0.;
        for (int j=0;j<4;++j) displacement+=T[j]*((long double)cd[span+j]-cd[0]);
        const long double low=(long double)cd[0]+displacement;
        const long double high=(1.L-cd[0])-displacement;
        if (!(low>0.) || !(high>0.))
            throw std::invalid_argument("Time-range barrier requires positive gaps at its samples");
        const long double w=(long double)t1*.5L*((q? (long double)nodes[q]-nodes[q-1]:0.L)+
                                              (q+1<nodes.size()? (long double)nodes[q+1]-nodes[q]:0.L));
        for (int side=0;side<2;++side) {
            const long double d=side?high:low;
            if (d>=h) continue;
            const long double delta=d-h, log=std::log(d/h);
            value-=w*delta*delta*log;
            const long double first=(side?-1:1)*w*(-2*delta*log-delta*delta/d);
            const long double second=w*(-2*log-4*delta/d+(delta/d)*(delta/d));
            for (int j=0;derivative_order>=1 && j<4;++j) {
                gradient[span+j]+=first*T[j];
                for (int k=0;derivative_order>=2 && k<4;++k)
                    hessian[(span+j)*n_d+span+k]+=second*T[j]*T[k];
            }
        }
    }
    result.value=(double)value;
    for (int j=0;derivative_order>=1 && j<n_d;++j) {
        result.gradient[2*n_g+j]=(double)gradient[j];
        for (int k=0;derivative_order>=2 && k<n_d;++k)
            result.hessian[(2*n_g+j)*D+2*n_g+k]=(double)hessian[j*n_d+k];
    }
    if (!std::isfinite(result.value)) throw std::overflow_error("Nonfinite sampled time-range energy");
    for (double v:result.gradient) if (!std::isfinite(v)) throw std::overflow_error("Nonfinite sampled time-range gradient");
    for (double v:result.hessian) if (!std::isfinite(v)) throw std::overflow_error("Nonfinite sampled time-range Hessian");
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
