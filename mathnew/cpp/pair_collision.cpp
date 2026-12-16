#include "pair_collision.h"
#include "bspline.h"
#include "energy.h"
#include "reparam_curve.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>

namespace mathnew {
namespace {
using Vec=std::array<double,2>;
struct Agent { SpatialControls cg; TimeControls cd; };
struct Point {
    Vec p{};
    double s=0.;
    std::vector<double> T;
    std::vector<int> indices;
    std::vector<Vec> J,H;
    bool ready=false;
};

Point position(double t,const Agent& agent,double t1,int ng,int nd,int kg) {
    auto [parameters,T]=time_spline(t,agent.cd,t1,nd,4);
    Point point;
    point.s=parameters[0];point.T=std::move(T[0]);
    const auto N=basis_derivative(point.s,ng,kg);
    for(int i=0;i<ng;++i) for(int a=0;a<2;++a) point.p[a]+=N[i]*agent.cg[2*i+a];
    for(double v:point.p) if(!std::isfinite(v)) throw std::overflow_error("Nonfinite pair position");
    return point;
}

void derivatives(Point& point,const Agent& agent,int ng,int nd,int kg,int order) {
    if(point.ready) return;
    const auto N=basis_ders(point.s,ng,kg,order);
    Vec first{},second{};
    for(int i=0;i<ng;++i) {
        for(int a=0;a<2;++a) {
            first[a]+=N[1][i]*agent.cg[2*i+a];
            if(order==2) second[a]+=N[2][i]*agent.cg[2*i+a];
        }
        // Include controls whose Jacobian vanishes but whose Hessian does not.
        if(N[0][i]!=0. || N[1][i]!=0. || (order==2 && N[2][i]!=0.)) {
            point.indices.push_back(2*i);point.indices.push_back(2*i+1);
        }
    }
    for(int j=0;j<nd;++j) if(point.T[j]!=0.) point.indices.push_back(2*ng+j);
    const int m=point.indices.size();
    point.J.resize(m);
    if(order==2) point.H.resize(m*m);
    for(int u=0;u<m;++u) {
        const int i=point.indices[u];
        if(i<2*ng) point.J[u][i%2]=N[0][i/2];
        else for(int a=0;a<2;++a) point.J[u][a]=first[a]*point.T[i-2*ng];
        if(order!=2) continue;
        for(int v=0;v<m;++v) {
            const int j=point.indices[v];
            if(i<2*ng && j>=2*ng) point.H[u*m+v][i%2]=N[1][i/2]*point.T[j-2*ng];
            else if(i>=2*ng && j<2*ng) point.H[u*m+v][j%2]=N[1][j/2]*point.T[i-2*ng];
            else if(i>=2*ng && j>=2*ng)
                for(int a=0;a<2;++a) point.H[u*m+v][a]=second[a]*point.T[i-2*ng]*point.T[j-2*ng];
        }
    }
    point.ready=true;
}

std::vector<Vec> derivative_controls(const SpatialControls& cg,int ng,int kg,int order) {
    std::vector<double> knots(ng+kg,0.);
    for(int j=kg;j<ng;++j) knots[j]=double(j-kg+1)/(ng-kg+1);
    for(int j=ng;j<ng+kg;++j) knots[j]=1.;
    std::vector<Vec> controls(ng);
    for(int i=0;i<ng;++i) controls[i]={cg[2*i],cg[2*i+1]};
    for(int derivative=1;derivative<=order;++derivative) {
        std::vector<Vec> next(controls.size()-1);
        for(size_t i=0;i<next.size();++i) {
            const double weight=(kg-derivative)/(knots[i+kg]-knots[i+derivative]);
            for(int a=0;a<2;++a) next[i][a]=weight*(controls[i+1][a]-controls[i][a]);
        }
        controls=std::move(next);
    }
    return controls;
}

double maximum_norm_on_interval(const std::vector<Vec>& values,int ng,int kg,int order,
                                double lower,double upper) {
    // The order-th derivative basis for control j is supported on
    // [u_(j+order), u_(j+kg)]. Its nonnegative weights sum to one.
    const auto knot=[&](int j) {
        if(j<kg) return 0.;
        if(j>=ng) return 1.;
        return double(j-kg+1)/(ng-kg+1);
    };
    double result=0.;
    for(size_t j=0;j<values.size();++j) {
        if(knot(j+order)>upper || knot(j+kg)<lower) continue;
        result=std::max(result,std::hypot(values[j][0],values[j][1]));
    }
    return result;
}
struct Motion {
    SpatialControls cg,delta;
    std::vector<double> s,ds,L,K;
    std::vector<Vec> lower,upper;
};

Motion make_motion(const SpatialControls& cg0,const TimeControls& cd0,
    const SpatialControls& end,const TimeControls& cd1,double t1,int samples,
    int n_g,int n_d,int k_g) {
    Motion agent;
    agent.cg=cg0;
    agent.delta.resize(2*n_g);
    for(int j=0;j<2*n_g;++j) agent.delta[j]=end[j]-agent.cg[j];
    const auto delta0=derivative_controls(agent.delta,n_g,k_g,0);
    const auto delta1=derivative_controls(agent.delta,n_g,k_g,1);
    const auto start1=derivative_controls(agent.cg,n_g,k_g,1);
    const auto end1=derivative_controls(end,n_g,k_g,1);
    const auto start2=derivative_controls(agent.cg,n_g,k_g,2);
    const auto end2=derivative_controls(end,n_g,k_g,2);
    for(int q=0;q<samples;++q) {
        const double t=t1*(double(q)/(samples-1));
        const double s=spatial_parameter(t,cd0,t1,n_d,4)[0];
        const double ds=spatial_parameter(t,cd1,t1,n_d,4)[0]-s;
        const double lower=std::min(s,s+ds),upper=std::max(s,s+ds);
        const auto bound=[&](const std::vector<Vec>& values,int order) {
            return maximum_norm_on_interval(values,n_g,k_g,order,lower,upper);
        };
        const double delta_position=bound(delta0,0),delta_first=bound(delta1,1);
        const double first=std::max(bound(start1,1),bound(end1,1));
        const double second=std::max(bound(start2,2),bound(end2,2));
        const auto N=basis_derivative(s,n_g,k_g);
        Vec direct{},origin{};
        for(int j=0;j<n_g;++j) for(int a=0;a<2;++a) {
            direct[a]+=N[j]*agent.delta[2*j+a];
            origin[a]+=N[j]*agent.cg[2*j+a];
        }
        const double speed=std::min(delta_position,std::hypot(direct[0],direct[1])+delta_first*std::abs(ds))
                           +first*std::abs(ds);
        const double curvature=2*delta_first*std::abs(ds)+second*ds*ds;
        if(!std::isfinite(speed) || !std::isfinite(curvature))
            throw std::overflow_error("Nonfinite pair CCD derivative bound");
        agent.s.push_back(s);agent.ds.push_back(ds);agent.L.push_back(speed);agent.K.push_back(curvature);
        // A bound on the entire swept position, not just its endpoints.
        // ||p(alpha)-p(0)|| <= L for 0 <= alpha <= 1.
        const double padding=64*std::numeric_limits<double>::epsilon()*
            std::max({1.,std::abs(origin[0]),std::abs(origin[1]),speed});
        agent.lower.push_back({origin[0]-speed-padding,origin[1]-speed-padding});
        agent.upper.push_back({origin[0]+speed+padding,origin[1]+speed+padding});
    }
    return agent;
}

std::pair<Vec,Vec> motion_position(const Motion& a,int q,double alpha,int ng,int kg) {
    const auto N=basis_ders(a.s[q]+alpha*a.ds[q],ng,kg,1);
    Vec point{},velocity{};
    for(int j=0;j<ng;++j) for(int c=0;c<2;++c) {
        const double control=a.cg[2*j+c]+alpha*a.delta[2*j+c];
        point[c]+=N[0][j]*control;
        velocity[c]+=N[0][j]*a.delta[2*j+c]+N[1][j]*control*a.ds[q];
    }
    return {point,velocity};
}

long double gap_step_bound(long double gap,long double speed,
                           long double slope,long double curvature) {
    if(speed==0.) return std::numeric_limits<long double>::infinity();
    long double quadratic=std::numeric_limits<long double>::infinity();
    if(curvature>0.) {
        const long double root=std::hypot(slope,std::sqrt(2*curvature*gap));
        quadratic=slope>=0. ? (slope+root)/curvature:2*gap/(root-slope);
    } else if(slope<0.) quadratic=gap/(-slope);
    return std::max(gap/speed,quadratic);
}
}

PairEnergyResult pair_collision_energy(const std::vector<double>& controls,
    double t1,int samples,double minimum_distance,double activation_distance,
    int n_g,int n_d,int k_g,int derivative_order) {
    basis_derivative(0.,n_g,k_g);basis_derivative(0.,n_d,4);
    const int D=2*n_g+n_d;
    if(controls.size()%D || !std::isfinite(t1) || t1<=0. || samples<2 ||
       !std::isfinite(minimum_distance) || minimum_distance<=0. ||
       !std::isfinite(activation_distance) || activation_distance<=0. ||
       derivative_order<0 || derivative_order>2)
        throw std::invalid_argument("Invalid pair energy controls, duration, samples, distances or derivative order");
    for(double v:controls) if(!std::isfinite(v)) throw std::invalid_argument("Nonfinite pair control");
    const int count=controls.size()/D;
    std::vector<Agent> agents(count);
    for(int i=0;i<count;++i) {
        agents[i].cg.assign(controls.begin()+i*D,controls.begin()+i*D+2*n_g);
        agents[i].cd.assign(controls.begin()+i*D+2*n_g,controls.begin()+(i+1)*D);
    }
    PairEnergyResult result;
    if(derivative_order>=1) result.gradient.resize(controls.size(),0.);
    // Accumulate repeated time samples before emitting sparse entries. Diagonal
    // blocks belong to agents; cross blocks exist only for interacting pairs.
    std::vector<double> diagonal(derivative_order==2 ? count*D*D : 0,0.);
    std::map<std::pair<int,int>,std::vector<double>> cross;
    const double cutoff=minimum_distance+activation_distance;
    if(!std::isfinite(cutoff)) throw std::overflow_error("Nonfinite pair activation distance");
    for(int q=0;q<samples;++q) {
        const double t=t1*(double(q)/(samples-1)),w=t1/(samples-1)*(q==0 || q==samples-1 ? .5:1.);
        std::vector<Point> points;points.reserve(count);
        for(const auto& agent:agents) points.push_back(position(t,agent,t1,n_g,n_d,k_g));
        // Exact sweep pruning: omitted pairs have rho >= r+activation and all
        // their energy derivatives are zero. No neighbor approximation is used.
        std::vector<int> sorted(count);std::iota(sorted.begin(),sorted.end(),0);
        std::sort(sorted.begin(),sorted.end(),[&](int i,int j){return points[i].p[0]<points[j].p[0];});
        for(int left=0;left<count;++left) for(int right=left+1;right<count;++right) {
            const int A=sorted[left],B=sorted[right];
            auto& a=points[A];auto& b=points[B];
            const Vec delta{a.p[0]-b.p[0],a.p[1]-b.p[1]};
            if(-delta[0]>=cutoff) break;
            if(std::abs(delta[1])>=cutoff) continue;
            const double rho=std::hypot(delta[0],delta[1]);
            if(rho>=cutoff) continue;
            const double gap=rho-minimum_distance;
            if(!(gap>0.)) throw std::invalid_argument("Nonpositive inter-agent gap at sample "+
                std::to_string(q)+", agents "+std::to_string(A)+", "+std::to_string(B));
            const auto barrier=ipc_barrier(gap,activation_distance,derivative_order);
            result.value+=w*barrier[0];
            if(derivative_order==0) continue;
            derivatives(a,agents[A],n_g,n_d,k_g,derivative_order);
            derivatives(b,agents[B],n_g,n_d,k_g,derivative_order);
            const int ma=a.indices.size(),mb=b.indices.size(),m=ma+mb;
            std::vector<int> indices(m);
            std::vector<Vec> J(m);
            std::vector<double> radial(m);
            for(int u=0;u<m;++u) {
                const auto& p=u<ma?a:b;
                const int j=u<ma?u:u-ma,agent=u<ma?A:B;
                const double sign=u<ma?1.:-1.;
                indices[u]=agent*D+p.indices[j];
                for(int c=0;c<2;++c) J[u][c]=sign*p.J[j][c];
                radial[u]=delta[0]*J[u][0]+delta[1]*J[u][1];
                result.gradient[indices[u]]+=w*barrier[1]/rho*radial[u];
            }
            if(derivative_order<2) continue;
            auto& block=cross.try_emplace(std::minmax(A,B),D*D,0.).first->second;
            const double outer=w*(barrier[2]/(rho*rho)-barrier[1]/(rho*rho*rho));
            const double inner=w*barrier[1]/rho;
            for(int u=0;u<m;++u) for(int v=0;v<m;++v) {
                // The lower cross block is the transpose of the upper one.
                if(u>=ma && v<ma) continue;
                double second=0.;
                if(u<ma && v<ma) second=delta[0]*a.H[u*ma+v][0]+delta[1]*a.H[u*ma+v][1];
                else if(u>=ma && v>=ma)
                    second=-delta[0]*b.H[(u-ma)*mb+v-ma][0]-delta[1]*b.H[(u-ma)*mb+v-ma][1];
                const double value=outer*radial[u]*radial[v]+inner*(J[u][0]*J[v][0]+J[u][1]*J[v][1]+second);
                if(!std::isfinite(value)) throw std::overflow_error("Nonfinite pair Hessian");
                if(u<ma && v<ma)
                    diagonal[(A*D+a.indices[u])*D+a.indices[v]]+=value;
                else if(u>=ma && v>=ma)
                    diagonal[(B*D+b.indices[u-ma])*D+b.indices[v-ma]]+=value;
                else if(A<B) block[a.indices[u]*D+b.indices[v-ma]]+=value;
                else block[b.indices[v-ma]*D+a.indices[u]]+=value;
            }
        }
    }
    if(derivative_order==2) {
        for(int agent=0;agent<count;++agent) for(int i=0;i<D;++i) for(int j=0;j<D;++j) {
            const double value=diagonal[(agent*D+i)*D+j];
            if(value!=0.) result.hessian.push_back({agent*D+i,agent*D+j,value});
        }
        for(const auto& entry:cross) for(int i=0;i<D;++i) for(int j=0;j<D;++j) {
            const double value=entry.second[i*D+j];
            if(value!=0.) {
                const int row=entry.first.first*D+i,column=entry.first.second*D+j;
                result.hessian.push_back({row,column,value});
                result.hessian.push_back({column,row,value});
            }
        }
    }
    if(!std::isfinite(result.value)) throw std::overflow_error("Nonfinite pair energy");
    for(double v:result.gradient) if(!std::isfinite(v)) throw std::overflow_error("Nonfinite pair gradient");
    return result;
}

EnergyResult pair_collision_block_energy(const std::vector<double>& cg,
    const std::vector<double>& cd,const std::vector<double>& other_positions,
    double t1,int samples,double minimum_distance,double activation_distance,
    int n_g,int n_d,int k_g,int derivative_order) {
    basis_derivative(0.,n_g,k_g);basis_derivative(0.,n_d,4);
    if(cg.size()!=size_t(2*n_g) || cd.size()!=size_t(n_d) ||
       samples<2 || other_positions.size()%(2*size_t(samples)) ||
       !std::isfinite(t1) || t1<=0. ||
       !std::isfinite(minimum_distance) || minimum_distance<=0. ||
       !std::isfinite(activation_distance) || activation_distance<=0. ||
       derivative_order<0 || derivative_order>2)
        throw std::invalid_argument("Invalid conditional pair controls, positions or configuration");
    for(const auto* values:{&cg,&cd,&other_positions})
        for(double value:*values) if(!std::isfinite(value))
            throw std::invalid_argument("Nonfinite conditional pair input");
    const int D=2*n_g+n_d;
    const size_t others=other_positions.size()/(2*samples);
    const double cutoff=minimum_distance+activation_distance;
    if(!std::isfinite(cutoff)) throw std::overflow_error("Nonfinite pair activation distance");
    EnergyResult result;
    if(derivative_order>=1) result.gradient.resize(D,0.);
    if(derivative_order==2) result.hessian.resize(D*D,0.);
    const Agent agent{cg,cd};
    for(int q=0;q<samples;++q) {
        auto point=position(t1*(double(q)/(samples-1)),agent,t1,n_g,n_d,k_g);
        const double weight=t1/(samples-1)*(q==0 || q==samples-1 ? .5:1.);
        Vec force{};
        double stiffness[2][2]{};
        bool active=false;
        for(size_t other=0;other<others;++other) {
            const size_t offset=2*(other*samples+q);
            const Vec delta{point.p[0]-other_positions[offset],point.p[1]-other_positions[offset+1]};
            if(std::abs(delta[0])>=cutoff || std::abs(delta[1])>=cutoff) continue;
            const double rho=std::hypot(delta[0],delta[1]);
            if(rho>=cutoff) continue;
            const double gap=rho-minimum_distance;
            if(!(gap>0.)) throw std::invalid_argument("Nonpositive conditional inter-agent gap at sample "+std::to_string(q));
            const auto barrier=ipc_barrier(gap,activation_distance,derivative_order);
            result.value+=weight*barrier[0];active=true;
            if(derivative_order==0) continue;
            const Vec normal{delta[0]/rho,delta[1]/rho};
            for(int a=0;a<2;++a) {
                force[a]+=weight*barrier[1]*normal[a];
                if(derivative_order<2) continue;
                for(int b=0;b<2;++b)
                    stiffness[a][b]+=weight*((barrier[2]-barrier[1]/rho)*normal[a]*normal[b]
                                               +(a==b ? barrier[1]/rho:0.));
            }
        }
        if(!active || derivative_order==0) continue;
        derivatives(point,agent,n_g,n_d,k_g,derivative_order);
        const int m=point.indices.size();
        for(int u=0;u<m;++u) {
            const int i=point.indices[u];
            for(int a=0;a<2;++a) result.gradient[i]+=force[a]*point.J[u][a];
            if(derivative_order<2) continue;
            for(int v=0;v<m;++v) {
                double second=0.;
                for(int a=0;a<2;++a) {
                    second+=force[a]*point.H[u*m+v][a];
                    for(int b=0;b<2;++b) second+=point.J[u][a]*stiffness[a][b]*point.J[v][b];
                }
                result.hessian[i*D+point.indices[v]]+=second;
            }
        }
    }
    if(!std::isfinite(result.value)) throw std::overflow_error("Nonfinite conditional pair energy");
    for(const auto* values:{&result.gradient,&result.hessian})
        for(double value:*values) if(!std::isfinite(value))
            throw std::overflow_error("Nonfinite conditional pair derivative");
    return result;
}

double pair_collision_step_size(const std::vector<double>& controls0,
    const std::vector<double>& controls1,double t1,int samples,double minimum_distance,
    int n_g,int n_d,int k_g,double fraction) {
    basis_derivative(0.,n_g,k_g);basis_derivative(0.,n_d,4);
    const int D=2*n_g+n_d;
    if(controls0.size()!=controls1.size() || controls0.size()%D || samples<2 ||
       !std::isfinite(t1) || t1<=0. || !std::isfinite(minimum_distance) || minimum_distance<=0. ||
       !std::isfinite(fraction) || fraction<=0. || fraction>=1.)
        throw std::invalid_argument("Invalid pair CCD controls, duration, samples, distance or fraction");
    for(const auto* controls:{&controls0,&controls1})
        for(double v:*controls) if(!std::isfinite(v)) throw std::invalid_argument("Nonfinite pair CCD control");
    const int count=controls0.size()/D;
    std::vector<Motion> agents;agents.reserve(count);
    for(int i=0;i<count;++i) {
        SpatialControls cg0(controls0.begin()+i*D,controls0.begin()+i*D+2*n_g);
        SpatialControls cg1(controls1.begin()+i*D,controls1.begin()+i*D+2*n_g);
        TimeControls cd0(controls0.begin()+i*D+2*n_g,controls0.begin()+(i+1)*D);
        TimeControls cd1(controls1.begin()+i*D+2*n_g,controls1.begin()+(i+1)*D);
        agents.push_back(make_motion(cg0,cd0,cg1,cd1,t1,samples,n_g,n_d,k_g));
    }
    std::vector<std::vector<std::pair<int,int>>> candidates(samples);
    bool any_candidate=false;
    for(int q=0;q<samples;++q) {
        std::vector<int> sorted(count);std::iota(sorted.begin(),sorted.end(),0);
        std::sort(sorted.begin(),sorted.end(),[&](int i,int j){return agents[i].lower[q][0]<agents[j].lower[q][0];});
        for(int left=0;left<count;++left) for(int right=left+1;right<count;++right) {
            const int i=sorted[left],j=sorted[right];
            if(agents[j].lower[q][0]-agents[i].upper[q][0]>minimum_distance) break;
            const double dy=std::max(agents[i].lower[q][1]-agents[j].upper[q][1],
                                     agents[j].lower[q][1]-agents[i].upper[q][1]);
            if(dy>minimum_distance) continue;
            candidates[q].push_back({i,j});any_candidate=true;
        }
    }
    if(!any_candidate) return 1.;
    double alpha=0.;
    std::vector<Vec> points(count),velocities(count);
    for(int iteration=0;iteration<200;++iteration) {
        long double bound=std::numeric_limits<long double>::infinity();
        for(int q=0;q<samples;++q) {
            if(candidates[q].empty()) continue;
            for(int i=0;i<count;++i) {
                const auto evaluated=motion_position(agents[i],q,alpha,n_g,k_g);
                points[i]=evaluated.first;velocities[i]=evaluated.second;
            }
            for(const auto& pair:candidates[q]) {
                const int i=pair.first,j=pair.second;
                const Vec delta{points[i][0]-points[j][0],points[i][1]-points[j][1]};
                const double rho=std::hypot(delta[0],delta[1]),gap=rho-minimum_distance;
                if(!(gap>0.) || !std::isfinite(gap)) {
                    if(alpha==0.) throw std::invalid_argument("Initial inter-agent gaps must be positive and finite");
                    return fraction*alpha;
                }
                const long double speed=(long double)agents[i].L[q]+agents[j].L[q];
                if(speed==0.) continue;
                const long double slope=((long double)delta[0]*(velocities[i][0]-velocities[j][0])+
                                         (long double)delta[1]*(velocities[i][1]-velocities[j][1]))/rho;
                const long double curvature=(long double)agents[i].K[q]+agents[j].K[q];
                bound=std::min(bound,gap_step_bound(gap,speed,slope,curvature));
            }
        }
        if(bound>1.-alpha) return 1.;
        const double advance=fraction*bound;
        if(alpha+advance==alpha) return fraction*alpha;
        alpha+=advance;
    }
    return fraction*alpha;
}

double pair_collision_block_step_size(const SpatialControls& cg0,const TimeControls& cd0,
    const SpatialControls& cg1,const TimeControls& cd1,const std::vector<double>& other_positions,
    double t1,int samples,double minimum_distance,int n_g,int n_d,int k_g,double fraction) {
    basis_derivative(0.,n_g,k_g);basis_derivative(0.,n_d,4);
    if(cg0.size()!=size_t(2*n_g) || cg1.size()!=cg0.size() ||
       cd0.size()!=size_t(n_d) || cd1.size()!=cd0.size() || samples<2 ||
       other_positions.size()%(2*size_t(samples)) || !std::isfinite(t1) || t1<=0. ||
       !std::isfinite(minimum_distance) || minimum_distance<=0. ||
       !std::isfinite(fraction) || fraction<=0. || fraction>=1.)
        throw std::invalid_argument("Invalid conditional pair CCD controls, positions or configuration");
    for(const auto* values:{&cg0,&cd0,&cg1,&cd1,&other_positions})
        for(double value:*values) if(!std::isfinite(value))
            throw std::invalid_argument("Nonfinite conditional pair CCD input");
    const auto moving=make_motion(cg0,cd0,cg1,cd1,t1,samples,n_g,n_d,k_g);
    const size_t others=other_positions.size()/(2*samples);
    std::vector<std::vector<size_t>> candidates(samples);
    bool any=false;
    for(int q=0;q<samples;++q) for(size_t other=0;other<others;++other) {
        const size_t offset=2*(other*samples+q);
        bool separated=false;
        for(int a=0;a<2;++a)
            if(other_positions[offset+a]-moving.upper[q][a]>minimum_distance ||
               moving.lower[q][a]-other_positions[offset+a]>minimum_distance)
                separated=true;
        if(!separated) {candidates[q].push_back(offset);any=true;}
    }
    if(!any) return 1.;
    double alpha=0.;
    for(int iteration=0;iteration<200;++iteration) {
        long double bound=std::numeric_limits<long double>::infinity();
        for(int q=0;q<samples;++q) {
            if(candidates[q].empty()) continue;
            const auto evaluated=motion_position(moving,q,alpha,n_g,k_g);
            const auto& point=evaluated.first;const auto& velocity=evaluated.second;
            for(size_t offset:candidates[q]) {
                const Vec delta{point[0]-other_positions[offset],point[1]-other_positions[offset+1]};
                const double rho=std::hypot(delta[0],delta[1]),gap=rho-minimum_distance;
                if(!(gap>0.) || !std::isfinite(gap)) {
                    if(alpha==0.) throw std::invalid_argument("Initial conditional inter-agent gaps must be positive and finite");
                    return fraction*alpha;
                }
                const long double slope=((long double)delta[0]*velocity[0]+(long double)delta[1]*velocity[1])/rho;
                bound=std::min(bound,gap_step_bound(gap,moving.L[q],slope,moving.K[q]));
            }
        }
        if(bound>1.-alpha) return 1.;
        const double advance=fraction*bound;
        if(alpha+advance==alpha) return fraction*alpha;
        alpha+=advance;
    }
    return fraction*alpha;
}
}
