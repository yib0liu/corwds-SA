#include "attraction.h"
#include "pair_geometry.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>

namespace mathnew {
using namespace pair_geometry;

PairEnergyResult attraction_energy(const std::vector<double>& controls,
    const std::vector<std::array<int,2>>& pairs, const std::vector<double>& times,
    double t1, double maximum_distance, int n_g, int n_d, int k_g, int derivative_order) {
    basis_derivative(0.,n_g,k_g);basis_derivative(0.,n_d,4);
    const int D=2*n_g+n_d, count=controls.size()/D;
    if(controls.size()%D || !std::isfinite(t1) || t1<=0. || times.size()<2 ||
       !std::isfinite(maximum_distance) || maximum_distance<=0. ||
       derivative_order<0 || derivative_order>2)
        throw std::invalid_argument("Invalid attraction controls, times, distance or derivative order");
    for(double v:controls) if(!std::isfinite(v)) throw std::invalid_argument("Nonfinite attraction control");
    for(size_t q=0;q<times.size();++q)
        if(!std::isfinite(times[q]) || times[q]<0. || times[q]>t1 || (q && times[q]<=times[q-1]))
            throw std::invalid_argument("Attraction times must increase strictly within [0,t1]");
    std::set<std::pair<int,int>> unique;
    for(const auto& pair:pairs) {
        const int a=pair[0],b=pair[1];
        if(a<0 || b<0 || a>=count || b>=count || a==b || !unique.insert(std::minmax(a,b)).second)
            throw std::invalid_argument("Attraction pairs must be distinct valid unordered pairs");
    }
    std::vector<Agent> agents(count);
    for(int i=0;i<count;++i) {
        agents[i].cg.assign(controls.begin()+i*D,controls.begin()+i*D+2*n_g);
        agents[i].cd.assign(controls.begin()+i*D+2*n_g,controls.begin()+(i+1)*D);
    }
    PairEnergyResult result;
    if(derivative_order>=1) result.gradient.resize(controls.size(),0.);
    std::vector<double> diagonal(derivative_order==2 ? count*D*D : 0,0.);
    std::map<std::pair<int,int>,std::vector<double>> cross;
    for(size_t q=0;q<times.size();++q) {
        const double w=((q?times[q]-times[q-1]:0.)+(q+1<times.size()?times[q+1]-times[q]:0.))/2.;
        const auto T=time_basis(times[q],t1,n_d,4);
        std::vector<Point> points;points.reserve(count);
        for(const auto& agent:agents) points.push_back(position(T,agent,n_g,k_g));
        for(const auto& pair:pairs) {
            const int A=pair[0],B=pair[1];
            auto& a=points[A];auto& b=points[B];
            const Vec delta{a.p[0]-b.p[0],a.p[1]-b.p[1]};
            const double rho=std::hypot(delta[0],delta[1]);
            if(rho<=maximum_distance) continue;
            const double excess=rho-maximum_distance;
            result.value+=w*excess*excess*excess/3.;
            if(derivative_order==0) continue;
            const double first=excess*excess,second_derivative=2*excess;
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
                result.gradient[indices[u]]+=w*first/rho*radial[u];
            }
            if(derivative_order<2) continue;
            auto& block=cross.try_emplace(std::minmax(A,B),D*D,0.).first->second;
            const double outer=w*(second_derivative/(rho*rho)-first/(rho*rho*rho));
            const double inner=w*first/rho;
            for(int u=0;u<m;++u) for(int v=0;v<m;++v) {
                // The lower cross block is the transpose of the upper one.
                if(u>=ma && v<ma) continue;
                double second=0.;
                if(u<ma && v<ma) second=delta[0]*a.H[u*ma+v][0]+delta[1]*a.H[u*ma+v][1];
                else if(u>=ma && v>=ma)
                    second=-delta[0]*b.H[(u-ma)*mb+v-ma][0]-delta[1]*b.H[(u-ma)*mb+v-ma][1];
                const double value=outer*radial[u]*radial[v]+inner*(J[u][0]*J[v][0]+J[u][1]*J[v][1]+second);
                if(!std::isfinite(value)) throw std::overflow_error("Nonfinite attraction Hessian");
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
    if(!std::isfinite(result.value)) throw std::overflow_error("Nonfinite attraction energy");
    for(double v:result.gradient) if(!std::isfinite(v)) throw std::overflow_error("Nonfinite attraction gradient");
    return result;
}

} // namespace mathnew
