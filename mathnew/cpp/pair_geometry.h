#pragma once
#include "bspline.h"
#include "reparam_curve.h"
#include <array>
#include <cmath>
#include <stdexcept>

namespace mathnew::pair_geometry {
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

inline Point position(const TimeBasis& basis,const Agent& agent,int ng,int kg) {
    const auto parameters=spatial_parameter(basis,agent.cd);
    Point point;
    point.s=parameters[0];point.T=basis.values[0];
    const auto N=basis_derivative(point.s,ng,kg);
    for(int i=0;i<ng;++i) for(int a=0;a<2;++a) point.p[a]+=N[i]*agent.cg[2*i+a];
    for(double v:point.p) if(!std::isfinite(v)) throw std::overflow_error("Nonfinite pair position");
    return point;
}

inline Point position(double t,const Agent& agent,double t1,int ng,int nd,int kg) {
    return position(time_basis(t,t1,nd,4),agent,ng,kg);
}

inline void derivatives(Point& point,const Agent& agent,int ng,int nd,int kg,int order) {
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

}
