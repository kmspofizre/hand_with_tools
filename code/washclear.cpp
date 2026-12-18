// Surface test for an annulus and arbitrary triangle meshes, units mm.
// Frames and meshes are supplied by washclear.py. No simulation is performed.
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <vector>

using P = std::array<double,3>;
using Tri = std::array<P,3>;
static P operator-(P a, P b) { return {a[0]-b[0],a[1]-b[1],a[2]-b[2]}; }
static P operator+(P a, P b) { return {a[0]+b[0],a[1]+b[1],a[2]+b[2]}; }
static P operator*(P a,double s) { return {a[0]*s,a[1]*s,a[2]*s}; }
static double dot(P a,P b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
static P cross(P a,P b) {
    return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
}
struct Pose {
    P centre;
    std::array<P,3> axes;
    P local(P v) const {
        P q=v-centre;
        return {dot(q,axes[0]),dot(q,axes[1]),dot(q,axes[2])};
    }
};
static int clip(const P *src,int n,P *dst,double z,int sign) {
    int k=0;
    for(int j=0;j<n;++j) {
        P a=src[j], b=src[(j+1)%n];
        bool inA=(a[2]-z)*sign<=0, inB=(b[2]-z)*sign<=0;
        if(inA) dst[k++]=a;
        if(inA!=inB) dst[k++]=a+(b-a)*((z-a[2])/(b[2]-a[2]));
    }
    return k;
}
// Clip to the axial slab. The resulting convex polygon covers a connected
// range of radii. Its smallest radius is at the projected origin or an edge,
// and its greatest radius at a vertex. Thus the central hole stays open.
static bool intersects(const Tri& t,double padding) {
    double z=.5+padding;
    if(z<0) return false;
    P buf[8],v[8];
    int n=clip(t.data(),3,buf,z,1);
    n=clip(buf,n,v,-z,-1);
    if(!n) return false;
    double lo=1e50,hi=0;
    bool positive=false,negative=false;
    for(int i=0;i<n;++i) {
        auto a=v[i],b=v[(i+1)%n],d=b-a;
        double area=a[0]*b[1]-a[1]*b[0];
        positive|=area>1e-14;
        negative|=area< -1e-14;
        double l=d[0]*d[0]+d[1]*d[1];
        double u=l>0 ? std::clamp(-(a[0]*d[0]+a[1]*d[1])/l,0.,1.) : 0.;
        auto q=a+d*u;
        lo=std::min(lo,q[0]*q[0]+q[1]*q[1]);
        hi=std::max(hi,a[0]*a[0]+a[1]*a[1]);
    }
    if(positive!=negative) lo=0;
    double inner=std::max(0.,1.6-padding),outer=3.5+padding;
    return lo<=outer*outer && hi>=inner*inner;
}
struct Node {
    P low={1e50,1e50,1e50},high={-1e50,-1e50,-1e50};
    int begin,end,left=-1,right=-1;
    bool near(P p,double radius) const {
        double d=0;
        for(int i=0;i<3;i++) {
            double e=std::max({low[i]-p[i],p[i]-high[i],0.});
            d+=e*e;
        }
        return d<=radius*radius;
    }
    bool ray(P p,P dir) const {
        double lo=0,hi=1e50;
        for(int k=0;k<3;++k) {
            double a=(low[k]-p[k])/dir[k],b=(high[k]-p[k])/dir[k];
            lo=std::max(lo,std::min(a,b));
            hi=std::min(hi,std::max(a,b));
        }
        return lo<=hi;
    }
};
struct Mesh {
    const Tri* tris;
    std::vector<int> order;
    std::vector<Node> nodes;
    Mesh(const Tri* source,int n) : tris(source),order(n) {
        std::iota(order.begin(),order.end(),0);
        build(0,n);
    }
    int build(int begin,int end) {
        Node node;
        node.begin=begin;
        node.end=end;
        for(int i=begin;i<end;++i)
            for(P v:tris[order[i]])for(int k=0;k<3;++k) {
                node.low[k]=std::min(node.low[k],v[k]);
                node.high[k]=std::max(node.high[k],v[k]);
            }
        int id=int(nodes.size());
        nodes.push_back(node);
        if(end-begin>8) {
            P span=node.high-node.low;
            int k=int(std::max_element(span.begin(),span.end())-span.begin());
            int mid=(begin+end)/2;
            auto at=[&](int i){
                const Tri& t=tris[i];
                return t[0][k]+t[1][k]+t[2][k];
            };
            std::nth_element(order.begin()+begin,order.begin()+mid,order.begin()+end,
                             [&](int a,int b){return at(a)<at(b);});
            int left=build(begin,mid),right=build(mid,end);
            nodes[id].left=left;
            nodes[id].right=right;
        }
        return id;
    }
    void visit(int idx,const Pose& w,double& best,int& face) const {
        const Node& n=nodes[idx];
        if(!n.near(w.centre,std::hypot(3.5+best,.5+best))) return;
        if(n.left>=0) {
            visit(n.left,w,best,face);
            visit(n.right,w,best,face);
            return;
        }
        for(int j=n.begin;j<n.end;++j) {
            const Tri& mesh=tris[order[j]];
            Tri v={w.local(mesh[0]),w.local(mesh[1]),w.local(mesh[2])};
            if(!intersects(v,best)) continue;
            double lo=-.5,hi=best;
            for(int step=0;step<24;++step) {
                double mid=(lo+hi)*.5;
                if(intersects(v,mid)) hi=mid;
                else lo=mid;
            }
            best=hi;
            face=order[j];
        }
    }
    int crossings(int idx,P origin,P direction) const {
        const Node& n=nodes[idx];
        if(!n.ray(origin,direction))return 0;
        if(n.left>=0) return crossings(n.left,origin,direction)+crossings(n.right,origin,direction);
        int count=0;
        for(int j=n.begin;j<n.end;++j) {
            const Tri& t=tris[order[j]];
            auto a=t[1]-t[0],b=t[2]-t[0],p=cross(direction,b),q=origin-t[0];
            double det=dot(a,p);
            if(std::abs(det)<1e-12) continue;
            double u=dot(q,p)/det;
            if(u<0 || u>1)continue;
            P h=cross(q,a);
            double v=dot(direction,h)/det;
            if(v>=0 && u+v<=1 && dot(b,h)/det>1e-9) ++count;
        }
        return count;
    }
};
extern "C" void ring_test(int n,const Tri* triangles,int frames,const Pose *poses,
                          double cap,double *dist,int *faces) {
    Mesh mesh(triangles,n);
    for(int i=0;i<frames;++i) {
        const Pose& w=poses[i];
        double best=cap;
        int face=-1;
        mesh.visit(0,w,best,face);
        // If surfaces are disjoint, an entire annulus could still be enclosed.
        if(best>1e-6) {
            P q=w.centre+w.axes[0]*2.55;
            if(mesh.nodes[0].near(q,0) && mesh.crossings(0,q,{.689731,.422978,.531077})%2) {
                face=-2;
                best=-.5;
            }
        }
        dist[i]=best;
        faces[i]=face;
    }
}
