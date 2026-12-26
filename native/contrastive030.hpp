#pragma once
// Differentiable pooling, normalization and symmetric contrastive loss.
namespace align030 {
using namespace neulon;
using util::need;
inline T unit(T x) {
  need(x->n==1,"Expected one embedding");
  auto y=tensor(1,x->d);y->inputs={x};
  double sq=1e-12;
  for(float v:x->x) sq+=double(v)*v;
  float inv=float(1/std::sqrt(sq));
  for(int i=0;i<x->d;i++) y->x[i]=x->x[i]*inv;
  y->grad=[x,z=y->x,inv](const V &g) {
    double dot=0;for(size_t i=0;i<g.size();i++) dot+=double(g[i])*z[i];
    for(size_t i=0;i<g.size();i++) x->g[i]+=inv*(g[i]-z[i]*float(dot));
  };
  return y;
}
inline T mean_rows(T x,int first,int count) {
  need(first>=0 && count>0 && first+count<=x->n,"Invalid embedding rows");
  auto y=tensor(1,x->d);y->inputs={x};
  for(int r=first;r<first+count;r++) for(int j=0;j<x->d;j++)
    y->x[j]+=x->x[r*x->d+j]/count;
  y->grad=[x,first,count](const V &g) {
    for(int r=first;r<first+count;r++) for(int j=0;j<x->d;j++)
      x->g[r*x->d+j]+=g[j]/count;
  };
  return y;
}
inline double dot(const V &a,const V &b) {
  need(a.size()==b.size(),"Embedding size mismatch");
  double v=0;for(size_t i=0;i<a.size();i++) v+=double(a[i])*b[i];
  return v;
}
struct Meta {int kind;uint64_t text,media;};
inline bool positive(const Meta &a,const Meta &b) {
  return a.text==b.text || a.media==b.media;
}
inline T loss(const std::vector<T> &a,const std::vector<T> &b,
              const std::vector<Meta> &meta,float temperature) {
  int n=int(a.size());
  need(n>=2 && n<=16 && b.size()==a.size() && meta.size()==a.size() &&
       temperature>=.01f && temperature<=2,"Invalid contrastive batch");
  std::vector<double> logits(n*n), grad(n*n);
  for(int i=0;i<n;i++) for(int j=0;j<n;j++) logits[i*n+j]=dot(a[i]->x,b[j]->x)/temperature;
  auto y=tensor(1,1);y->inputs=a;y->inputs.insert(y->inputs.end(),b.begin(),b.end());
  double total=0;
  for(int direction=0;direction<2;direction++) for(int i=0;i<n;i++) {
    auto index=[&](int j){return direction?j*n+i:i*n+j;};
    double mx=-INFINITY,pm=-INFINITY,den=0,num=0;
    for(int j=0;j<n;j++) {
      mx=std::max(mx,logits[index(j)]);
      if(positive(meta[i],meta[j])) pm=std::max(pm,logits[index(j)]);
    }
    for(int j=0;j<n;j++) {
      den+=std::exp(logits[index(j)]-mx);
      if(positive(meta[i],meta[j])) num+=std::exp(logits[index(j)]-pm);
    }
    total+=(mx+std::log(den)-pm-std::log(num))/(2*n);
    for(int j=0;j<n;j++) {
      double p=std::exp(logits[index(j)]-mx)/den;
      double q=positive(meta[i],meta[j])?std::exp(logits[index(j)]-pm)/num:0;
      grad[index(j)]+=(p-q)/(2*n*temperature);
    }
  }
  y->x[0]=float(total);check(std::isfinite(y->x[0]));
  y->grad=[a,b,grad,n](const V &g) {
    for(int i=0;i<n;i++) for(int j=0;j<n;j++) {
      float d=float(grad[i*n+j])*g[0];
      for(size_t k=0;k<a[i]->x.size();k++) {
        a[i]->g[k]+=d*b[j]->x[k];b[j]->g[k]+=d*a[i]->x[k];
      }
    }
  };
  return y;
}
}
