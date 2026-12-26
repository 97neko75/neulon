#pragma once
namespace ctc050 {
using namespace neulon;
using util::need;
inline double logadd(double a,double b) {
  if(a==-INFINITY) return b;
  if(b==-INFINITY) return a;
  if(a<b) std::swap(a,b);
  return a+std::log1p(std::exp(b-a));
}
// CTC negative log likelihood and exact gradient with respect to logits.
// The blank symbol is 0; adjacent equal labels require an intervening blank.
inline T loss(T logits,const std::vector<int> &labels) {
  int n=logits->n,k=logits->d,u=int(labels.size()),s=2*u+1;
  need(k>=2 && u<=512 && n<=500 && int64_t(n)*s<=600000,"CTC sequence too large");
  int minlen=u;
  for(int i=0;i<u;i++) {need(labels[i]>0 && labels[i]<k,"Invalid CTC label");if(i && labels[i]==labels[i-1]) ++minlen;}
  need(n>=minlen,"CTC audio is too short for the transcript");
  std::vector<int> sym(s);
  for(int i=0;i<u;i++) sym[2*i+1]=labels[i];
  std::vector<double> lp(size_t(n)*k),a(size_t(n)*s,-INFINITY),b(a.size(),-INFINITY);
  for(int t=0;t<n;t++) {
    double mx=-INFINITY,sum=0;
    for(int j=0;j<k;j++) {double z=logits->x[t*k+j];need(std::isfinite(z),"Nonfinite CTC logit");mx=std::max(mx,z);}
    for(int j=0;j<k;j++) sum+=std::exp(double(logits->x[t*k+j])-mx);
    double norm=mx+std::log(sum);
    for(int j=0;j<k;j++) lp[t*k+j]=logits->x[t*k+j]-norm;
  }
  a[0]=lp[0];if(s>1) a[1]=lp[sym[1]];
  for(int t=1;t<n;t++) for(int j=0;j<s;j++) {
    double v=a[(t-1)*s+j];
    if(j) v=logadd(v,a[(t-1)*s+j-1]);
    if(j>1 && sym[j] && sym[j]!=sym[j-2]) v=logadd(v,a[(t-1)*s+j-2]);
    a[t*s+j]=v+lp[t*k+sym[j]];
  }
  double z=a[(n-1)*s+s-1];if(s>1) z=logadd(z,a[(n-1)*s+s-2]);
  need(std::isfinite(z),"No valid CTC alignment");
  b[(n-1)*s+s-1]=0;if(s>1) b[(n-1)*s+s-2]=0;
  for(int t=n-2;t>=0;t--) for(int j=0;j<s;j++) {
    double v=b[(t+1)*s+j]+lp[(t+1)*k+sym[j]];
    if(j+1<s) v=logadd(v,b[(t+1)*s+j+1]+lp[(t+1)*k+sym[j+1]]);
    if(j+2<s && sym[j+2] && sym[j+2]!=sym[j])
      v=logadd(v,b[(t+1)*s+j+2]+lp[(t+1)*k+sym[j+2]]);
    b[t*s+j]=v;
  }
  float scale=1.f/std::max(1,u);
  auto out=tensor(1,1);out->x[0]=float(-z)*scale;out->inputs={logits};
  V grad(logits->x.size());
  for(int t=0;t<n;t++) {
    for(int j=0;j<k;j++) grad[t*k+j]=float(std::exp(lp[t*k+j]))*scale;
    for(int j=0;j<s;j++) {
      double p=std::exp(a[t*s+j]+b[t*s+j]-z);
      grad[t*k+sym[j]]-=float(p)*scale;
    }
  }
  out->grad=[logits,grad=std::move(grad)](const V &g) {
    if(gpu::axpy(grad,logits->g,g[0])) return;
    for(size_t i=0;i<grad.size();i++) logits->g[i]+=g[0]*grad[i];
  };
  return out;
}
inline void greedy(T logits,int &previous,std::vector<int> &ids,int first=0,int end=-1) {
  if(end<0) end=logits->n;
  need(first>=0 && end<=logits->n && first<=end,"Invalid CTC frame range");
  for(int t=first;t<end;t++) {
    auto p=logits->x.begin()+t*logits->d;
    int id=int(std::max_element(p,p+logits->d)-p);
    if(id && id!=previous) ids.push_back(id);
    previous=id;
  }
}
} // namespace ctc050
