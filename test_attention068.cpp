#include "cpu.hpp"
#include "native/attention068.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

static void check(bool value,const char *message) {
  if(!value) throw std::runtime_error(message);
}
static void reference(const float *q,const float *k,const float *v,int stride,
                      int h,int n,float *scores,float *out) {
  float mx=-INFINITY,total=0,scale=1.f/std::sqrt(float(h));
  for(int t=0;t<n;t++) {
    scores[t]=neulon::cpu::dot(q,k+size_t(t)*stride,h)*scale;
    mx=std::max(mx,scores[t]);
  }
  for(int t=0;t<n;t++) total+=(scores[t]=std::exp(scores[t]-mx));
  std::fill_n(out,h,0.f);
  for(int t=0;t<n;t++) neulon::cpu::axpy(out,v+size_t(t)*stride,scores[t]/total,h);
}
int main(int argc,char **argv) try {
#if defined(__x86_64__) && defined(__GNUC__)
  if(!neulon::cpu::simd) {puts("AVX2/FMA unavailable; attention test skipped");return 77;}
  std::mt19937 rng(68);std::uniform_real_distribution<float> dist(-1.f,1.f);
  double worst=0;
  for(int h:{8,16,32,64,128}) for(int n:{1,2,7,32,256,1024}) {
    int stride=h*3;
    std::vector<float> q(h),k(size_t(n)*stride),v(k.size()),a(h),b(h+2,1234.f),s(n),t(n);
    for(auto *p:{&q,&k,&v}) for(float &x:*p) x=dist(rng);
    reference(q.data(),k.data()+h,v.data()+h,stride,h,n,s.data(),a.data());
    attention068::dispatch(h,q.data(),k.data()+h,v.data()+h,stride,n,t.data(),b.data()+1);
    check(b.front()==1234.f && b.back()==1234.f,"Output guard overwritten");
    for(int j=0;j<h;j++) {
      double e=std::abs(double(a[j])-b[j+1]);worst=std::max(worst,e);
      check(e<0.0001,"Attention output mismatch");
    }
    if(argc>1 && std::string(argv[1])=="--bench" && n>=32) {
      using Clock=std::chrono::steady_clock;
      int runs=n==32?1000:n==256?200:50;
      auto bench=[&](bool fused) {
        auto start=Clock::now();double sum=0;
        for(int i=0;i<runs;i++) {
          q[i%h]+=0.000001f;
          if(fused) attention068::dispatch(h,q.data(),k.data()+h,v.data()+h,stride,n,t.data(),b.data()+1);
          else reference(q.data(),k.data()+h,v.data()+h,stride,h,n,s.data(),a.data());
          sum+=fused?b[1]:a[0];
        }
        check(std::isfinite(sum),"Nonfinite benchmark");
        return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
      };
      double ref=bench(false),fast=bench(true);
      printf("head=%d positions=%d runs=%d reference_ms=%.3f fused_ms=%.3f ratio=%.2fx\n",
             h,n,runs,ref,fast,ref/fast);
    }
  }
  printf("Attention checks passed, max_abs=%g\n",worst);
  return 0;
#else
  puts("AVX2/FMA unavailable; attention test skipped");return 77;
#endif
} catch(const std::exception &e) {fprintf(stderr,"%s\n",e.what());return 1;}
