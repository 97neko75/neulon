#pragma once
#include <algorithm>
#include <cstddef>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#endif

namespace attention068 {
// Keep the reference path for unsupported shapes and for numerical comparison.
inline bool requested(bool simd,int head_width) {
  const char *mode=std::getenv("NEULON_CPU_ATTENTION");
  if(mode && *mode && std::strcmp(mode,"auto") && std::strcmp(mode,"fused") &&
     std::strcmp(mode,"reference"))
    throw std::runtime_error("NEULON_CPU_ATTENTION must be auto, fused or reference");
  bool supported=simd && (head_width==8 || head_width==16 || head_width==32 ||
                          head_width==64 || head_width==128);
  if(mode && !std::strcmp(mode,"fused") && !supported)
    throw std::runtime_error("Fused CPU attention requires AVX2/FMA and head width 8, 16, 32, 64 or 128");
  return supported && (!mode || std::strcmp(mode,"reference"));
}
#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("avx2,fma"))) inline float reduce(__m256 x) {
  float lanes[8];_mm256_storeu_ps(lanes,x);
  float sum=0;for(float v:lanes) sum+=v;return sum;
}
template<int H> __attribute__((target("avx2,fma")))
inline float dot(const float *q,const float *k) {
  __m256 a=_mm256_setzero_ps(),b=a,c=a,d=a;
  if constexpr(H>=32) {
    for(int j=0;j<H;j+=32) {
      a=_mm256_fmadd_ps(_mm256_loadu_ps(q+j),_mm256_loadu_ps(k+j),a);
      b=_mm256_fmadd_ps(_mm256_loadu_ps(q+j+8),_mm256_loadu_ps(k+j+8),b);
      c=_mm256_fmadd_ps(_mm256_loadu_ps(q+j+16),_mm256_loadu_ps(k+j+16),c);
      d=_mm256_fmadd_ps(_mm256_loadu_ps(q+j+24),_mm256_loadu_ps(k+j+24),d);
    }
    a=_mm256_add_ps(_mm256_add_ps(a,b),_mm256_add_ps(c,d));
  } else {
    for(int j=0;j<H;j+=8)
      a=_mm256_fmadd_ps(_mm256_loadu_ps(q+j),_mm256_loadu_ps(k+j),a);
  }
  return reduce(a);
}
template<int H> __attribute__((target("avx2,fma")))
inline void run(const float *q,const float *keys,const float *values,int stride,
                int count,float *scores,float *out) {
  const float scale=1.f/std::sqrt(float(H));
  float mx=-INFINITY,total=0;
  for(int t=0;t<count;t++) {
    float s=dot<H>(q,keys+std::size_t(t)*stride)*scale;
    scores[t]=s;mx=std::max(mx,s);
  }
  for(int t=0;t<count;t++) total+=(scores[t]=std::exp(scores[t]-mx));
  // Accumulate a small block of output channels in registers. The reference
  // implementation reads and writes the output once for every cached token.
  constexpr int B=H<32?H:32;
  if constexpr(H>32)
    for(int t=0;t<count;t++) scores[t]/=total;
  for(int j=0;j<H;j+=B) {
    __m256 acc[B/8];
    for(int lane=0;lane<B/8;lane++) acc[lane]=_mm256_setzero_ps();
    for(int t=0;t<count;t++) {
      float w;
      if constexpr(H>32) w=scores[t];
      else w=scores[t]/total;
      auto weight=_mm256_set1_ps(w);
      const float *v=values+std::size_t(t)*stride+j;
      for(int lane=0;lane<B/8;lane++)
        acc[lane]=_mm256_fmadd_ps(_mm256_loadu_ps(v+8*lane),weight,acc[lane]);
    }
    for(int lane=0;lane<B/8;lane++) _mm256_storeu_ps(out+j+8*lane,acc[lane]);
  }
}
__attribute__((target("avx2,fma")))
inline void dispatch(int width,const float *q,const float *keys,const float *values,
                     int stride,int count,float *scores,float *out) {
  switch(width) {
    case 8:return run<8>(q,keys,values,stride,count,scores,out);
    case 16:return run<16>(q,keys,values,stride,count,scores,out);
    case 32:return run<32>(q,keys,values,stride,count,scores,out);
    case 64:return run<64>(q,keys,values,stride,count,scores,out);
    case 128:return run<128>(q,keys,values,stride,count,scores,out);
  }
  throw std::runtime_error("Unsupported CPU attention width");
}
#endif
} // namespace attention068
