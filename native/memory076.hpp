#pragma once
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <stdexcept>
#if defined(__x86_64__) && defined(__GNUC__)
#include <cpuid.h>
#include <immintrin.h>
#endif
namespace memory076 {
inline bool low() {
  const char *p=std::getenv("NEULON_MEMORY_PROFILE");
  if(!p || !*p || !std::strcmp(p,"balanced")) return false;
  if(!std::strcmp(p,"low")) return true;
  throw std::runtime_error("NEULON_MEMORY_PROFILE must be balanced or low");
}
inline bool half_kv() {
  const char *p=std::getenv("NEULON_KV_FORMAT");
  if(!p || !*p || !std::strcmp(p,"auto")) return low();
  if(!std::strcmp(p,"f16")) return true;
  if(!std::strcmp(p,"f32")) return false;
  throw std::runtime_error("NEULON_KV_FORMAT must be auto, f16 or f32");
}
inline uint16_t half(float f) {
  uint32_t u=std::bit_cast<uint32_t>(f),sign=(u>>16)&0x8000,m=u&0x7fffff;
  int e=int((u>>23)&255)-127+15;
  if(e>=31) throw std::runtime_error("KV value outside finite FP16 range");
  if(e<=0) {
    if(e< -10) return uint16_t(sign);
    m|=0x800000;unsigned shift=14-e;
    uint32_t v=m>>shift,rem=m&((1u<<shift)-1),mid=1u<<(shift-1);
    if(rem>mid || (rem==mid && (v&1))) ++v;
    return uint16_t(sign|v);
  }
  uint32_t v=m>>13,rem=m&8191;
  if(rem>4096 || (rem==4096 && (v&1))) {if(++v==1024) {v=0;if(++e>=31) throw std::runtime_error("KV FP16 overflow");}}
  return uint16_t(sign|(uint32_t(e)<<10)|v);
}
inline float single(uint16_t h) {
  uint32_t sign=uint32_t(h&0x8000)<<16,m=h&1023,e=(h>>10)&31,u;
  if(!e) {
    if(!m) u=sign;
    else {int exp=-14;while(!(m&1024)) {m<<=1;--exp;}m&=1023;
      u=sign|(uint32_t(exp+127)<<23)|(m<<13);}
  } else if(e==31) u=sign|0x7f800000|(m<<13);
  else u=sign|((e+112)<<23)|(m<<13);
  return std::bit_cast<float>(u);
}
// Expand a row of stored FP16 values into the FP32 attention workspace.
// F16C is optional, including on otherwise AVX2-capable processors.
inline bool f16c_available() {
#if defined(__x86_64__) && defined(__GNUC__)
  static const bool available=[] {
    unsigned a,b,c,d;
    if(!__get_cpuid(1,&a,&b,&c,&d) || !(c&(1u<<29)) ||
       !(c&bit_AVX) || !(c&bit_OSXSAVE)) return false;
    unsigned lo,hi;__asm__ volatile("xgetbv" : "=a"(lo),"=d"(hi) : "c"(0));
    return (lo&6)==6;
  }();
  return available;
#else
  return false;
#endif
}
#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("avx,f16c"))) inline void unpack_vector(const uint16_t *src,float *dst,int n) {
  int i=0;
  for(;i+8<=n;i+=8) {
    auto h=_mm_loadu_si128(reinterpret_cast<const __m128i *>(src+i));
    _mm256_storeu_ps(dst+i,_mm256_cvtph_ps(h));
  }
  for(;i<n;i++) dst[i]=single(src[i]);
}
#endif
inline void unpack(const uint16_t *src,float *dst,int n,bool vectorize) {
#if defined(__x86_64__) && defined(__GNUC__)
  if(vectorize && f16c_available()) {unpack_vector(src,dst,n);return;}
#endif
  for(int i=0;i<n;i++) dst[i]=single(src[i]);
}
} // namespace memory076
