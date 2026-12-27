#include "main.cpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>

static void env(const char *key,const char *value) {
#ifdef _WIN32
  _putenv_s(key,value);
#else
  setenv(key,value,1);
#endif
}
static float difference(neulon::T a,neulon::T b) {
  if(a->x.size()!=b->x.size()) throw std::runtime_error("Logit shape mismatch");
  float worst=0;
  for(size_t i=0;i<a->x.size();i++) {
    float e=std::abs(a->x[i]-b->x[i]);
    if(!std::isfinite(e)) throw std::runtime_error("Nonfinite logits");
    worst=std::max(worst,e);
  }
  return worst;
}
int main() try {
  using namespace neulon;
  gpu::set_mode("vulkan");
  try {(void)gpu::info();}
  catch(const std::exception &e) {fprintf(stderr,"Vulkan unavailable: %s\n",e.what());return 77;}
  for(int width:{16,64,128}) {
    av16::Decoder m({407,width,2,4,32});
    auto pre=av16::stack({embedding(m.kinds,{1}),embedding(m.kinds,{3})});
    omni::Ids ids{0,8,11,17,29,31,7};
    env("NEULON_CPU_ATTENTION","reference");
    infer050::Stream cpu(m,32);
    env("NEULON_VK_MATVEC","legacy");
    vk064::Stream legacy(m,32);
    env("NEULON_VK_MATVEC","fused");
    vk064::Stream fused(m,32);
    auto a=cpu.prefill(pre,ids),b=legacy.prefill(pre,ids),c=fused.prefill(pre,ids);
    float err=std::max(difference(a,c),difference(b,c));
    for(int id:{13,15,23}) {
      a=cpu.token(id);b=legacy.token(id);c=fused.token(id);
      err=std::max({err,difference(a,c),difference(b,c)});
    }
    cpu.rewind(4);legacy.rewind(4);fused.rewind(4);
    for(int id:{3,4}) {cpu.advance(id);legacy.advance(id);fused.advance(id);}
    a=cpu.logits();b=legacy.logits();c=fused.logits();
    err=std::max({err,difference(a,c),difference(b,c)});
    auto l=legacy.counters(),f=fused.counters();
    printf("width=%d max_abs=%g legacy_dispatches=%llu fused_dispatches=%llu\n",width,err,
           (unsigned long long)l.dispatches,(unsigned long long)f.dispatches);
    if(err>0.003f || f.dispatches>=l.dispatches)
      throw std::runtime_error("Fused matvec parity or dispatch reduction failed");
  }
  return 0;
} catch(const std::exception &e) {fprintf(stderr,"%s\n",e.what());return 1;}
