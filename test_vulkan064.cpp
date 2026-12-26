#include "main.cpp"
#include <cstdio>
static float difference(neulon::T a,neulon::T b) {
  if(a->x.size()!=b->x.size()) throw std::runtime_error("logit shape mismatch");
  float e=0;for(size_t i=0;i<a->x.size();i++) e=std::max(e,std::abs(a->x[i]-b->x[i]));
  return e;
}
int main() try {
  using namespace neulon;
  gpu::set_mode("vulkan");
  try { (void)gpu::info(); }
  catch(const std::exception &e) {fprintf(stderr,"Vulkan unavailable: %s\n",e.what());return 77;}
  av16::Decoder m({407,16,2,4,32});
  auto p=av16::stack({embedding(m.kinds,{1}),embedding(m.kinds,{3})});
  infer050::Stream cpu(m,32);vk064::Stream vk(m,32);
  omni::Ids ids{0,8,11,17};
  auto a=cpu.prefill(p,ids),b=vk.prefill(p,ids);
  float e=difference(a,b);
  for(int id:{29,31,7}) e=std::max(e,difference(cpu.token(id),vk.token(id)));
  cpu.rewind(p->n+2);vk.rewind(p->n+2);
  for(int id:{13,15}) {cpu.advance(id);vk.advance(id);}
  e=std::max(e,difference(cpu.logits(),vk.logits()));
  printf("Vulkan resident FP32 parity max_abs=%g stats=%s\n",e,vk.stats().c_str());
  if(e>0.003f) throw std::runtime_error("Resident Vulkan logits differ from CPU");
  return 0;
} catch(const std::exception &e) {fprintf(stderr,"%s\n",e.what());return 1;}
