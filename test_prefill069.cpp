#include "main.cpp"
#include <cstdio>
#include <cmath>
static void setting(const char *key,const char *value) {
#ifdef _WIN32
  _putenv_s(key,value);
#else
  setenv(key,value,1);
#endif
}
static float difference(neulon::T a,neulon::T b) {
  if(a->x.size()!=b->x.size()) throw std::runtime_error("Shape mismatch");
  float e=0;
  for(size_t i=0;i<a->x.size();i++) {
    float d=std::abs(a->x[i]-b->x[i]);
    if(!std::isfinite(d)) throw std::runtime_error("Nonfinite logits");
    e=std::max(e,d);
  }
  return e;
}
int main() try {
  using namespace neulon;
  cpu::threads=4;gpu::set_mode("cpu");
  float worst=0;
  for(int width:{32,64,128}) {
    av16::Decoder m({407,width,2,4,256});
    auto prefix=av16::stack({embedding(m.kinds,{1}),embedding(m.kinds,{3})});
    for(int chunk:{7,32,128}) for(int n:{1,7,31,65,129}) {
      std::string c=std::to_string(chunk);
      setting("NEULON_PREFILL_CHUNK",c.c_str());
      setting("NEULON_PREFILL_ATTN","serial");
      infer050::Stream serial(m,256);
      setting("NEULON_PREFILL_ATTN","parallel");
      infer050::Stream parallel(m,256);
      omni::Ids ids;
      for(int i=0;i<n;i++) ids.push_back((i*17+7)%407);
      float e=difference(serial.prefill(prefix,ids),parallel.prefill(prefix,ids));
      e=std::max(e,difference(serial.token(19),parallel.token(19)));
      serial.rewind(4);parallel.rewind(4);
      e=std::max(e,difference(serial.token(23),parallel.token(23)));
      worst=std::max(worst,e);
      if(e>0.0001f) throw std::runtime_error("Parallel prefill mismatch");
      if(n>=7 && parallel.prefill_stats().find("\"parallel_rows\":0")!=std::string::npos)
        throw std::runtime_error("Parallel path not used");
      if(serial.prefill_stats().find("\"parallel_rows\":0")==std::string::npos)
        throw std::runtime_error("Serial path used workers");
    }
  }
  printf("Prefill serial/parallel parity passed, max_abs=%g\n",worst);
  return 0;
} catch(const std::exception &e) {fprintf(stderr,"%s\n",e.what());return 1;}
