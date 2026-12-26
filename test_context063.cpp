#include "main.cpp"
#include <cstdio>
static float difference(neulon::T a,neulon::T b) {
  if(a->x.size()!=b->x.size()) throw std::runtime_error("logit shape mismatch");
  float e=0;for(size_t i=0;i<a->x.size();i++) e=std::max(e,std::abs(a->x[i]-b->x[i]));
  return e;
}
static void env(const char *key,const char *value) {
#ifdef _WIN32
  _putenv_s(key,value);
#else
  setenv(key,value,1);
#endif
}
int main(int argc,char **argv) try {
  using namespace neulon;
  gpu::set_mode("cpu");env("NEULON_INFER","fast");
  av16::Decoder m({407,32,2,4,64});
  auto p=av16::stack({embedding(m.kinds,{1}),embedding(m.kinds,{3})});
  infer050::Stream cached(m,8),fresh(m,64);
  omni::Ids first{0,8,11,17,29},second{0,8,11,23,31,42,43,44,45};
  cached.prefill(p,first);
  cached.reserve_capacity(32);
  cached.rewind(p->n+3);
  for(size_t i=3;i<second.size();i++) cached.advance(second[i]);
  float e=difference(cached.logits(),fresh.prefill(p,second));
  e=std::max(e,difference(cached.token(55),fresh.token(55)));
  if(e>0.001f || cached.position()!=int(second.size())+p->n+1) throw std::runtime_error("rewind parity failed");
  bool rejected=false;try {cached.rewind(cached.position()+1);} catch(...) {rejected=true;}
  if(!rejected) throw std::runtime_error("invalid rewind accepted");
  printf("KV resize/rewind parity max_abs=%g bytes=%zu passed\n",e,cached.kv_bytes());
  env("NEULON_CONTEXT","128");env("NEULON_PREFILL_CHUNK","7");
  infer050::Stream extended(m,100), incremental(m,100);
  omni::Ids long_ids;for(int i=0;i<73;i++) long_ids.push_back((i*13+4)%407);
  auto long_logits=extended.prefill(p,long_ids);
  incremental.reset(p);neulon::T step;
  for(int id:long_ids) step=incremental.token(id);
  float long_error=difference(long_logits,step);
  if(long_error>0.001f) throw std::runtime_error("chunked extended context parity failed");
  printf("extended chunked context max_abs=%g passed\n",long_error);
  env("NEULON_CONTEXT","");env("NEULON_PREFILL_CHUNK","");
  if(argc>1) {
    std::unique_ptr<nl50,decltype(&nl50_close)> a(nl50_open(argv[1]),nl50_close);
    std::unique_ptr<nl50,decltype(&nl50_close)> b(nl50_open(argv[1]),nl50_close);
    if(!a || !b) throw std::runtime_error(nl_error());
    nl20_message one[]={{"user","hello"}};
    nl20_message two[]={{"user","hello"},{"assistant","hi"},{"user","how are you?"}};
    env("NEULON_KV_REUSE","1");
    if(!nl50_complete(a.get(),one,1,3)) throw std::runtime_error(nl_error());
    auto res=nl50_complete(a.get(),two,3,3);if(!res) throw std::runtime_error(nl_error());
    std::string expected=res;
    std::string stats=nl50_cache_stats(a.get());
    if(stats.find("\"hits\":0")!=std::string::npos) throw std::runtime_error("missing cache hit");
    env("NEULON_KV_REUSE","0");
    res=nl50_complete(b.get(),two,3,3);
    if(!res || expected!=res) throw std::runtime_error("cached chat differs from fresh chat");
    if(nl50_cache_clear(a.get()) || std::string(nl50_cache_stats(a.get())).find("\"kv_bytes\":0")==std::string::npos)
      throw std::runtime_error("cache clear failed");
    printf("chat reuse/clear parity passed %s\n",stats.c_str());
  }
  return 0;
} catch(const std::exception &e) {fprintf(stderr,"%s\n",e.what());return 1;}
