#pragma once
namespace compare076 {
using namespace real050;
using util::need;
using util::string;
inline string run(const string &reference,const string &packed,const string &prompt,int steps) {
  need(steps>=1 && steps<=128 && !prompt.empty(),"Invalid comparison arguments");
  struct Restore {gpu::Mode mode=gpu::current_mode();~Restore(){gpu::current_mode()=mode;}} restore;
  gpu::current_mode()=gpu::Mode::Cpu;
  auto a=real050::load(reference,true),b=packed076::load(packed);
  need(a->fingerprint==b->fingerprint,"Packed file does not match reference");
  auto &ad=a->base->weights->model;auto &bd=b->base->weights->model;
  need(ad.c.vocab==bd.c.vocab && ad.c.d==bd.c.d && ad.c.layers==bd.c.layers,"Comparison shape mismatch");
  Ids ids{0};uni20::append_message(ids,{"user",prompt},a->base->tok);ids.push_back(3);
  int cap=2+int(ids.size())+steps;
  need(cap<=ad.c.context,"Comparison exceeds trained context");
  auto ap=a->image_prefix(nullptr),bp=b->image_prefix(nullptr);
  infer050::Stream sa(ad,cap),sb(bd,cap,nullptr,b->quant.get());
  T x=sa.prefill(ap,ids),y=sb.prefill(bp,ids);
  double maxerr=0,sq=0,cos=0;int agree=0;uint64_t n=0;
  for(int i=0;i<steps;i++) {
    double dot=0,aa=0,bb=0;
    int ix=int(std::max_element(x->x.begin(),x->x.end())-x->x.begin());
    int iy=int(std::max_element(y->x.begin(),y->x.end())-y->x.begin());
    agree+=ix==iy;
    for(size_t j=0;j<x->x.size();j++) {
      double u=x->x[j],v=y->x[j],err=std::abs(u-v);
      maxerr=std::max(maxerr,err);sq+=err*err;dot+=u*v;aa+=u*u;bb+=v*v;++n;
    }
    cos+=(aa && bb)?dot/std::sqrt(aa*bb):0;
    if(i+1<steps) {x=sa.token(ix);y=sb.token(ix);}
  }
  char result[512];
  std::snprintf(result,sizeof result,
    "{\"steps\":%d,\"bits\":%d,\"top1_agree\":%d,\"max_abs\":%.8g,\"rms\":%.8g,\"mean_cosine\":%.8g,"
    "\"kv_format\":\"%s\",\"quant_bytes\":%zu}",steps,b->disk_bits,agree,maxerr,std::sqrt(sq/n),
    cos/steps,memory076::half_kv()?"f16":"f32",b->quant->bytes());
  return result;
}
} // namespace compare076
