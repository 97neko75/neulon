#include "main.cpp"
#include <chrono>
#include <cstdio>
#include <numeric>

using Clock=std::chrono::steady_clock;
using namespace neulon;
using omni::Ids;
static double ms(Clock::time_point t) {
  return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}
struct Result {double prefill,decode;double checksum;};
template<class Stream>
static Result run(av16::Decoder &m,T pre,const Ids &prompt,const Ids &steps,
                  const infer050::Packed *packed=nullptr,const infer050::Quant *quant=nullptr) {
  auto start=Clock::now();
  std::unique_ptr<Stream> stream;
  if constexpr(std::is_same_v<Stream,infer050::Stream>)
    stream=std::make_unique<Stream>(m,pre->n+int(prompt.size()+steps.size()),packed,quant);
  else stream=std::make_unique<Stream>(m);
  T out;
  if constexpr(std::is_same_v<Stream,infer050::Stream>) {
    out=stream->prefill(pre,prompt);
  } else {
    stream->reset(pre);
    for(int id:prompt) out=stream->token(id);
  }
  double p=ms(start);start=Clock::now();double sum=out->x[0];
  for(int id:steps) {out=stream->token(id);sum+=out->x[0];}
  return {p,ms(start),sum};
}
static void parity(omni::Config c,int threads,int n) {
  cpu::threads=threads;
  av16::Decoder model(c);
  auto pre=av16::stack({embedding(model.kinds,{1}),embedding(model.kinds,{3})});
  av16::Stream ref(model);infer050::Stream fast(model,c.context);
  ref.reset(pre);fast.reset(pre);
  float maxerr=0;int matches=0;
  for(int t=0;t<n;t++) {
    int id=(t*31+7)%c.vocab;
    auto a=ref.token(id),b=fast.token(id);
    for(size_t j=0;j<a->x.size();j++) maxerr=std::max(maxerr,std::abs(a->x[j]-b->x[j]));
    matches+=std::max_element(a->x.begin(),a->x.end())-a->x.begin()==
             std::max_element(b->x.begin(),b->x.end())-b->x.begin();
  }
  printf("parity width=%d layers=%d vocab=%d threads=%d steps=%d max_abs=%.8g top1=%d/%d\n",
         c.d,c.layers,c.vocab,threads,n,maxerr,matches,n);
  check(maxerr<0.001f && matches==n);
  if(threads==4) {
    infer050::Packed packed(model);
    infer050::Stream fast_packed(model,c.context,&packed);
    omni::Ids ids{7,11,31,42,19};
    ref.reset(pre);T a;for(int id:ids) a=ref.token(id);
    auto b=fast_packed.prefill(pre,ids);
    for(int step=0;step<n;step++) {
      float e=0;
      for(size_t j=0;j<a->x.size();j++) e=std::max(e,std::abs(a->x[j]-b->x[j]));
      check(e<0.001f);maxerr=std::max(maxerr,e);
      a=ref.token((step*31+7)%c.vocab);
      b=fast_packed.token((step*31+7)%c.vocab);
    }
    printf("packed_parity width=%d max_abs=%.8g passed\n",c.d,maxerr);
  }
  for(int length:{1,3,7,16,31}) {
    omni::Ids ids;
    for(int j=0;j<length;j++) ids.push_back((j*31+7)%c.vocab);
    ref.reset(pre);
    T a;for(int id:ids) a=ref.token(id);
    auto b=fast.prefill(pre,ids);
    auto compare=[&](T x,T y) {
      float e=0;
      for(size_t j=0;j<x->x.size();j++) e=std::max(e,std::abs(x->x[j]-y->x[j]));
      check(e<0.001f);maxerr=std::max(maxerr,e);
    };
    compare(a,b);compare(ref.token(17),fast.token(17));
  }
  printf("prefill_and_cached_decode width=%d threads=%d max_abs=%.8g passed\n",c.d,threads,maxerr);
}
static double median(std::vector<double> x) {
  std::sort(x.begin(),x.end());return x[x.size()/2];
}
static void mode(const char *v) {
#ifdef _WIN32
  _putenv_s("NEULON_INFER",v);
#else
  setenv("NEULON_INFER",v,1);
#endif
}
// Compare quantized projections against an independently dequantized sum,
// including non-vector-aligned output dimensions.
static void quant_kernel_check() {
  av16::Decoder m({407,32,2,4,64});
  infer050::QuantLinear q(m.head);
  infer050::Pool pool;
  V x(size_t(5)*q.input),y(size_t(5)*q.output);
  for(size_t i=0;i<x.size();i++) x[i]=std::sin(float(i)*.37f);
  infer050::qproject<1>(pool,x,5,{&q},{y.data()});
  float maxerr=0;
  for(int r=0;r<5;r++) for(int j=0;j<q.output;j++) {
    double sum=0;
    for(int i=0;i<q.input;i++)
      sum+=double(x[size_t(r)*q.input+i])*int(q.weight[size_t(i)*q.output+j]);
    float expected=float(sum*q.scale[j]+q.bias[j]);
    maxerr=std::max(maxerr,std::abs(expected-y[size_t(r)*q.output+j]));
  }
  printf("int8_kernel max_abs=%.8g rows=5 output=%d\n",maxerr,q.output);
  check(maxerr<0.0002f);
}
static void quant_quality(av16::Decoder &m,bool synthetic=true) {
  cpu::threads=4;
  auto start=Clock::now();
  infer050::Quant quant(m);
  printf("int8_pack_ms=%.2f cache_bytes=%zu\n",ms(start),quant.bytes());
  auto pre=av16::stack({embedding(m.kinds,{1}),embedding(m.kinds,{3})});
  int count=std::min(16,m.c.context-4);
  check(count>=2);
  Ids ids;for(int i=0;i<count;i++) ids.push_back(4+(i*31+7)%(m.c.vocab-4));
  infer050::Stream ref(m,m.c.context),q(m,m.c.context,nullptr,&quant);
  T a=ref.prefill(pre,ids),b=q.prefill(pre,ids);
  double sq=0,ref_sq=0;float maxerr=0;int top=0,observed=0;
  auto compare=[&] {
    int ia=0,ib=0;
    for(int j=0;j<m.c.vocab;j++) {
      check(std::isfinite(a->x[j]) && std::isfinite(b->x[j]));
      double e=double(a->x[j])-b->x[j];sq+=e*e;ref_sq+=double(a->x[j])*a->x[j];
      maxerr=std::max(maxerr,float(std::abs(e)));
      if(a->x[j]>a->x[ia]) ia=j;
      if(b->x[j]>b->x[ib]) ib=j;
    }
    top+=ia==ib;observed++;
  };
  compare();
  for(int i=0;i<3;i++) {
    int id=4+(i*17+101)%(m.c.vocab-4);
    a=ref.token(id);b=q.token(id);compare();
  }
  double rms=std::sqrt(sq/(double(observed)*m.c.vocab));
  printf("int8_logits max_abs=%.8g rms=%.8g relative_l2=%.8g top1=%d/%d\n",
    maxerr,rms,std::sqrt(sq/std::max(ref_sq,1e-30)),top,observed);
  check(std::isfinite(rms));
  if(synthetic) check(rms<0.2);
}
static void check_model(const char *dir,const char *image,const char *audio) {
  mode("fast");
  auto full=real050::load(dir);
  std::unique_ptr<nl50,decltype(&nl50_close)> handle(nl50_open(dir),nl50_close);
  if(!handle) throw std::runtime_error(nl_error());
  auto &loaded=*handle->model;
  check(loaded.base->weights->inference_only && loaded.base->weights->opt.m.empty());
  auto &a=full->base->weights->model.params,&b=loaded.base->weights->model.params;
  check(a.size()==b.size());
  for(size_t i=0;i<a.size();i++) {
    check(a[i]->x==b[i]->x && b[i]->g.empty());
  }
  nl20_message msg[]={{"user","你好，你是谁？"}};
  auto run=[&](const char *m) {
    mode(m);
    const char *text=nl50_complete(handle.get(),msg,1,16);
    if(!text) throw std::runtime_error(nl_error());
    std::string chat=text;
    text=nl50_predict(handle.get(),"caption",image,"",16);
    if(!text) throw std::runtime_error(nl_error());
    std::string caption=text;
    text=nl50_predict(handle.get(),"audio_class",audio,"",16);
    if(!text) throw std::runtime_error(nl_error());
    return std::array<std::string,3>{chat,caption,text};
  };
  auto reference=run("reference"),fast=run("fast"),packed=run("packed");
  check(reference==fast && reference==packed);
  auto int8=run("int8");
  check(!int8[0].empty() && !int8[1].empty() && !int8[2].empty());
  puts("native checkpoint, chat, caption, audio, packed parity and int8 execution passed");
}
static void check_compact(const char *dir,const char *image,const char *audio) {
  mode("int8");
  std::unique_ptr<nl50,decltype(&nl50_close)> normal(nl50_open(dir),nl50_close);
  if(!normal) throw std::runtime_error(nl_error());
  mode("int8-compact");
  std::unique_ptr<nl50,decltype(&nl50_close)> compact(nl50_open(dir),nl50_close);
  if(!compact) throw std::runtime_error(nl_error());
  auto &m=compact->model->base->weights->model;
  check(m.head.w->x.empty() && m.blocks[0].q.w->x.empty() && !m.image.w->x.empty());
  check(compact->model->released_bytes>compact->model->quant->bytes());
  nl20_message msg[]={{"user","你好，你是谁？"}};
  auto compare=[&](const char *task,const char *input) {
    auto call=[&](nl50 *h) {
      const char *v=nl50_predict(h,task,input,std::strcmp(task,"chat")==0?"你好":"",12);
      if(!v) throw std::runtime_error(nl_error());
      return std::string(v);
    };
    check(call(normal.get())==call(compact.get()));
  };
  compare("chat","你好");compare("caption",image);compare("audio_class",audio);
  // A compact handle remains pinned to INT8 even if the environment changes.
  mode("reference");
  const char *a=nl50_complete(normal.get(),msg,1,8);
  if(!a) throw std::runtime_error(nl_error());
  std::string expected;
  mode("int8");
  a=nl50_complete(normal.get(),msg,1,8);
  if(!a) throw std::runtime_error(nl_error());
  expected=a;mode("reference");
  const char *b=nl50_complete(compact.get(),msg,1,8);
  if(!b) throw std::runtime_error(nl_error());
  check(expected==b);
  puts("compact INT8 release, chat, caption, audio and pinned-mode checks passed");
}
int main(int argc,char **argv) try {
  auto arguments=util::args(argc,argv);
  argc=int(arguments.size());
  auto arg=[&](int i) {return arguments.at(i).c_str();};
  gpu::set_mode("cpu");
  if(argc==2 && std::string(arg(1))=="--check-int8") {
    quant_kernel_check();
    av16::Decoder small({407,32,2,4,64}),medium({426,192,3,8,64});
    quant_quality(small);quant_quality(medium);
    puts("int8 checks passed");return 0;
  }
  if(argc==5 && std::string(arg(1))=="--check-compact-model") {
    check_compact(arg(2),arg(3),arg(4));return 0;
  }
  if(argc==3 && std::string(arg(1))=="--check-int8-model") {
    mode("fast");
    std::unique_ptr<nl50,decltype(&nl50_close)> handle(nl50_open(arg(2)),nl50_close);
    if(!handle) throw std::runtime_error(nl_error());
    quant_quality(handle->model->base->weights->model,false);
    puts("int8 model comparison passed");return 0;
  }
  if(argc==5 && std::string(arg(1))=="--check-model") {
    check_model(arg(2),arg(3),arg(4));return 0;
  }
  if(argc==1 || std::string(arg(1))=="--check") {
    for(int threads:{1,4,8}) {
      parity({407,32,2,4,64},threads,12);
      parity({426,192,3,8,64},threads,12);
    }
    puts("inference parity passed");return 0;
  }
  if(std::string(arg(1))=="--check-large") {
    parity({4096,512,26,16,512},4,4);
    puts("large inference parity passed");return 0;
  }
  bool pack=std::string(arg(1))=="--bench-packed";
  bool int8=std::string(arg(1))=="--bench-int8";
  if((std::string(arg(1))!="--bench" && !pack && !int8) || argc!=7) {
    fprintf(stderr,"usage: neulon-infer-bench --bench|--bench-packed|--bench-int8 PROFILE THREADS PROMPT_TOKENS DECODE_TOKENS RUNS\n");
    return 2;
  }
  auto profile=scale056::find(arg(2));check(profile);
  int threads=atoi(arg(3)),pn=atoi(arg(4)),dn=atoi(arg(5)),runs=atoi(arg(6));
  check(threads>=1 && threads<=8 && pn>=1 && dn>=1 && pn+dn+2<=512 && runs>=1 && runs<=9);
  cpu::threads=threads;
  omni::Config c{4096,profile->width,profile->layers,profile->heads,512};
  av16::Decoder m(c);
  std::unique_ptr<infer050::Packed> packed;
  if(pack) {
    auto start=Clock::now();packed=std::make_unique<infer050::Packed>(m);
    printf("packing_ms=%.2f\n",ms(start));fflush(stdout);
  }
  std::unique_ptr<infer050::Quant> quant;
  if(int8) {
    auto start=Clock::now();quant=std::make_unique<infer050::Quant>(m);
    printf("int8_pack_ms=%.2f cache_bytes=%zu\n",ms(start),quant->bytes());fflush(stdout);
  }
  auto pre=av16::stack({embedding(m.kinds,{1}),embedding(m.kinds,{3})});
  Ids prompt,steps;
  for(int i=0;i<pn;i++) prompt.push_back(4+(i*31+7)%(c.vocab-4));
  for(int i=0;i<dn;i++) steps.push_back(4+(i*17+101)%(c.vocab-4));
  std::vector<double> rp,rd,fp,fd;
  for(int i=0;i<runs;i++) {
    auto r=int8?run<infer050::Stream>(m,pre,prompt,steps):run<av16::Stream>(m,pre,prompt,steps);
    auto f=run<infer050::Stream>(m,pre,prompt,steps,packed.get(),quant.get());
    rp.push_back(r.prefill);rd.push_back(r.decode);fp.push_back(f.prefill);fd.push_back(f.decode);
    printf("run=%d reference_prefill_ms=%.2f fast_prefill_ms=%.2f reference_decode_ms=%.2f fast_decode_ms=%.2f checksum_delta=%.6g\n",
           i+1,r.prefill,f.prefill,r.decode,f.decode,std::abs(r.checksum-f.checksum));
    fflush(stdout);
  }
  if(int8) puts("reference=fast_fp32 fast=int8_weight_only");
  printf("profile=%s threads=%d prompt=%d decode=%d runs=%d\n",arg(2),threads,pn,dn,runs);
  printf("median_reference_prefill_ms=%.2f median_fast_prefill_ms=%.2f speedup=%.3fx\n",
         median(rp),median(fp),median(rp)/median(fp));
  printf("median_reference_decode_tok_s=%.2f median_fast_decode_tok_s=%.2f speedup=%.3fx\n",
         dn*1000./median(rd),dn*1000./median(fd),median(rd)/median(fd));
  return 0;
} catch(const std::exception &e) {fprintf(stderr,"error: %s\n",e.what());return 1;}
