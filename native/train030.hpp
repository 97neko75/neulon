#pragma once
namespace train030 {
using namespace neulon;
using util::need;
using util::string;
using uni20::Session;
using trainstate030::State;
struct Options {
  string init, pairs, validation, pair_validation;
  uni20::TrainOptions base;
  State state;
  int limit=0;
  Options() {
    state.active=true;state.epochs=10;state.batch=4;state.accumulation=1;
    state.warmup=0;state.patience=0;state.seed=97;
    state.lr=.001f;state.decay=.01f;state.alignment=1;
    state.temperature=.07f;state.clip=1;
  }
};
inline uint64_t signature(const string &path) {
  // Hash source bytes and referenced files, independent of platform DSP math.
  uint64_t h=align030::hash_file(path);std::map<string,uint64_t> hashes;
  uni20::records(path,[&](const uni20::Record &r) {
    for(auto &file:{r.image,r.audio,r.target}) if(!file.empty()) {
      if(!hashes.count(file)) hashes[file]=align030::hash_file(file);
      uint64_t v=hashes.at(file);h=align030::hash_bytes(h,&v,sizeof v);
    }
  });
  return h;
}
inline void shuffle(std::vector<size_t> &v,std::mt19937 &rng) {
  for(size_t i=v.size();i>1;i--) {
    uint32_t bound=uint32_t(i), threshold=uint32_t(-bound)%bound, r;
    do {r=rng();} while(r<threshold);
    std::swap(v[i-1],v[r%bound]);
  }
}
struct Task {int kind;std::vector<size_t> ids;};
inline std::vector<Task> tasks(size_t count,const align030::Pairs *pairs,int batch,
                               uint32_t seed,uint32_t epoch) {
  std::mt19937 rng(seed^(epoch*0x9e3779b9u));
  std::vector<Task> out;
  std::vector<size_t> gen(count);std::iota(gen.begin(),gen.end(),0);
  shuffle(gen,rng);
  for(size_t i=0;i<gen.size();) {
    size_t end=std::min(gen.size(),i+size_t(batch));
    out.push_back({0,{gen.begin()+i,gen.begin()+end}});i=end;
  }
  if(pairs) for(int kind=1;kind<=2;kind++) {
    std::vector<size_t> ids;
    for(size_t i=0;i<pairs->meta.size();i++) if(pairs->meta[i].kind==kind) ids.push_back(i);
    if(ids.empty()) continue;
    need(ids.size()>=2,"Each training pair modality needs at least two records");
    shuffle(ids,rng);
    for(size_t i=0;i<ids.size();) {
      size_t n=std::min(size_t(batch),ids.size()-i);
      if(ids.size()-i-n==1) {if(n>2) --n;else ++n;}
      out.push_back({kind,{ids.begin()+i,ids.begin()+i+n}});i+=n;
    }
  }
  std::vector<size_t> order(out.size());std::iota(order.begin(),order.end(),0);
  shuffle(order,rng);
  std::vector<Task> shuffled;shuffled.reserve(out.size());
  for(auto i:order) shuffled.push_back(std::move(out[i]));
  return shuffled;
}
inline float rate(const State &s) {
  if(s.warmup && s.steps<s.warmup) return s.lr*float(s.steps+1)/s.warmup;
  double progress=double(s.steps-s.warmup)/std::max(1u,s.total_steps-s.warmup-1);
  return s.lr*float(.1+.9*.5*(1+std::cos(3.141592653589793*std::clamp(progress,0.,1.))));
}
inline void step(Session &s,State &t,std::vector<V> &sums,int pending) {
  need(pending>0 && t.steps<t.total_steps && s.weights->opt.t<INT_MAX-1,"Invalid optimizer step");
  double norm=0;
  for(auto &v:sums) {
    V partial((v.size()+255)/256);
    if(gpu::run(38,partial.size(),{gpu::input(v),gpu::output(partial)},{uint32_t(v.size())}))
      for(float q:partial) norm+=double(q)/(double(pending)*pending);
    else for(float g:v) {double x=double(g)/pending;norm+=x*x;}
  }
  need(std::isfinite(norm),"Nonfinite gradient");
  float scale=float(1./(pending*std::max(1.,std::sqrt(norm)/t.clip)));
  float lr=rate(t);
  for(size_t k=0;k<sums.size();k++) {
    auto p=s.weights->model.params[k];
    if(!gpu::run(40,p->g.size(),{gpu::input(sums[k]),gpu::output(p->g)},{gpu::bits(scale)}))
      for(size_t j=0;j<p->x.size();j++) p->g[j]=sums[k][j]*scale;
    std::fill(sums[k].begin(),sums[k].end(),0.f);
  }
  s.weights->opt.step(lr,t.decay);++t.steps;
}
inline void collect(Session &s,T loss,float scale,std::vector<V> &sums) {
  for(auto p:s.weights->model.params) std::fill(p->g.begin(),p->g.end(),0.f);
  backward(loss);
  for(size_t k=0;k<sums.size();k++) {
    auto &g=s.weights->model.params[k]->g;
    if(!gpu::axpy(g,sums[k],scale))
      for(size_t j=0;j<g.size();j++) sums[k][j]+=scale*g[j];
  }
}
struct Retrieval {
  double loss=0,r1=0,r5=0,mrr=0;size_t queries=0;
};
inline Retrieval evaluate_pairs(Session &s,align030::Pairs &p,float temp) {
  Retrieval total;
  for(int kind=1;kind<=2;kind++) {
    std::vector<size_t> ids;
    for(size_t i=0;i<p.meta.size();i++) if(p.meta[i].kind==kind) ids.push_back(i);
    if(ids.empty()) continue;
    need(ids.size()<=2048,"Pair evaluation supports up to 2048 records per modality");
    int n=int(ids.size());
    std::vector<V> a,b;std::vector<align030::Meta> meta;
    for(auto i:ids) {
      auto [x,y]=p.read(s,i);a.push_back(x->x);b.push_back(y->x);meta.push_back(p.meta[i]);
    }
    std::vector<double> logits(size_t(n)*n);
    for(int i=0;i<n;i++) for(int j=0;j<n;j++)
      logits[size_t(i)*n+j]=align030::dot(a[i],b[j])/temp;
    for(int dir=0;dir<2;dir++) {
      Retrieval r;
      for(int i=0;i<n;i++) {
        auto z=[&](int j){return dir?logits[size_t(j)*n+i]:logits[size_t(i)*n+j];};
        double mx=-INFINITY,pm=-INFINITY,den=0,num=0;
        for(int j=0;j<n;j++) {mx=std::max(mx,z(j));if(align030::positive(meta[i],meta[j])) pm=std::max(pm,z(j));}
        for(int j=0;j<n;j++) {den+=std::exp(z(j)-mx);if(align030::positive(meta[i],meta[j])) num+=std::exp(z(j)-pm);}
        r.loss+=mx+std::log(den)-pm-std::log(num);
        std::vector<int> order(n);std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(),order.end(),[&](int u,int v){return z(u)>z(v);});
        int rank=1;while(rank<=n && !align030::positive(meta[i],meta[order[rank-1]])) ++rank;
        r.r1+=rank<=1;r.r5+=rank<=5;r.mrr+=1./rank;++r.queries;
      }
      printf("pair_eval modality=%s direction=%s queries=%zu loss=%.6f r1=%.4f r5=%.4f mrr=%.4f\n",
        kind==1?"image":"audio",dir?"media_to_text":"text_to_media",r.queries,
        r.loss/r.queries,r.r1/r.queries,r.r5/r.queries,r.mrr/r.queries);
      total.loss+=r.loss;total.r1+=r.r1;total.r5+=r.r5;total.mrr+=r.mrr;total.queries+=r.queries;
    }
  }
  return total;
}
inline void epoch(Session &s,av16::Pack *gen,align030::Pairs *pairs,State &t) {
  auto jobs=tasks(gen?gen->offsets.size():0,pairs,t.batch,t.seed,t.completed);
  std::vector<V> sums;
  for(auto p:s.weights->model.params) sums.emplace_back(p->x.size(),0);
  int pending=0;double gen_loss=0,align_loss=0;size_t ng=0,na=0;
  for(auto &job:jobs) {
    if(!job.kind) for(auto i:job.ids) {
      auto x=gen->read(i,s.weights->model.c);
      auto logits=s.weights->model.forward(x.media,x.ids,x.take);
      auto loss=cross_entropy(logits,x.labels);
      gen_loss+=loss->x[0]*x.labels.size();ng+=x.labels.size();
      collect(s,loss,1.f/job.ids.size(),sums);
    } else {
      std::vector<T> a,b;std::vector<align030::Meta> meta;
      for(auto i:job.ids) {
        auto [x,y]=pairs->read(s,i);a.push_back(x);b.push_back(y);meta.push_back(pairs->meta[i]);
      }
      auto loss=align030::loss(a,b,meta,t.temperature);
      align_loss+=loss->x[0];++na;collect(s,loss,t.alignment,sums);
    }
    if(++pending==int(t.accumulation)) {step(s,t,sums,pending);pending=0;}
  }
  if(pending) step(s,t,sums,pending);
  ++s.weights->epoch;++t.completed;
  printf("epoch=%u steps=%u lr=%.8f",t.completed,t.steps,rate(t));
  if(ng) printf(" text_target_loss=%.6f",gen_loss/ng);
  if(na) printf(" alignment_loss=%.6f",align_loss/na);
  puts("");fflush(stdout);
}
inline void run(const string &mode,const string &src,const string &dir,const Options &o) {
  bool fresh=mode=="train30",resume=mode=="resume30",eval=mode=="eval30";
  need(fresh || resume || eval,"Expected train30, resume30 or eval30");
  need(fresh || o.init.empty(),"Initialization is only available for a new run");
  need(!dir.empty() && o.limit>=0,"Invalid 030 arguments");
  std::unique_ptr<Session> s;
  if(fresh) {
    need(!util::fs::exists(util::u8(dir)),"Choose a new output directory");
    if(!o.init.empty()) {
      s=Session::load(util::join(o.init,"model.bin"));
      s->trainer={};s->best=INFINITY;s->weights->epoch=0;s->weights->opt.t=0;
      for(auto *mom:{&s->weights->opt.m,&s->weights->opt.v})
        for(auto &v:*mom) std::fill(v.begin(),v.end(),0.f);
      // A warm start may introduce a new generation target. Fit only its
      // codebook, preserving the vocabulary and existing modality codebooks.
      if(src!="-") {
        int added=0;
        syn17::Reservoir img(syn17::imgdim),aud(syn17::auddim);
        uni20::records(src,[&](const uni20::Record &r) {
          if(s->flags & (1<<r.kind)) return;
          added|=1<<r.kind;
          if(r.kind==1) img.add(syn17::target(r.target,false,s->book.side));
          if(r.kind==2) aud.add(syn17::target(r.target,true,s->book.side));
        });
        if(added&2) img.fit(s->book,false);
        if(added&4) aud.fit(s->book,true);
        s->flags|=added;
      }
    } else {
      need(src!="-","Training from scratch requires a generation corpus");
      s=uni20::initialize20(src,o.base,o.state.seed);
    }
  } else s=Session::load(util::join(dir,"model.bin"));
  if(resume) need(s->trainer.active,"resume30 requires a NEULM030 checkpoint");
  std::unique_ptr<av16::Pack> gen,val;
  std::unique_ptr<align030::Pairs> pairs,pval;
  if(src!="-") {gen=std::make_unique<av16::Pack>();uni20::prepare20(*gen,src,*s);}
  if(!o.validation.empty()) {val=std::make_unique<av16::Pack>();uni20::prepare20(*val,o.validation,*s);}
  if(!o.pairs.empty()) {pairs=std::make_unique<align030::Pairs>();pairs->prepare(o.pairs,*s);}
  if(!o.pair_validation.empty()) {pval=std::make_unique<align030::Pairs>();pval->prepare(o.pair_validation,*s);}
  need(gen || pairs || val || pval,"No dataset provided");
  if(eval) {
    if(gen) uni20::run_epoch(*s,*gen,false,1,1,.001f).print("eval",s->weights->epoch,s->weights->opt.t);
    if(val) uni20::run_epoch(*s,*val,false,1,1,.001f).print("validation",s->weights->epoch,s->weights->opt.t);
    float temp=s->trainer.active?s->trainer.temperature:o.state.temperature;
    if(pairs) evaluate_pairs(*s,*pairs,temp);
    if(pval) evaluate_pairs(*s,*pval,temp);
    return;
  }
  need(gen || pairs,"Training requires a corpus or pairs");
  need(!val || gen,"Generation validation requires a generation corpus");
  need(!pval || pairs,"Pair validation requires training pairs");
  need(!fresh || !o.state.patience || val || pval,"Early stopping requires validation");
  auto &t=s->trainer;
  uint64_t ds=gen?signature(src):0,vs=val?signature(o.validation):0;
  uint64_t ps=pairs?pairs->signature:0,pvs=pval?pval->signature:0;
  if(fresh) {
    t=o.state;t.data=ds;t.validation=vs;t.pairs=ps;t.pair_validation=pvs;
    t.completed=t.stale=t.steps=0;
    t.total_steps=t.warmup+1;t.validate();
    need(!pairs || t.alignment>0,"Pair training requires a positive alignment weight");
    auto jobs=tasks(gen?gen->offsets.size():0,pairs.get(),t.batch,t.seed,0);
    uint64_t total=((jobs.size()+t.accumulation-1)/t.accumulation)*t.epochs;
    need(total>0 && total<INT_MAX && t.warmup<total,"Invalid schedule or warmup");
    t.total_steps=uint32_t(total);t.validate();
    util::fs::create_directories(util::u8(dir));s->save(util::join(dir,"model.bin"));
  } else {
    need(t.data==ds && t.validation==vs && t.pairs==ps && t.pair_validation==pvs,
         "Dataset changed since checkpoint; restore the original data or start a new run");
  }
  need(!t.patience || val || pval,"Early stopping requires validation");
  uint32_t stop=o.limit?uint32_t(std::min<uint64_t>(t.epochs,uint64_t(t.completed)+o.limit)):t.epochs;
  while(t.completed<stop && !(t.patience && t.stale>=t.patience)) {
    epoch(*s,gen.get(),pairs.get(),t);
    if(val || pval) {
      double score=0;
      if(val) {auto m=uni20::run_epoch(*s,*val,false,1,1,t.lr);m.print("validation",t.completed,s->weights->opt.t);score+=m.mean();}
      if(pval) {auto r=evaluate_pairs(*s,*pval,t.temperature);score+=t.alignment*r.loss/r.queries;}
      need(std::isfinite(score),"Nonfinite validation score");
      printf("selection_score=%.6f\n",score);
      if(score<s->best) {
        s->best=score;t.stale=0;
        auto best=util::join(dir,"best");util::fs::create_directories(util::u8(best));
        s->save(util::join(best,"model.bin"));
      } else ++t.stale;
    }
    s->save(util::join(dir,"model.bin"));
  }
  printf("training_status=%s completed=%u/%u steps=%u\n",
    t.patience && t.stale>=t.patience?"early_stopped":t.completed==t.epochs?"complete":"paused",
    t.completed,t.epochs,t.steps);
}
}
