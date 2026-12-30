#pragma once
// Deterministic length-bucketed language training with optimizer-step recovery.
namespace train080 {
using namespace real050;
using lang075::Stage;
using lang075::Window;
using util::need;
constexpr size_t block_size=32;

struct Options {
  lang075::Options language;
  int batch=4;
  uint32_t checkpoint_steps=100,stop_steps=0;
};
struct Meta {
  Stage stage=Stage::Pretrain;
  uint32_t context=128,warmup=20,patience=0,bad=0,batch=4,checkpoint_steps=100;
  uint32_t completed=0,steps=0,next_batch=0;
  uint64_t windows=0,steps_epoch=0,block=0,train_hash=0,val_hash=0;
  uint64_t stat_windows=0,stat_tokens=0,stat_correct=0;
  double best=INFINITY,stat_loss=0;
};
inline string meta_path(const string &dir,int slot) {
  return util::join(util::join(dir,"slot"+std::to_string(slot)),"training080.bin");
}
inline void transfer(Transfer &t,Meta &s) {
  uint32_t st=uint32_t(s.stage);t.value(st);
  if(!t.write) {need(st==1 || st==2,"Invalid 080 stage");s.stage=Stage(st);}
  for(auto p:{&s.context,&s.warmup,&s.patience,&s.bad,&s.batch,&s.checkpoint_steps,
              &s.completed,&s.steps,&s.next_batch}) t.value(*p);
  for(auto p:{&s.windows,&s.steps_epoch,&s.block,&s.train_hash,&s.val_hash,
              &s.stat_windows,&s.stat_tokens,&s.stat_correct}) t.value(*p);
  t.value(s.best);t.value(s.stat_loss);
  need(s.context>=16 && s.context<=510 && s.warmup<=1000000 && s.patience<=100000 &&
       s.batch>=1 && s.batch<=8 && s.checkpoint_steps>=1 && s.checkpoint_steps<=1000000 &&
       s.windows && s.steps_epoch && s.block<=s.windows && s.next_batch<=block_size &&
       s.stat_correct<=s.stat_tokens && !std::isnan(s.best) && s.best>=0 &&
       std::isfinite(s.stat_loss) && s.stat_loss>=0,"Invalid 080 metadata");
}
inline void save_meta(const string &dir,int slot,Meta &s) {
  string path=meta_path(dir,slot),tmp=path+".tmp";
  auto f=open_file(tmp.c_str(),"wb+");Transfer t{f.get(),true};
  char magic[]="NLTR0801";t.bytes(magic,8);transfer(t,s);
  checkpoint021::seal(f.get(),"NLCRC080");
  need(fclose(f.release())==0,"080 metadata close failed");replace_file(tmp,path);
}
inline Meta read_meta(const string &dir,int slot,const Model50 &m) {
  auto f=open_file(meta_path(dir,slot).c_str(),"rb");
  need(media050::seek(f.get(),0,SEEK_END),"080 metadata seek failed");
  auto size=media050::tell(f.get());need(size>=20 && size<=512,"Invalid 080 metadata size");
  unsigned char tail[12];
  need(media050::seek(f.get(),size-12) && fread(tail,1,12,f.get())==12,"080 metadata read failed");
  auto crc=checkpoint021::checksum(f.get(),long(size-12));
  auto expected=checkpoint021::trailer(crc,"NLCRC080");
  need(!memcmp(tail,expected.data(),12),"080 metadata checksum mismatch");
  need(media050::seek(f.get(),0),"080 metadata seek failed");Transfer t{f.get(),false};
  char magic[8];t.bytes(magic,8);need(!memcmp(magic,"NLTR0801",8),"Not an 080 checkpoint");
  Meta s;transfer(t,s);
  need(media050::tell(f.get())==size-12 && s.completed==m.state.completed &&
       s.steps==m.state.steps && s.train_hash==m.state.train_hash &&
       s.val_hash==m.state.val_hash && s.completed<=m.state.epochs,"080 model and metadata differ");
  return s;
}
inline void save(Model50 &m,const string &dir,Meta &s) {
  s.completed=m.state.completed;s.steps=m.state.steps;
  m.save(dir);save_meta(dir,m.slot,s);
}
inline std::unique_ptr<Model50> load(const string &dir,Meta &s) {
  string p=util::read(util::join(dir,"CURRENT"),16);
  need(p=="0" || p=="1","Invalid CURRENT");int first=p[0]-'0';string error;
  for(int slot:{first,1-first}) {
    try {
      auto m=load_slot(dir,slot);s=read_meta(dir,slot,*m);
      if(slot!=first) fprintf(stderr,"Warning: recovered previous 080 checkpoint\n");
      return m;
    } catch(const std::exception &e) {error=e.what();}
  }
  throw std::runtime_error("No valid 080 training checkpoint: "+error);
}
// Each batch has equal sequence length. Attention and RoPE reset at every
// sequence boundary. No padding tokens contribute to loss.
inline T batch_loss(Model50 &m,const std::vector<Window> &block,
                    const std::vector<size_t> &indices,T &logits,Ids &labels) {
  need(!indices.empty() && indices.size()<=8,"Invalid batch");
  auto &d=m.base->weights->model;
  int len=int(block[indices[0]].ids.size())+2;
  auto prefix=m.image_prefix(nullptr);
  std::vector<T> seqs;Ids take;labels.clear();
  for(size_t i=0;i<indices.size();i++) {
    auto &w=block[indices[i]];
    need(int(w.ids.size())+2==len && w.take.size()==w.labels.size(),"Invalid batch shape");
    seqs.push_back(av16::stack({prefix,embedding(d.words,w.ids)}));
    for(int t:w.take) take.push_back(int(i)*len+t);
    labels.insert(labels.end(),w.labels.begin(),w.labels.end());
  }
  auto x=av16::stack(seqs);
  for(auto &layer:d.blocks) x=m.recompute?recompute055::block(x,layer,len):layer(x,len);
  logits=d.head(omni::rms(embedding(x,take)));
  return cross_entropy(logits,labels);
}
using Batch=std::vector<size_t>;
inline std::vector<Batch> batches(const std::vector<Window> &block,int batch,uint32_t seed,
                                  uint32_t epoch,uint64_t start) {
  std::vector<size_t> order(block.size());std::iota(order.begin(),order.end(),0);
  uint64_t mixed=start*0x9e3779b97f4a7c15ull;
  std::mt19937 rng(seed ^ (epoch*0x9e3779b9u) ^ uint32_t(mixed) ^ uint32_t(mixed>>32));
  train030::shuffle(order,rng);
  std::map<size_t,Batch> buckets;std::vector<Batch> out;
  for(auto i:order) {
    auto &b=buckets[block[i].ids.size()];b.push_back(i);
    if(int(b.size())==batch) {out.push_back(std::move(b));b.clear();}
  }
  for(auto &[len,b]:buckets) if(!b.empty()) out.push_back(std::move(b));
  return out;
}
inline void plan(Model50 &m,const string &file,Meta &s,uint32_t accum) {
  std::map<size_t,uint32_t> lengths;size_t count=0;
  auto finish=[&] {
    uint64_t nb=0;
    for(auto [len,n]:lengths) nb+=(n+s.batch-1)/s.batch;
    s.steps_epoch+=(nb+accum-1)/accum;
    lengths.clear();count=0;
  };
  s.windows=lang075::scan(file,s.stage,m.base->tok,s.context,[&](Window w) {
    ++lengths[w.ids.size()];if(++count==block_size) finish();
  });
  if(count) finish();
  need(s.steps_epoch && s.steps_epoch<=uint64_t(INT_MAX-1)/m.state.epochs,
       "080 training exceeds optimizer step limit");
}
struct Pause {};
inline void epoch(Model50 &m,const string &dir,const string &file,Meta &s,
                  uint32_t stop_steps,uint32_t &run_steps) {
  auto &base=*m.base->weights;auto &params=base.model.params;
  m.recompute=base.model.c.d>=192;
  LeafSet leaves;for(auto p:params) {leaves.insert(p.get());std::fill(p->g.begin(),p->g.end(),0.f);}
  uint64_t pending=0;uint32_t micro=0;
  auto update=[&] {
    if(!micro) return;
    double norm=0;
    for(auto p:params) for(float g:p->g) {double v=double(g)/pending;norm+=v*v;}
    need(std::isfinite(norm),"Nonfinite 080 gradient");
    float factor=float(1./(double(pending)*std::max(1.,std::sqrt(norm))));
    for(auto p:params) for(float &g:p->g) g*=factor;
    double warm=s.warmup?std::min(1.,double(m.state.steps+1)/s.warmup):1.;
    double progress=double(m.state.steps)/std::max(uint64_t(1),s.steps_epoch*m.state.epochs-1);
    float lr=m.state.lr*float(warm*(.1+.9*.5*(1+std::cos(3.141592653589793*std::clamp(progress,0.,1.)))));
    need(base.opt.t<INT_MAX-1 && m.state.steps<UINT32_MAX,"Optimizer step limit reached");
    base.opt.step(lr,0.f);++m.state.steps;++run_steps;
    for(auto p:params) std::fill(p->g.begin(),p->g.end(),0.f);
    pending=0;micro=0;
  };
  std::vector<Window> block;block.reserve(block_size);uint64_t start=0;
  auto process=[&] {
    uint64_t end=start+block.size();
    if(end<=s.block) {start=end;block.clear();return;}
    need(start==s.block,"Invalid 080 data cursor");
    auto groups=batches(block,s.batch,m.state.seed,m.state.completed,start);
    size_t first=s.next_batch;need(first<groups.size(),"Invalid 080 batch cursor");
    for(size_t i=first;i<groups.size();i++) {
      T logits;Ids labels;
      auto loss=batch_loss(m,block,groups[i],logits,labels);
      lang075::Metrics met;met.add(loss,logits,labels);
      s.stat_windows+=groups[i].size();s.stat_tokens+=met.tokens;
      s.stat_correct+=met.correct;s.stat_loss+=met.loss;
      backward_accumulate(loss,V{float(labels.size())},leaves);
      pending+=labels.size();++micro;
      bool last=i+1==groups.size();
      if(last) {s.block=end;s.next_batch=0;} else s.next_batch=uint32_t(i+1);
      if(micro==m.state.accum || last) {
        update();
        bool pause=stop_steps && run_steps>=stop_steps;
        if(pause || m.state.steps%s.checkpoint_steps==0) {
          save(m,dir,s);
          printf("checkpoint080 epoch=%u steps=%u windows=%llu/%llu\n",m.state.completed,
            m.state.steps,(unsigned long long)s.block,(unsigned long long)s.windows);fflush(stdout);
        }
        if(pause) throw Pause{};
      }
    }
    start=end;block.clear();
  };
  uint64_t n=lang075::scan(file,s.stage,m.base->tok,s.context,[&](Window w) {
    block.push_back(std::move(w));if(block.size()==block_size) process();
  });
  if(!block.empty()) process();
  need(n==s.windows && s.block==s.windows && !s.next_batch && !micro,"080 dataset cursor mismatch");
  m.recompute=false;++m.state.completed;++base.epoch;
}
inline void run(const string &mode,const string &file,const string &dir,const Options &o) {
  bool fresh=mode=="pretrain" || mode=="sft",resume=mode=="resume";
  need(fresh || resume,"Unknown 080 mode");
  // Resume discovers the stage from its checkpoint before verifying shards.
  Stage input_stage=mode=="pretrain"?Stage::Pretrain:Stage::Sft;
  Meta s;std::unique_ptr<Model50> m;
  if(resume) {m=load(dir,s);input_stage=s.stage;}
  uint64_t train_hash=lang075::fingerprint(file,input_stage);
  uint64_t val_hash=o.language.validation.empty()?0:lang075::fingerprint(o.language.validation,input_stage);
  if(fresh) {
    lang075::validate(o.language);
    need(o.batch>=1 && o.batch<=8 && o.checkpoint_steps>=1 && o.checkpoint_steps<=1000000,
         "Invalid 080 batch or checkpoint interval");
    need(!util::fs::exists(util::u8(dir)),"Choose a new output directory");
    need(!val_hash || train_hash!=val_hash,"Training and validation files are identical");
    s.stage=lang075::stage(mode);s.context=o.language.context;s.warmup=o.language.warmup;
    s.patience=o.language.patience;s.batch=o.batch;s.checkpoint_steps=o.checkpoint_steps;
    s.train_hash=train_hash;s.val_hash=val_hash;
    m=lang075::initialize(file,s.stage,o.language);
    m->state.train_hash=train_hash;m->state.val_hash=val_hash;
    plan(*m,file,s,m->state.accum);
    if(val_hash) lang075::scan(o.language.validation,s.stage,m->base->tok,s.context,[](Window){});
    util::fs::create_directories(util::u8(dir));save(*m,dir,s);
  } else {
    need(train_hash==s.train_hash && val_hash==s.val_hash,"Training or validation data changed");
    if(o.checkpoint_steps) {need(o.checkpoint_steps<=1000000,"Invalid checkpoint interval");s.checkpoint_steps=o.checkpoint_steps;}
  }
  uint32_t run_steps=0;
  try {
    while(m->state.completed<m->state.epochs && !(s.patience && s.bad>=s.patience)) {
      need(lang075::fingerprint(file,s.stage)==s.train_hash &&
        (o.language.validation.empty() || lang075::fingerprint(o.language.validation,s.stage)==s.val_hash),
        "Dataset changed during training");
      auto started=metrics056::Clock::now();
      epoch(*m,dir,file,s,o.stop_steps,run_steps);
      lang075::Metrics met;met.windows=s.stat_windows;met.tokens=s.stat_tokens;
      met.correct=s.stat_correct;met.loss=s.stat_loss;
      met.print("train080",m->state.completed,m->state.steps,metrics056::seconds(started));
      bool improved=false;
      if(val_hash) {
        started=metrics056::Clock::now();auto val=lang075::evaluate(*m,o.language.validation,s.stage,s.context);
        val.print("validation080",m->state.completed,m->state.steps,metrics056::seconds(started));
        improved=val.mean()<s.best;
        if(improved) {s.best=val.mean();s.bad=0;} else ++s.bad;
      }
      s.stat_windows=s.stat_tokens=s.stat_correct=0;s.stat_loss=0;
      save(*m,dir,s);
      if(improved) lang075::save_best(*m,dir);
    }
  } catch(const Pause &) {
    printf("training_status=paused completed=%u/%u steps=%u\n",m->state.completed,m->state.epochs,m->state.steps);
    return;
  }
  printf("training_status=%s completed=%u/%u steps=%u peak_rss_bytes=%llu\n",
    s.patience && s.bad>=s.patience?"early_stop":"complete",m->state.completed,m->state.epochs,
    m->state.steps,(unsigned long long)metrics056::peak_bytes());
}
}
