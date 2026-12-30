#pragma once
#include <queue>
#include "data080.hpp"
// Text-only pretraining and instruction tuning on the existing 050 decoder.
// Training data is read one JSONL record at a time. Checkpoints remain usable
// by the existing 050 GUI, server and SDK.
namespace lang075 {
using namespace real050;
using uni20::Message;
using util::need;
using util::string;

enum class Stage : uint32_t { Pretrain=1, Sft=2 };
inline Stage stage(const string &s) {
  if(s=="pretrain") return Stage::Pretrain;
  if(s=="sft") return Stage::Sft;
  throw std::runtime_error("Stage must be pretrain or sft");
}
struct Record {
  string source,license,text;
  std::vector<Message> messages;
};
inline void utf8(const string &s) {
  for(size_t i=0;i<s.size();) (void)util::next(s,i);
}
template<class F> inline size_t records_file(const string &path,Stage st,F visit) {
  auto f=open_file(path.c_str(),"rb");string line;size_t row=0,count=0;
  for(;;) {
    line.clear();int ch;
    while((ch=fgetc(f.get()))!=EOF && ch!='\n') {
      need(line.size()<4*1024*1024,"JSONL line exceeds 4 MiB");line+=char(ch);
    }
    if(line.empty() && ch==EOF) break;
    ++row;
    try {
      if(row==1 && line.starts_with("\xef\xbb\xbf")) line.erase(0,3);
      if(line.find_first_not_of(" \r\t")==string::npos) continue;
      auto j=util::Parser{line}.parse();Record r;
      r.source=j.at("source").str();r.license=j.at("license").str();
      need(!r.source.empty() && !r.license.empty(),"source and license are required");
      if(st==Stage::Pretrain) {
        for(auto &[k,v]:j.obj) need(k=="source" || k=="license" || k=="text" || k=="task","Unknown pretraining field");
        if(j.obj.count("task")) need(j.at("task").str()=="text","Expected task text");
        r.text=j.at("text").str();need(!r.text.empty(),"Empty text");utf8(r.text);
      } else {
        for(auto &[k,v]:j.obj) need(k=="source" || k=="license" || k=="messages" ||
          k=="task" || k=="question" || k=="text","Unknown SFT field");
        if(j.obj.count("messages")) {
          need(!j.obj.count("question") && !j.obj.count("text"),"Use messages or question/text");
          if(j.obj.count("task")) need(j.at("task").str()=="dialogue","Expected task dialogue");
          auto &a=j.at("messages");need(a.type=='[',"messages must be an array");
          for(auto &v:a.list) {
            need(v.type=='{' && v.obj.size()==2,"Expected role and content");
            r.messages.push_back({v.at("role").str(),v.at("content").str()});
          }
        } else {
          if(j.obj.count("task")) need(j.at("task").str()=="chat","Expected task chat");
          r.messages={{"user",j.at("question").str()},{"assistant",j.at("text").str()}};
        }
        uni20::validate_messages(r.messages,true);
        for(auto &m:r.messages) {
          need(!m.content.empty() && m.content.size()<=8192,"Message must contain 1..8192 bytes");
          utf8(m.content);
        }
      }
      visit(r);++count;
    } catch(const std::exception &e) {
      throw std::runtime_error(path+" line "+std::to_string(row)+": "+e.what());
    }
  }
  need(!ferror(f.get()) && count,"Empty or unreadable dataset");return count;
}
template<class F> inline size_t records(const string &path,Stage st,F visit) {
  if(!data080::indexed(path)) return records_file(path,st,visit);
  size_t count=0;
  for(auto &shard:data080::shards(path,st==Stage::Pretrain?"pretrain":"sft"))
    count+=records_file(shard.path,st,visit);
  return count;
}
inline uint64_t fingerprint(const string &path,Stage st) {
  return data080::fingerprint(path,st==Stage::Pretrain?"pretrain":"sft");
}
// A tokenizer may receive at most 8192 bytes at once. Cut only at UTF-8 boundaries.
inline size_t boundary(const string &s,size_t pos,size_t max) {
  size_t end=std::min(s.size(),pos+max);
  while(end<s.size() && end>pos && ((unsigned char)s[end]&0xc0)==0x80) --end;
  need(end>pos,"Invalid UTF-8 boundary");return end;
}
struct Window {Ids ids,take,labels;};
inline Window make_window(const Ids &seq,size_t start,size_t first,size_t end,int prefix) {
  need(start<first && first<end && end<=seq.size(),"Invalid training window");
  Window w;w.ids.assign(seq.begin()+start,seq.begin()+end-1);
  for(size_t i=first;i<end;i++) {
    w.take.push_back(prefix+int(i-start)-1);w.labels.push_back(seq[i]);
  }
  return w;
}
template<class F> inline void windows(const Record &r,Stage st,const uni20::Tokenizer &tok,
                                      int context,F emit) {
  constexpr int prefix=2;
  int cap=context-prefix;need(cap>=8,"Context too small");
  if(st==Stage::Pretrain) {
    Ids seq{0};
    auto add=[&](int id) {
      seq.push_back(id);
      if(int(seq.size())==cap+1) {
        emit(make_window(seq,0,1,seq.size(),prefix));int last=seq.back();seq.assign(1,last);
      }
    };
    for(size_t p=0;p<r.text.size();) {
      size_t end=boundary(r.text,p,8192);
      for(int id:tok.encode(r.text.substr(p,end-p))) add(id);
      p=end;
    }
    add(1);
    if(seq.size()>1) emit(make_window(seq,0,1,seq.size(),prefix));
  } else {
    Ids history{0};
    for(auto &m:r.messages) {
      history.push_back(uni20::role_id(m.role,tok));
      auto ids=tok.encode(m.content);ids.push_back(1);
      if(m.role=="assistant") {
        // Every assistant turn contributes loss. User/system tokens only
        // condition the prediction. Long answers retain a rolling context.
        size_t p=0;
        while(p<ids.size()) {
          size_t n=std::min(ids.size()-p,size_t(std::max(1,cap/2)));
          size_t keep=std::min(history.size(),size_t(cap+1)-n);
          Ids seq(history.end()-keep,history.end());
          size_t first=seq.size();seq.insert(seq.end(),ids.begin()+p,ids.begin()+p+n);
          emit(make_window(seq,0,first,seq.size(),prefix));
          history.insert(history.end(),ids.begin()+p,ids.begin()+p+n);
          if(history.size()>size_t(cap+1)) history.erase(history.begin(),history.end()-(cap+1));
          p+=n;
        }
      } else {
        history.insert(history.end(),ids.begin(),ids.end());
        if(history.size()>size_t(cap+1)) history.erase(history.begin(),history.end()-(cap+1));
      }
    }
  }
}
template<class F> inline uint64_t scan(const string &file,Stage st,const uni20::Tokenizer &tok,
                                       int context,F emit) {
  uint64_t n=0;
  records(file,st,[&](const Record &r) {windows(r,st,tok,context,[&](Window w) {++n;emit(std::move(w));});});
  need(n>0,"No training windows");return n;
}
struct Meta {
  Stage stage=Stage::Pretrain;
  uint32_t context=128,warmup=20,patience=0,bad=0;
  uint64_t windows=0,train_hash=0,val_hash=0;
  uint32_t completed=0,steps=0;
  double best=INFINITY;
};
inline string slot_meta(const string &dir,int slot) {
  return util::join(util::join(dir,"slot"+std::to_string(slot)),"language075.bin");
}
inline void transfer(Transfer &t,Meta &s) {
  uint32_t st=uint32_t(s.stage);t.value(st);
  if(!t.write) {need(st==1 || st==2,"Invalid language stage");s.stage=Stage(st);}
  for(auto p:{&s.context,&s.warmup,&s.patience,&s.bad,&s.completed,&s.steps}) t.value(*p);
  for(auto p:{&s.windows,&s.train_hash,&s.val_hash}) t.value(*p);
  t.value(s.best);
  need(s.context>=16 && s.context<=510 && s.warmup<=1000000 && s.patience<=100000 &&
       s.windows>0 && !std::isnan(s.best) && s.best>=0,"Invalid language checkpoint metadata");
}
inline void save_meta(const string &dir,int slot,Meta &s) {
  auto path=slot_meta(dir,slot),tmp=path+".tmp";
  auto f=open_file(tmp.c_str(),"wb+");Transfer t{f.get(),true};
  char magic[]="NLTR0705";t.bytes(magic,8);transfer(t,s);
  checkpoint021::seal(f.get(),"NLCRC075");
  need(fclose(f.release())==0,"Language metadata close failed");replace_file(tmp,path);
}
inline Meta read_meta(const string &dir,int slot,const Model50 &m) {
  auto f=open_file(slot_meta(dir,slot).c_str(),"rb");
  need(!fseek(f.get(),0,SEEK_END),"Metadata seek failed");long size=ftell(f.get());
  need(size>=20 && size<=256,"Invalid metadata size");
  unsigned char tail[12];need(!fseek(f.get(),size-12,SEEK_SET) && fread(tail,1,12,f.get())==12,"Metadata read failed");
  auto crc=checkpoint021::checksum(f.get(),size-12);
  auto expected=checkpoint021::trailer(crc,"NLCRC075");
  need(!memcmp(tail,expected.data(),12),"Metadata checksum mismatch");
  need(!fseek(f.get(),0,SEEK_SET),"Metadata seek failed");Transfer t{f.get(),false};
  char magic[8];t.bytes(magic,8);need(!memcmp(magic,"NLTR0705",8),"Not a 075 training checkpoint");
  Meta s;transfer(t,s);
  need(ftell(f.get())==size-12,"Unexpected metadata bytes");
  need(s.completed==m.state.completed && s.steps==m.state.steps &&
       s.train_hash==m.state.train_hash && s.val_hash==m.state.val_hash,"Metadata and model differ");
  return s;
}
inline std::unique_ptr<Model50> load_training(const string &dir,Meta &meta) {
  string current=util::read(util::join(dir,"CURRENT"),16);
  need(current=="0" || current=="1","Invalid CURRENT");
  int first=current[0]-'0';string error;
  for(int slot:{first,1-first}) {
    try {
      auto m=load_slot(dir,slot);auto s=read_meta(dir,slot,*m);meta=s;
      if(slot!=first) fprintf(stderr,"Warning: recovered previous language checkpoint\n");
      return m;
    } catch(const std::exception &e) {error=e.what();}
  }
  throw std::runtime_error("No valid 075 training checkpoint: "+error);
}
struct Options {
  string profile="micro",init,validation;
  uint32_t epochs=3,seed=97,accum=4,context=128,warmup=20,patience=0,limit=0;
  float lr=.001f;
};
inline void validate(const Options &o) {
  need(o.epochs>=1 && o.epochs<=100000 && o.accum>=1 && o.accum<=256 &&
    o.context>=16 && o.context<=510 && o.warmup<=1000000 && o.patience<=100000 &&
    std::isfinite(o.lr) && o.lr>0 && o.lr<=.1f,"Invalid language training options");
  need(!o.patience || !o.validation.empty(),"Patience requires validation");
}
inline std::unique_ptr<Model50> initialize(const string &file,Stage st,const Options &o) {
  std::unique_ptr<Model50> m;
  if(!o.init.empty()) {
    m=real050::load(o.init);
    auto &w=*m->base->weights;
    w.epoch=0;w.opt.t=0;
    for(auto *v:{&w.opt.m,&w.opt.v,&m->heads->opt->m,&m->heads->opt->v})
      for(auto &x:*v) std::fill(x.begin(),x.end(),0.f);
    m->heads->opt->t=0;
  } else {
    auto profile=scale056::find(o.profile);need(profile,"Unknown profile");
    m=std::make_unique<Model50>();m->base=std::make_unique<uni20::Session>(64,8);
    size_t bytes=0,limit=profile->merges>128?1048576:131072;
    using Candidate=std::pair<uint64_t,string>;
    std::priority_queue<Candidate> reservoir;
    // Sample across the entire corpus so an ordered multilingual file does
    // not fit the tokenizer only on its first language.
    auto collect=[&](const string &source,const string &s) {
      for(size_t p=0;p<s.size();) {
        size_t end=boundary(s,p,8192);
        string part=s.substr(p,end-p);
        uint64_t h=align030::hash_bytes(align030::hash_start,source.data(),source.size());
        h=align030::hash_bytes(h,part.data(),part.size()) ^ uint64_t(o.seed) ^ uint64_t(p);
        h=(h^(h>>30))*0xbf58476d1ce4e5b9ull;
        h=(h^(h>>27))*0x94d049bb133111ebull;h^=h>>31;
        reservoir.emplace(h,std::move(part));bytes+=end-p;p=end;
        while(bytes>limit || reservoir.size()>4096) {
          bytes-=reservoir.top().second.size();reservoir.pop();
        }
      }
    };
    records(file,st,[&](const Record &r) {
      if(st==Stage::Pretrain) collect(r.source,r.text);
      else for(auto &msg:r.messages) collect(r.source,msg.content);
    });
    std::vector<Ids> samples;
    while(!reservoir.empty()) {
      samples.push_back(uni20::Tokenizer::bytes(reservoir.top().second));reservoir.pop();
    }
    std::reverse(samples.begin(),samples.end());
    need(!samples.empty(),"No tokenizer samples");
    m->base->tok.fit(std::move(samples),profile->merges,profile->merges>128);
    m->base->init(profile->width,profile->layers,profile->heads,o.seed);
    m->make_heads();
  }
  m->base->flags|=1;m->base->trainer={};m->base->best=INFINITY;
  m->state={};m->state.epochs=o.epochs;m->state.seed=o.seed;
  m->state.accum=o.accum;m->state.lr=o.lr;
  m->state.side=64;m->state.tiles=4;m->slot=-1;
  return m;
}
struct Metrics {
  uint64_t windows=0,tokens=0,correct=0;
  double loss=0;
  void add(const T &loss_tensor,const T &logits,const Ids &labels) {
    need(std::isfinite(loss_tensor->x[0]),"Nonfinite language loss");
    ++windows;tokens+=labels.size();loss+=double(loss_tensor->x[0])*labels.size();
    for(int i=0;i<logits->n;i++) {
      auto a=logits->x.begin()+size_t(i)*logits->d;
      correct+=int(std::max_element(a,a+logits->d)-a)==labels[i];
    }
  }
  double mean() const {return loss/std::max(uint64_t(1),tokens);}
  void print(const char *name,uint32_t epoch,uint32_t steps,double seconds) const {
    printf("%s epoch=%u steps=%u windows=%llu tokens=%llu loss=%.6f ppl=%.4f token_acc=%.2f%% seconds=%.3f\n",
      name,epoch,steps,(unsigned long long)windows,(unsigned long long)tokens,mean(),
      std::exp(std::min(20.,mean())),100.*correct/std::max(uint64_t(1),tokens),seconds);
    fflush(stdout);
  }
};
inline Metrics evaluate(Model50 &m,const string &file,Stage st,int context) {
  Metrics met;auto pre=m.image_prefix(nullptr);
  scan(file,st,m.base->tok,context,[&](Window w) {
    auto logits=m.forward(pre,w.ids,w.take);auto loss=cross_entropy(logits,w.labels);
    met.add(loss,logits,w.labels);
  });
  return met;
}
inline Metrics epoch(Model50 &m,const string &file,Meta &meta) {
  auto &base=*m.base->weights;auto &params=base.model.params;
  m.recompute=base.model.c.d>=192;
  LeafSet leaves;for(auto p:params) {leaves.insert(p.get());std::fill(p->g.begin(),p->g.end(),0.f);}
  Metrics met;uint64_t pending=0;uint32_t count=0;
  std::vector<Window> buffer;buffer.reserve(32);
  std::mt19937 rng(m.state.seed^(m.state.completed*0x9e3779b9u));
  auto step=[&] {
    if(!count) return;
    double norm=0;
    for(auto p:params) for(float g:p->g) {double v=double(g)/pending;norm+=v*v;}
    need(std::isfinite(norm),"Nonfinite language gradient");
    float factor=float(1./(double(pending)*std::max(1.,std::sqrt(norm))));
    for(auto p:params) for(float &g:p->g) g*=factor;
    uint64_t total=((meta.windows+m.state.accum-1)/m.state.accum)*m.state.epochs;
    double warm=meta.warmup?std::min(1.,double(m.state.steps+1)/meta.warmup):1.;
    double progress=double(m.state.steps)/std::max(uint64_t(1),total-1);
    float lr=m.state.lr*float(warm*(.1+.9*.5*(1+std::cos(3.141592653589793*std::clamp(progress,0.,1.)))));
    need(base.opt.t<INT_MAX-1 && m.state.steps<UINT32_MAX,"Optimizer step limit reached");
    base.opt.step(lr,0.f);++m.state.steps;
    for(auto p:params) std::fill(p->g.begin(),p->g.end(),0.f);
    pending=0;count=0;
  };
  auto flush=[&] {
    std::vector<size_t> order(buffer.size());std::iota(order.begin(),order.end(),0);
    train030::shuffle(order,rng);
    for(size_t i:order) {
      auto &w=buffer[i];auto pre=m.image_prefix(nullptr);
      auto logits=m.forward(pre,w.ids,w.take);auto loss=cross_entropy(logits,w.labels);
      met.add(loss,logits,w.labels);
      backward_accumulate(loss,V{float(w.labels.size())},leaves);
      pending+=w.labels.size();++count;
      if(count==m.state.accum) step();
    }
    buffer.clear();
  };
  scan(file,meta.stage,m.base->tok,meta.context,[&](Window w) {
    buffer.push_back(std::move(w));if(buffer.size()==32) flush();
  });
  if(!buffer.empty()) flush();step();m.recompute=false;
  need(met.windows==meta.windows,"Window count changed during training");
  ++m.state.completed;++base.epoch;return met;
}
inline void save(Model50 &m,const string &dir,Meta &meta) {
  meta.completed=m.state.completed;meta.steps=m.state.steps;
  m.save(dir);save_meta(dir,m.slot,meta);
}
inline void save_best(Model50 &m,const string &dir) {
  int slot=m.slot;string best=util::join(dir,"best");
  util::fs::create_directories(util::u8(best));int previous=-1;
  if(util::fs::exists(util::u8(util::join(best,"CURRENT")))) {
    string cur=util::read(util::join(best,"CURRENT"),16);
    need(cur=="0" || cur=="1","Invalid best CURRENT");previous=cur[0]-'0';
  }
  m.slot=previous;
  try {m.save(best);} catch(...) {m.slot=slot;throw;}
  m.slot=slot;
}
inline void run(const string &mode,const string &file,const string &dir,const Options &o) {
  bool fresh=mode=="pretrain" || mode=="sft";
  bool resume=mode=="resume";
  bool eval=mode=="eval-pretrain" || mode=="eval-sft";
  need(fresh || resume || eval,"Unknown language training mode");
  if(eval) {
    auto m=real050::load(dir);
    auto started=metrics056::Clock::now();
    auto met=evaluate(*m,file,mode=="eval-pretrain"?Stage::Pretrain:Stage::Sft,o.context);
    met.print("eval",m->state.completed,m->state.steps,metrics056::seconds(started));return;
  }
  Meta meta;std::unique_ptr<Model50> m;
  if(resume) {m=load_training(dir,meta);}
  Stage input_stage=resume?meta.stage:stage(mode);
  uint64_t train_hash=fingerprint(file,input_stage),
    val_hash=o.validation.empty()?0:fingerprint(o.validation,input_stage);
  if(fresh) {
    validate(o);need(!util::fs::exists(util::u8(dir)),"Choose a new output directory");
    need(!val_hash || train_hash!=val_hash,"Training and validation files are identical");
    m=initialize(file,stage(mode),o);
    meta.stage=stage(mode);meta.context=o.context;meta.warmup=o.warmup;meta.patience=o.patience;
    meta.train_hash=train_hash;meta.val_hash=val_hash;
    m->state.train_hash=train_hash;m->state.val_hash=val_hash;
    meta.windows=scan(file,meta.stage,m->base->tok,meta.context,[](Window){});
    if(!o.validation.empty()) scan(o.validation,meta.stage,m->base->tok,meta.context,[](Window){});
    util::fs::create_directories(util::u8(dir));save(*m,dir,meta);
  } else {
    need(train_hash==meta.train_hash && val_hash==meta.val_hash,"Training or validation data changed");
  }
  uint32_t stop=o.limit?uint32_t(std::min(uint64_t(m->state.epochs),uint64_t(m->state.completed)+o.limit)):m->state.epochs;
  while(m->state.completed<stop && !(meta.patience && meta.bad>=meta.patience)) {
    need(fingerprint(file,meta.stage)==meta.train_hash &&
      (o.validation.empty() || fingerprint(o.validation,meta.stage)==meta.val_hash),"Dataset changed during training");
    auto started=metrics056::Clock::now();auto met=epoch(*m,file,meta);
    met.print("train",m->state.completed,m->state.steps,metrics056::seconds(started));
    bool improved=false;
    if(!o.validation.empty()) {
      started=metrics056::Clock::now();
      auto val=evaluate(*m,o.validation,meta.stage,meta.context);
      val.print("validation",m->state.completed,m->state.steps,metrics056::seconds(started));
      improved=val.mean()<meta.best;
      if(improved) {meta.best=val.mean();meta.bad=0;} else ++meta.bad;
    }
    save(*m,dir,meta);
    if(improved) save_best(*m,dir);
  }
  printf("training_status=%s completed=%u/%u steps=%u peak_rss_bytes=%llu\n",
    meta.patience && meta.bad>=meta.patience?"early_stop":
      m->state.completed==m->state.epochs?"complete":"paused",
    m->state.completed,m->state.epochs,m->state.steps,(unsigned long long)metrics056::peak_bytes());
  fflush(stdout);
}
} // namespace lang075
