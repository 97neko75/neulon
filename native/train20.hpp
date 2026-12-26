#pragma once
namespace uni20 {
struct Record {
  std::vector<Message> messages;
  string image,audio,target;
  int kind=-1;
};
template<class F> inline void records(const string &path,F fn) {
  auto f=open_file(path.c_str(),"rb");
  auto dir=util::path(util::u8(path).parent_path());
  string line; int number=0;
  for(;;) {
    line.clear(); int ch;
    while((ch=fgetc(f.get()))!=EOF && ch!='\n') {
      need(line.size()<4*1024*1024,"Line exceeds 4 MiB");line+=char(ch);
    }
    if(line.empty() && ch==EOF) break;
    ++number;
    try {
      if(number==1 && line.starts_with("\xef\xbb\xbf")) line.erase(0,3);
      if(line.find_first_not_of(" \r\t")==string::npos) continue;
      auto j=util::Parser{line}.parse();
      for(auto &[k,v]:j.obj)
        need(k=="messages" || k=="prompt" || k=="image" || k=="audio" ||
             k=="output_image" || k=="output_audio","Unknown dataset field");
      Record r;
      auto file=[&](const string &key) {
        string p=j.get(key);return p.empty()?string():util::join(dir,p);
      };
      r.image=file("image"); r.audio=file("audio");
      if(j.obj.count("messages")) {
        need(!j.obj.count("prompt") && !j.obj.count("output_image") &&
             !j.obj.count("output_audio"),"Messages cannot have media targets");
        for(auto &m:j.at("messages").list) {
          need(m.obj.size()==2 && m.obj.count("role") && m.obj.count("content"),"Expected role and content");
          r.messages.push_back({m.at("role").str(),m.at("content").str()});
        }
        validate_messages(r.messages,true); r.kind=0;
      } else {
        string image=file("output_image"), audio=file("output_audio");
        need(image.empty()!=audio.empty(),"Expected exactly one media target");
        r.kind=image.empty()?2:1; r.target=image.empty()?audio:image;
        r.messages.push_back({"user",j.at("prompt").str()});
        validate_messages(r.messages,false);
      }
      for(auto &m:r.messages) {
        need(!m.content.empty(),"Empty message");
        Tokenizer::bytes(m.content);
      }
      fn(r);
    } catch(const std::exception &e) {
      throw std::runtime_error(path+" line "+std::to_string(number)+": "+e.what());
    }
  }
  need(!ferror(f.get()),"Dataset read failed");
}
inline void prepare20(av16::Pack &pack,const string &path,Session &s) {
  records(path,[&](const Record &r) {
    need(s.flags & (1<<r.kind),"Dataset contains a target absent from this model");
    av16::Sample x; x.media=av16::media(r.image,r.audio);
    Ids full{0};std::vector<unsigned char> mask{0};
    auto push=[&](int id,bool target){full.push_back(id);mask.push_back(target);};
    for(auto &m:r.messages) {
      bool train=r.kind==0 && m.role=="assistant";
      push(role_id(m.role,s.tok),false);
      for(int id:s.tok.encode(m.content)) push(id,train);
      push(1,train);
    }
    if(r.kind) {
      push(3,false);push(r.kind==1?syn17::image_tag:syn17::audio_tag,false);
      auto features=syn17::target(r.target,r.kind==2,s.book.side);
      auto codes=s.book.encode(features,r.kind==2);
      for(int id:codes) push(first_code+(r.kind==2?s.book.k:0)+id,true);
      push(1,true);
    }
    need(full.size()>1 && full.size()-1+x.media.prefix()<=size_t(s.weights->model.c.context),
         "Training sample exceeds context; split the conversation or media");
    for(size_t i=1;i<full.size();i++) if(mask[i]) {
      x.take.push_back(x.media.prefix()+int(i)-1);x.labels.push_back(full[i]);
    }
    need(!x.labels.empty(),"No target tokens");
    x.ids.assign(full.begin(),full.end()-1);pack.write(x);
  });
  need(!pack.offsets.empty() && !fflush(pack.file.get()),"Empty or unwritable dataset");
}
struct Metrics {
  double loss[3]{}; size_t n[3]{},correct[3]{};
  double mean() const {
    size_t total=n[0]+n[1]+n[2];
    return total?(loss[0]+loss[1]+loss[2])/total:INFINITY;
  }
  void print(const char *label,int epoch,int steps) const {
    printf("%s=%d steps=%d",label,epoch,steps);
    const char *names[]={"text","image","audio"};
    for(int i=0;i<3;i++) if(n[i])
      printf(" %s_tokens=%zu %s_loss=%.6f %s_acc=%.2f%%",
             names[i],n[i],names[i],loss[i]/n[i],names[i],100.*correct[i]/n[i]);
    printf(" mean_loss=%.6f\n",mean());fflush(stdout);
  }
};
inline Metrics run_epoch(Session &s,av16::Pack &pack,bool update,int batch,int accum,float lr) {
  auto c=s.weights->model.c;
  std::vector<size_t> order(pack.offsets.size());std::iota(order.begin(),order.end(),0);
  if(update) {std::mt19937 rng(97+s.weights->epoch);std::shuffle(order.begin(),order.end(),rng);}
  std::vector<V> sums;
  if(update) for(auto p:s.weights->model.params) sums.emplace_back(p->x.size(),0.f);
  size_t pending_tokens=0;int pending=0;Metrics m;
  auto step=[&] {
    if(!pending) return;
    double norm=0;
    for(auto &v:sums) for(float g:v) {double z=g/double(pending_tokens);norm+=z*z;}
    need(std::isfinite(norm),"Nonfinite gradient");
    float scale=float(1./(pending_tokens*std::max(1.,std::sqrt(norm))));
    for(size_t i=0;i<sums.size();i++) {
      auto &g=s.weights->model.params[i]->g;
      for(size_t j=0;j<g.size();j++) {g[j]=sums[i][j]*scale;sums[i][j]=0;}
    }
    s.weights->opt.step(lr);pending=0;pending_tokens=0;
  };
  for(size_t i:order) {
    auto x=pack.read(i,c);
    int first=x.labels[0];
    int kind=first<first_code?0:first<first_code+s.book.k?1:
             first<s.tok.base?2:0;
    // BPE tokens are allocated after the media vocabulary.
    if(first>s.tok.base) kind=0;
    if(update) for(auto p:s.weights->model.params) std::fill(p->g.begin(),p->g.end(),0.f);
    auto logits=s.weights->model.forward(x.media,x.ids,x.take);
    auto loss=cross_entropy(logits,x.labels);
    m.loss[kind]+=loss->x[0]*x.labels.size();m.n[kind]+=x.labels.size();
    for(int j=0;j<logits->n;j++) {
      auto p=logits->x.begin()+j*logits->d;
      m.correct[kind]+=int(std::max_element(p,p+logits->d)-p)==x.labels[j];
    }
    if(update) {
      backward(loss);
      for(size_t k=0;k<sums.size();k++) {
        auto &g=s.weights->model.params[k]->g;
        for(size_t j=0;j<g.size();j++) sums[k][j]+=g[j]*x.labels.size();
      }
      pending_tokens+=x.labels.size();
      if(++pending>=batch*accum) step();
    }
  }
  if(update) {step();++s.weights->epoch;}
  return m;
}
struct TrainOptions {
  string profile="micro",validation;
  int side=32,codes=32,merges=256,epochs=10,batch=4,accum=1;
  float lr=.002f;
  bool reset_best=false;
};
inline std::unique_ptr<Session> initialize20(const string &src,const TrainOptions &o,uint32_t seed=97) {
    need(o.merges>=0 && o.merges<=2048,"Invalid merge count");
    std::map<string,std::tuple<int,int,int>> profiles={
      {"micro",{32,2,4}},{"small",{64,3,4}},{"1m",{96,5,8}},{"3m",{160,6,8}}};
    need(profiles.count(o.profile),"Unknown model profile");
    auto s=std::make_unique<Session>(o.side,o.codes);
    std::vector<Ids> text;size_t bytes=0;
    syn17::Reservoir img(syn17::imgdim),aud(syn17::auddim);
    records(src,[&](const Record &r) {
      s->flags|=1<<r.kind;
      if(r.kind==1) img.add(syn17::target(r.target,false,o.side));
      if(r.kind==2) aud.add(syn17::target(r.target,true,o.side));
      for(auto &m:r.messages) if(bytes+m.content.size()<=131072) {
        text.push_back(Tokenizer::bytes(m.content));bytes+=m.content.size();
      }
    });
    need(s->flags && !text.empty(),"Empty training data");
    if(s->flags&2) img.fit(s->book,false);
    if(s->flags&4) aud.fit(s->book,true);
    s->tok.fit(std::move(text),o.merges);
    auto [d,l,h]=profiles.at(o.profile);s->init(d,l,h,seed);
    return s;
}
inline void train20(const string &mode,const string &src,const string &dir,const TrainOptions &o) {
  bool fresh=mode=="train20",update=mode!="eval20";
  need(fresh || mode=="resume20" || !update,"Expected train20, resume20 or eval20");
  need(!dir.empty() && o.epochs>=1 && o.epochs<10000000 && o.batch>=1 && o.batch<=64 &&
       o.accum>=1 && o.accum<=256 && o.lr>0 && o.lr<=.1f && o.merges>=0 && o.merges<=2048,
       "Invalid training settings");
  string model=util::join(dir,"model.bin");
  std::unique_ptr<Session> s;
  if(fresh) {
    need(!util::fs::exists(util::u8(model)) &&
         !util::fs::exists(util::u8(util::join(dir,"best/model.bin"))),"Choose a new model directory");
    s=initialize20(src,o);
  } else {
    s=Session::load(model);
    need(!update || !s->trainer.active,"Use resume30 for a NEULM030 checkpoint");
  }
  if(o.reset_best) {
    need(update && !o.validation.empty(),"Resetting best requires validation");
    s->best=INFINITY;
  }
  av16::Pack pack;prepare20(pack,src,*s);
  std::unique_ptr<av16::Pack> val;
  if(update && !o.validation.empty()) {
    val=std::make_unique<av16::Pack>();prepare20(*val,o.validation,*s);
  }
  if(fresh) {util::fs::create_directories(util::u8(dir));s->save(model);}
  printf("NEULM021 samples=%zu vocab=%zu merges=%zu flags=%d\n",
         pack.offsets.size(),s->tok.pieces.size(),s->tok.merges.size(),s->flags);
  if(!update) {
    auto m=run_epoch(*s,pack,false,o.batch,o.accum,o.lr);
    m.print("eval",s->weights->epoch,s->weights->opt.t);return;
  }
  for(int ep=0;ep<o.epochs;ep++) {
    auto m=run_epoch(*s,pack,true,o.batch,o.accum,o.lr);
    m.print("epoch",s->weights->epoch,s->weights->opt.t);
    if(val) {
      auto v=run_epoch(*s,*val,false,o.batch,o.accum,o.lr);
      v.print("validation",s->weights->epoch,s->weights->opt.t);
      if(v.mean()<s->best) {
        s->best=v.mean();
        auto bestdir=util::join(dir,"best");
        util::fs::create_directories(util::u8(bestdir));
        s->save(util::join(bestdir,"model.bin"));
      }
    }
    s->save(model);
  }
}
} // namespace uni20
