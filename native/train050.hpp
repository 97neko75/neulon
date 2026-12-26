#pragma once
namespace real050 {
struct Options {
  string init,validation,profile="micro";
  uint32_t epochs=10,seed=97,accum=1,side=64,tiles=4,limit=0;
  float lr=.001f;
};
inline void check_options(const Options &o) {
  need(o.epochs>0 && o.epochs<=100000 && o.accum>0 && o.accum<=256 &&
       (o.side==64 || o.side==128) && o.tiles>=1 && o.tiles<=16 &&
       std::isfinite(o.lr) && o.lr>0 && o.lr<=.1f,"Invalid 050 training options");
}
inline media050::Wav wav(const Record &r) {return media050::Wav(r.audio);}
inline av16::Media audio(const Record &r,int &frames) {
  auto w=wav(r);return w.features(r.start,r.end,&frames);
}
inline T text_loss(Model50 &m,const Record &r,Ids &labels,T &logits) {
  auto &s=*m.base;bool image=r.task=="caption" || r.task=="vqa";
  std::unique_ptr<media050::Tiles> tiles;
  if(image) tiles=std::make_unique<media050::Tiles>(media050::image(r.image,m.state.side,m.state.tiles));
  auto pre=m.image_prefix(tiles.get());Ids ids{0};
  string prompt=r.task=="caption"?"描述图像":r.task=="generate_image" || r.task=="generate_audio"?r.prompt:r.question;
  if(r.task=="dialogue") {
    for(size_t i=0;i+1<r.messages.size();i++) uni20::append_message(ids,r.messages[i],s.tok);
  } else uni20::append_message(ids,{"user",prompt},s.tok);
  ids.push_back(3);
  Ids target;
  if(r.task=="generate_image" || r.task=="generate_audio") {
    bool aud=r.task=="generate_audio";ids.push_back(aud?syn17::audio_tag:syn17::image_tag);
    V features;
    if(aud) {int nf=0;features=audio(r,nf).audio;}
    else features=syn17::image(r.image,s.book.side);
    for(int code:s.book.encode(features,aud)) target.push_back(syn17::first_code+(aud?s.book.k:0)+code);
  } else target=s.tok.encode(r.text);
  target.push_back(1);
  need(!target.empty() && pre->n+int(ids.size()+target.size()-1)<=s.weights->model.c.context,
       "Text and media targets exceed model context");
  Ids take;labels=target;
  for(int id:target) {
    take.push_back(pre->n+int(ids.size())-1);
    ids.push_back(id);
  }
  ids.pop_back();
  logits=m.forward(pre,ids,take);
  return cross_entropy(logits,labels);
}
inline T sample_loss(Model50 &m,const Record &r,Ids *labels=nullptr,T *logits_out=nullptr) {
  T logits,loss;Ids ids;
  if(r.task=="image_class") {
    logits=m.classify_image(media050::image(r.image,m.state.side,m.state.tiles));
    ids={Model50::index(m.images,r.label)};
    loss=cross_entropy(logits,ids);
  } else if(r.task=="audio_class" || r.task=="transcribe") {
    int nf=0;auto features=audio(r,nf);
    if(r.task=="audio_class") {
      logits=m.classify_audio(features,nf);ids={Model50::index(m.audios,r.label)};
      loss=cross_entropy(logits,ids);
    } else {
      logits=m.transcribe(features,nf);ids=m.transcript(r.text);loss=ctc050::loss(logits,ids);
    }
  } else loss=text_loss(m,r,ids,logits);
  if(labels) *labels=ids;if(logits_out) *logits_out=logits;return loss;
}
inline std::unique_ptr<Model50> initialize(const Dataset &data,const Options &o) {
  auto m=std::make_unique<Model50>();std::set<string> images,audios,chars;
  auto profile=scale056::find(o.profile);
  need(profile,"Unknown profile");
  const bool scaled=profile->merges>128;
  const size_t token_bytes=scaled?1048576:131072;
  std::vector<Ids> text;size_t bytes=0;int flags=0;bool transcription=false;
  syn17::Reservoir img(syn17::imgdim),aud(syn17::auddim);
  for(auto &r:data.rows) {
    if(r.task=="image_class") images.insert(r.label);
    if(r.task=="audio_class") audios.insert(r.label);
    if(r.task=="transcribe") {transcription=true;for(auto &c:media050::chars(r.text)) chars.insert(c);}
    if(r.task=="caption" || r.task=="vqa" || r.task=="chat" || r.task=="dialogue") flags|=1;
    if(r.task=="generate_image") {flags|=2;img.add(syn17::image(r.image,64));}
    if(r.task=="generate_audio") {flags|=4;{int nf;aud.add(audio(r,nf).audio);}}
    auto collect=[&](const string &v) {
      if(!v.empty() && bytes+v.size()<=token_bytes && v.size()<=8192) {
        text.push_back(uni20::Tokenizer::bytes(v));bytes+=v.size();
      }
    };
    if(r.task=="dialogue") for(auto &msg:r.messages) collect(msg.content);
    else for(auto &v:{r.text,r.question,r.prompt}) collect(v);
  }
  need(!transcription || !chars.empty(),"Transcription training needs at least one nonempty transcript");
  need(images.size()!=1 && audios.size()!=1,"Classification requires at least two classes per modality");
  need(images.size()<=4096 && audios.size()<=4096 && chars.size()<=2048,"050 vocabulary exceeds limits");
  m->images.assign(images.begin(),images.end());m->audios.assign(audios.begin(),audios.end());
  m->alphabet.assign(chars.begin(),chars.end());
  if(o.init.empty()) {
    m->base=std::make_unique<Session>(64,8);
    if(!text.empty()) m->base->tok.fit(std::move(text),profile->merges,scaled);
    m->base->init(profile->width,profile->layers,profile->heads,o.seed);
    size_t n=0;for(auto p:m->base->weights->model.params) n+=p->x.size();
    printf("profile=%s width=%d layers=%d heads=%d vocab=%zu base_params=%zu\n",
      o.profile.c_str(),profile->width,profile->layers,profile->heads,m->base->tok.pieces.size(),n);
  } else {
    m->base=Session::load(util::join(o.init,"model.bin"));
    m->base->weights->epoch=0;
    auto &opt=m->base->weights->opt;opt.t=0;
    for(auto &v:opt.m) std::fill(v.begin(),v.end(),0.f);
    for(auto &v:opt.v) std::fill(v.begin(),v.end(),0.f);
  }
  if((flags&2) && !(m->base->flags&2)) img.fit(m->base->book,false);
  if((flags&4) && !(m->base->flags&4)) aud.fit(m->base->book,true);
  m->base->trainer={};m->base->best=INFINITY;m->base->flags|=flags;
  m->state.epochs=o.epochs;m->state.seed=o.seed;m->state.accum=o.accum;
  m->state.side=o.side;m->state.tiles=o.tiles;m->state.lr=o.lr;
  m->make_heads();return m;
}
struct Metric {
  size_t samples=0,correct=0,units=0,edits=0,reference=0,loss_count=0;
  double loss=0;
};
inline void evaluate(Model50 &m,const Dataset &data) {
  std::map<string,Metric> metrics;
  for(auto &r:data.rows) {
    auto &v=metrics[r.task];++v.samples;
    if(r.task=="transcribe") {
      int nf=0;auto a=audio(r,nf);auto y=m.transcribe(a,nf);Ids got;int prev=0;
      ctc050::greedy(y,prev,got);auto pred=m.decode(got);
      auto ref=media050::chars(r.text),hyp=media050::chars(pred);
      v.edits+=media050::edit(ref,hyp);v.reference+=ref.size();v.correct+=pred==r.text;
      bool known=true;for(auto &c:ref) if(!std::binary_search(m.alphabet.begin(),m.alphabet.end(),c)) known=false;
      if(known) {
        try {auto l=ctc050::loss(y,m.transcript(r.text));v.loss+=l->x[0];++v.loss_count;}
        catch(const std::runtime_error &) {} // Alignment may be impossible for a short clip.
      }
      continue;
    }
    Ids ids;T logits;auto loss=sample_loss(m,r,&ids,&logits);
    v.loss+=loss->x[0];++v.loss_count;
    if(r.task=="image_class" || r.task=="audio_class") {
      int best=int(std::max_element(logits->x.begin(),logits->x.end())-logits->x.begin());
      v.correct+=best==ids[0];++v.units;
    } else {
      for(int i=0;i<logits->n;i++) {
        auto p=logits->x.begin()+i*logits->d;
        v.correct+=int(std::max_element(p,p+logits->d)-p)==ids[i];++v.units;
      }
      if(r.task=="dialogue") {
        auto messages=r.messages;messages.pop_back();
        v.edits+=m.generate_messages(m.image_prefix(nullptr),messages,
          std::min(64,int(m.base->tok.encode(r.text).size())+8))==r.text;
      } else if(r.task=="caption" || r.task=="vqa" || r.task=="chat")
        v.edits+=m.generate_text(r.task,r.image,r.question,std::min(64,int(m.base->tok.encode(r.text).size())+8))==r.text;
    }
  }
  for(auto &[task,v]:metrics) {
    printf("task=%s samples=%zu",task.c_str(),v.samples);
    if(v.loss_count) printf(" loss=%.6f loss_samples=%zu",v.loss/v.loss_count,v.loss_count);
    if(v.units) printf(" accuracy=%.6f",double(v.correct)/v.units);
    if(task=="transcribe") printf(" cer=%.6f edits=%zu reference_chars=%zu exact=%zu",
      double(v.edits)/std::max(size_t(1),v.reference),v.edits,v.reference,v.correct);
    if(task=="caption" || task=="vqa" || task=="chat" || task=="dialogue") printf(" exact=%.6f",double(v.edits)/v.samples);
    puts("");
  }
  fflush(stdout);
}
inline void epoch(Model50 &m,const Dataset &data) {
  auto started=metrics056::Clock::now();
  auto &base=*m.base->weights;auto &heads=*m.heads;
  m.recompute=base.model.c.d>=192;
  std::vector<T> params=base.model.params;
  params.insert(params.end(),heads.params.begin(),heads.params.end());
  LeafSet leaves;
  for(auto p:params) {leaves.insert(p.get());std::fill(p->g.begin(),p->g.end(),0.f);}
  std::vector<size_t> order(data.rows.size());std::iota(order.begin(),order.end(),0);
  std::mt19937 rng(m.state.seed^(m.state.completed*0x9e3779b9u));
  train030::shuffle(order,rng);
  // Group equal-length chat examples within shuffled windows. Other tasks
  // remain individual examples. Older profiles keep their original order.
  bool grouped=base.model.c.d>=384 && m.state.accum>=2;
  std::vector<uint64_t> keys;
  if(grouped) {
    keys.resize(data.rows.size());
    for(size_t i=0;i<data.rows.size();i++) if(data.rows[i].task=="chat") {
      auto item=batch056::prepare(*m.base,data.rows[i].question,data.rows[i].text);
      keys[i]=batch056::key(item);
    }
    for(size_t start=0;start<order.size();start+=128) {
      auto first=order.begin()+start,last=order.begin()+std::min(start+128,order.size());
      std::stable_sort(first,last,[&](size_t a,size_t b){return keys[a]<keys[b];});
      std::vector<std::vector<size_t>> groups;
      for(auto it=first;it!=last;) {
        auto k=keys[*it];std::vector<size_t> group{*it++};
        while(k && it!=last && keys[*it]==k) group.push_back(*it++);
        groups.push_back(std::move(group));
      }
      std::vector<size_t> g(groups.size());std::iota(g.begin(),g.end(),0);train030::shuffle(g,rng);
      for(auto i:g) for(auto row:groups[i]) *first++=row;
    }
  }
  int pending=0,batches=0;double total=0;
  auto step=[&] {
    if(!pending) return;
    double norm=0;
    for(auto p:params) for(float g:p->g) {double z=double(g)/pending;norm+=z*z;}
    need(std::isfinite(norm),"Nonfinite gradient");
    float scale=float(1./(pending*std::max(1.,std::sqrt(norm))));
    for(auto p:params) for(float &g:p->g) g*=scale;
    uint64_t total_steps=uint64_t((data.rows.size()+m.state.accum-1)/m.state.accum)*m.state.epochs;
    double progress=double(m.state.steps)/std::max(uint64_t(1),total_steps-1);
    float lr=m.state.lr*float(std::min(1.,double(m.state.steps+1)/5.) *
      (.1+.9*.5*(1+std::cos(3.141592653589793*std::clamp(progress,0.,1.)))));
    need(base.opt.t<INT_MAX-1 && heads.opt->t<INT_MAX-1 && m.state.steps<UINT32_MAX,
         "Optimizer step limit reached");
    base.opt.step(lr,.01f);heads.opt->step(lr,.01f);++m.state.steps;pending=0;
    for(auto p:params) std::fill(p->g.begin(),p->g.end(),0.f);
  };
  for(size_t pos=0;pos<order.size();) {
    size_t n=1,i=order[pos];
    if(grouped && keys[i]) {
      size_t cap=std::min(size_t(4),size_t(m.state.accum-pending));
      while(n<cap && pos+n<order.size() && keys[order[pos+n]]==keys[i]) ++n;
    }
    T loss;
    if(n>1) {
      std::vector<batch056::Item> items;
      for(size_t j=0;j<n;j++) {
        auto &r=data.rows[order[pos+j]];
        items.push_back(batch056::prepare(*m.base,r.question,r.text));
      }
      loss=batch056::loss(*m.base,items,m.recompute);
    } else loss=sample_loss(m,data.rows[i]);
    need(std::isfinite(loss->x[0]),"Nonfinite loss");
    total+=double(loss->x[0])*n;
    backward_accumulate(loss,V{float(n)},leaves);
    loss.reset();pending+=int(n);pos+=n;++batches;
    if(pending==int(m.state.accum)) step();
  }
  step();m.recompute=false;++base.epoch;++m.state.completed;
  double elapsed=metrics056::seconds(started);
  printf("epoch=%u steps=%u mean_loss=%.6f samples=%zu batches=%d seconds=%.3f samples_per_second=%.3f peak_rss_bytes=%llu\n",
    m.state.completed,m.state.steps,total/data.rows.size(),data.rows.size(),batches,elapsed,
    data.rows.size()/std::max(1e-9,elapsed),(unsigned long long)metrics056::peak_bytes());
  fflush(stdout);
}
inline void run(const string &mode,const string &src,const string &dir,const Options &o) {
  bool init_only=mode=="init50",fresh=mode=="train50" || init_only;
  bool resume=mode=="resume50",eval=mode=="eval50";
  need(fresh || resume || eval,"Expected init50, train50, resume50 or eval50");
  Dataset data(src);std::unique_ptr<Dataset> val;
  if(!o.validation.empty()) val=std::make_unique<Dataset>(o.validation);
  if(eval) {auto m=load(dir);evaluate(*m,data);return;}
  if(val) for(auto &s:val->sources)
    if(data.sources.count(s)) throw std::runtime_error("Training and validation source IDs overlap: "+s);
  if(val) for(auto h:val->assets)
    need(!data.assets.count(h),"Training and validation media contents overlap");
  std::unique_ptr<Model50> m;
  if(fresh) {
    check_options(o);need(!util::fs::exists(util::u8(dir)),"Choose a new output directory");
    m=initialize(data,o);m->state.train_hash=data.signature;m->state.val_hash=val?val->signature:0;
    util::fs::create_directories(util::u8(dir));m->save(dir);
  } else {
    m=load(dir);need(m->state.train_hash==data.signature &&
      m->state.val_hash==(val?val->signature:0),"Dataset changed since checkpoint");
  }
  auto &s=m->state;
  if(init_only) {
    printf("training_status=initialized completed=0/%u steps=0\n",s.epochs);
    return;
  }
  uint32_t stop=o.limit?uint32_t(std::min(uint64_t(s.epochs),uint64_t(s.completed)+o.limit)):s.epochs;
  while(s.completed<stop) {
    epoch(*m,data);
    if(val) evaluate(*m,*val);
    m->save(dir);
  }
  printf("training_status=%s completed=%u/%u steps=%u\n",s.completed==s.epochs?"complete":"paused",s.completed,s.epochs,s.steps);
}
} // namespace real050
