#pragma once
#include "infer050.hpp"
// Shared multimodal encoder, CTC transcription and supervised media heads.
namespace real050 {
using namespace neulon;
using util::need;
using util::string;
using uni20::Session;
using Ids=std::vector<int>;
struct Record {
  string task,source,license,image,audio,text,question,label,prompt;
  double start=0,end=-1;
  std::vector<uni20::Message> messages;
};
inline bool is_task(const string &t) {
  return t=="image_class" || t=="audio_class" || t=="transcribe" || t=="caption" ||
         t=="vqa" || t=="chat" || t=="dialogue" || t=="generate_image" || t=="generate_audio";
}
inline double number(const util::Json &j,const string &key,double def) {
  if(!j.obj.count(key)) return def;
  auto &v=j.at(key);need(v.type=='n',"Expected numeric time");
  char *end=nullptr;double n=std::strtod(v.val.c_str(),&end);
  need(end && !*end && std::isfinite(n) && n>=0,"Invalid time");return n;
}
struct Dataset {
  std::vector<Record> rows;
  std::set<string> sources;
  std::set<uint64_t> assets;
  uint64_t signature=align030::hash_start;
  explicit Dataset(const string &path) {
    auto f=open_file(path.c_str(),"rb");auto dir=util::path(util::u8(path).parent_path());
    signature=align030::hash_file(path);
    std::map<string,uint64_t> hashes;
    string line;size_t line_no=0;
    for(;;) {
      line.clear();int ch;
      while((ch=fgetc(f.get()))!=EOF && ch!='\n') {
        need(line.size()<4*1024*1024,"Manifest line too long");line+=char(ch);
      }
      if(line.empty() && ch==EOF) break;
      ++line_no;
      try {
        if(line_no==1 && line.starts_with("\xef\xbb\xbf")) line.erase(0,3);
        if(line.find_first_not_of(" \r\t")==string::npos) continue;
        auto j=util::Parser{line}.parse();Record r;
        for(auto &[k,v]:j.obj) need(k=="task" || k=="source" || k=="license" || k=="image" ||
          k=="audio" || k=="text" || k=="question" || k=="label" || k=="prompt" ||
          k=="start" || k=="end" || k=="messages","Unknown manifest field");
        r.task=j.get("task");r.source=j.get("source");r.license=j.get("license");
        need(is_task(r.task) && !r.source.empty() && !r.license.empty(),
             "Each record needs a task, source and license");
        r.text=j.get("text");r.question=j.get("question");r.label=j.get("label");r.prompt=j.get("prompt");
        auto file=[&](const char *k) {
          auto p=j.get(k);return p.empty()?string():util::join(dir,p);
        };
        r.image=file("image");r.audio=file("audio");
        if(r.task=="dialogue") {
          need(j.obj.count("messages") && j.at("messages").type=='[' &&
               r.image.empty() && r.audio.empty() && r.text.empty() && r.question.empty(),
               "Dialogue needs messages only");
          for(auto &v:j.at("messages").list) {
            need(v.type=='{' && v.obj.size()==2,"Invalid dialogue message");
            r.messages.push_back({v.at("role").str(),v.at("content").str()});
          }
          uni20::validate_messages(r.messages,true);
          r.text=r.messages.back().content;
        } else need(!j.obj.count("messages"),"Messages require dialogue task");
        r.start=number(j,"start",0);r.end=number(j,"end",-1);
        need(r.end<0 || r.end>r.start,"Invalid time range");
        if(r.task=="image_class") need(!r.image.empty() && r.audio.empty() && !r.label.empty(),"Image class needs image and label");
        if(r.task=="audio_class") need(!r.audio.empty() && r.image.empty() && !r.label.empty(),"Audio class needs audio and label");
        if(r.task=="transcribe") need(!r.audio.empty() && r.image.empty() && j.obj.count("text"),"Transcription needs audio and text");
        if(r.task=="caption" || r.task=="vqa") need(!r.image.empty() && r.audio.empty() && !r.text.empty(),"Caption/VQA needs image and text");
        if(r.task=="vqa") need(!r.question.empty(),"VQA needs question");
        if(r.task=="chat") need(!r.question.empty() && !r.text.empty() && r.image.empty() && r.audio.empty(),"Chat needs question and text");
        if(r.task=="generate_image") need(!r.image.empty() && r.audio.empty() && !r.prompt.empty(),"Image generation needs prompt and image target");
        if(r.task=="generate_audio") need(!r.audio.empty() && r.image.empty() && !r.prompt.empty(),"Audio generation needs prompt and audio target");
        if(r.audio.empty()) need(!j.obj.count("start") && !j.obj.count("end"),"Time range requires audio");
        for(auto &p:{r.image,r.audio}) if(!p.empty()) {
          if(!hashes.count(p)) hashes[p]=align030::hash_file(p);
          auto v=hashes.at(p);assets.insert(v);signature=align030::hash_bytes(signature,&v,sizeof v);
        }
        sources.insert(r.source);rows.push_back(std::move(r));
        need(rows.size()<=10000000,"Manifest has too many records");
      } catch(const std::exception &e) {
        throw std::runtime_error(path+" line "+std::to_string(line_no)+": "+e.what());
      }
    }
    need(!ferror(f.get()) && !rows.empty(),"Empty or unreadable manifest");
  }
};
struct Settings {
  uint32_t epochs=10,completed=0,steps=0,seed=97,accum=1,side=64,tiles=4;
  uint64_t train_hash=0,val_hash=0;
  float lr=.001f;
};
struct Heads : Model {
  Linear audio_in,image_class,audio_class,ctc;
  std::unique_ptr<Adam> opt;
  int d;
  Heads(int d,int ni,int na,int nc):d(d),
    audio_in(linear(2*av16::mel_bins,d)),image_class(linear(d,std::max(1,ni))),
    audio_class(linear(d,std::max(1,na))),ctc(linear(d,std::max(2,nc+1))) {
    opt=std::make_unique<Adam>(*this);
  }
};
struct Model50 {
  std::unique_ptr<Session> base;
  std::vector<string> images,audios,alphabet; // CTC blank is implicit index 0.
  std::unique_ptr<Heads> heads;
  Settings state;
  int slot=-1;
  bool recompute=false;
  // Only API inference handles may cache a transposed copy. Training models
  // must never reuse packed weights after an optimizer update.
  bool inference_handle=false;
  bool compact_quant=false;
  size_t released_bytes=0;
  std::mutex packed_mutex;
  std::unique_ptr<infer050::Packed> packed;
  std::unique_ptr<infer050::Quant> quant;
  void check_quant_budget() const {
    uint64_t limit=budget056::limit_bytes();
    if(!limit) return;
    uint64_t bytes=infer050::Quant::estimate(base->weights->model);
    for(auto p:base->weights->model.params) bytes+=uint64_t(p->x.size())*sizeof(float);
    for(auto p:heads->params) bytes+=uint64_t(p->x.size())*sizeof(float);
    if(bytes>limit) throw std::runtime_error("INT8 conversion exceeds NEULON_RAM_MB budget");
  }
  const infer050::Quant *inference_quant() {
    if(!inference_handle || (!compact_quant && !infer050::wants_int8())) return nullptr;
    std::lock_guard lock(packed_mutex);
    if(!quant) {
      check_quant_budget();
      quant=std::make_unique<infer050::Quant>(base->weights->model);
    }
    return quant.get();
  }
  void enable_compact_quant() {
    need(inference_handle && base->weights->inference_only,"Compact INT8 requires an inference handle");
    need(gpu::current_mode()!=gpu::Mode::Vulkan,"Compact INT8 requires CPU backend");
    check_quant_budget();
    auto &m=base->weights->model;
    quant=std::make_unique<infer050::Quant>(m);
    // Quant owns copies of projection weights, but not their biases.
    auto count=[](const Model::Linear &l) {return l.w->x.size()*sizeof(float);};
    released_bytes=count(m.head);
    for(auto &l:m.blocks)
      released_bytes+=count(l.q)+count(l.k)+count(l.v)+count(l.proj)+count(l.gate)+count(l.up)+count(l.down);
    infer050::Quant::release_fp32(m);
    compact_quant=true;
  }
  const infer050::Packed *inference_weights() {
    if(!inference_handle || compact_quant || !infer050::wants_packed()) return nullptr;
    std::lock_guard lock(packed_mutex);
    if(!packed) packed=std::make_unique<infer050::Packed>(base->weights->model);
    return packed.get();
  }
  void save(const string &dir);
  void make_heads(bool inference_only=false) {
    auto c=base->weights->model.c;
    budget056::check(scale056::base_params(c.d,c.layers,c.vocab)+
      scale056::head_params(c.d,int(images.size()),int(audios.size()),int(alphabet.size())),
      inference_only?8:16);
    heads=std::make_unique<Heads>(base->weights->model.c.d,int(images.size()),int(audios.size()),int(alphabet.size()));
  }
  static int index(const std::vector<string> &v,const string &s) {
    auto it=std::lower_bound(v.begin(),v.end(),s);
    if(it==v.end() || *it!=s) throw std::runtime_error("Unknown label or character: "+s);return int(it-v.begin());
  }
  Ids transcript(const string &s) const {
    Ids ids;for(auto &c:media050::chars(s)) ids.push_back(1+index(alphabet,c));
    need(ids.size()<=512,"Transcript exceeds 512 characters");return ids;
  }
  string decode(const Ids &ids) const {
    string out;for(int id:ids) {need(id>0 && id<=int(alphabet.size()),"Invalid CTC token");out+=alphabet[id-1];}
    return out;
  }
  T image_prefix(const media050::Tiles *tiles) {
    auto &m=base->weights->model;
    std::vector<T> parts{embedding(m.kinds,{tiles?0:1})};
    if(tiles) for(auto &t:tiles->tiles) {
      auto p=m.prefix(t.m); // image rows begin at 1, followed by the absent-audio marker
      auto z=align030::mean_rows(omni::rms(p),1,t.m.images());
      z=add(add(z,embedding(m.image_x,{t.x})),embedding(m.image_y,{t.y}));
      parts.push_back(z);
    }
    parts.push_back(embedding(m.kinds,{3}));
    return av16::stack(parts);
  }
  T audio_encode(const av16::Media &m,int frames) {
    auto x=heads->audio_in(media050::audio_rows(m,frames));
    return base->weights->model.encode(x,base->weights->model.audio_encoder);
  }
  T classify_image(const media050::Tiles &tiles) {
    auto x=image_prefix(&tiles);
    int count=int(tiles.tiles.size());
    return heads->image_class(align030::mean_rows(x,1,count));
  }
  T classify_audio(const av16::Media &m,int frames) {
    auto x=audio_encode(m,frames);
    return heads->audio_class(align030::mean_rows(omni::rms(x),0,x->n));
  }
  T transcribe(const av16::Media &m,int frames) {
    return heads->ctc(omni::rms(audio_encode(m,frames)));
  }
  T forward(T prefix,const Ids &ids,const Ids &take) {
    need(!compact_quant,"Training forward unavailable on compact inference handle");
    auto &m=base->weights->model;
    need(!ids.empty() && prefix->n+int(ids.size())<=m.c.context,"Sample exceeds model context");
    auto x=av16::stack({prefix,embedding(m.words,ids)});
    for(auto &l:m.blocks) x=recompute?recompute055::block(x,l,x->n):l(x,x->n);
    return m.head(omni::rms(embedding(x,take)));
  }
  string transcribe_file(const string &path) {
    need(!alphabet.empty(),"Model has no transcription vocabulary");
    media050::Wav wav(path);Ids ids;int prev=0;
    int64_t win=int64_t(wav.rate)*4,overlap=int64_t(wav.rate)*4/5,hop=win-overlap;
    for(int64_t a=0;a<wav.frames;a+=hop) {
      int64_t b=std::min(a+win,wav.frames);int nf=0;
      auto m=wav.features(double(a)/wav.rate,double(b)/wav.rate,&nf);
      auto logits=transcribe(m,nf);
      int first=a?int(std::lround(double(overlap)/wav.rate/.04)):0;
      int last=b<wav.frames?logits->n-int(std::lround(double(overlap)/wav.rate/.04)):logits->n;
      ctc050::greedy(logits,prev,ids,std::min(first,logits->n),std::max(std::min(first,logits->n),last));
      if(b==wav.frames) break;
    }
    return decode(ids);
  }
  string generate_messages(T pre,const std::vector<uni20::Message> &messages,
                           int limit,int *generated_tokens=nullptr) {
    need(base->flags&1,"Model has no text target");
    uni20::validate_messages(messages,false);
    std::vector<Ids> chunks;
    for(auto &msg:messages) {Ids chunk;uni20::append_message(chunk,msg,base->tok);chunks.push_back(std::move(chunk));}
    chunks.back().push_back(3);
    int cap=base->weights->model.c.context-pre->n;
    int first=messages[0].role=="system"?1:0,start=first;
    auto length=[&] {
      int n=1;for(int i=0;i<int(chunks.size());i++) if((i==0 && first) || i>=start) n+=int(chunks[i].size());
      return n;
    };
    while(start+1<int(chunks.size()) && length()+limit>cap) start+=2;
    need(length()<cap,"Current message exceeds context");
    Ids ids{0};
    if(first) ids.insert(ids.end(),chunks[0].begin(),chunks[0].end());
    for(int i=start;i<int(chunks.size());i++) ids.insert(ids.end(),chunks[i].begin(),chunks[i].end());
    limit=std::min(limit,cap-int(ids.size()));
    std::unique_ptr<infer050::Stream> fast;
    std::unique_ptr<av16::Stream> reference;
    if(compact_quant) need(gpu::current_mode()!=gpu::Mode::Vulkan,"Compact INT8 requires CPU backend");
    if(compact_quant || infer050::enabled()) {
      fast=std::make_unique<infer050::Stream>(base->weights->model,
        pre->n+int(ids.size())+limit,inference_weights(),inference_quant());
    } else {
      reference=std::make_unique<av16::Stream>(base->weights->model);
      reference->reset(pre);
    }
    auto next=[&](int id) {return fast?fast->token(id):reference->token(id);};
    T logits;
    if(fast) logits=fast->prefill(pre,ids);
    else for(int id:ids) logits=next(id);
    string out,carry;if(generated_tokens) *generated_tokens=0;
    std::mt19937 rng(state.seed);uni20::Options opt;
    for(int step=0;step<limit;step++) {
      Ids choices;if(carry.empty()) choices.push_back(1);
      for(int id=4;id<int(base->tok.pieces.size());id++) if(!base->tok.pieces[id].empty()) {
        size_t n=0;if(uni20::prefix(carry+base->tok.pieces[id],n)) choices.push_back(id);
      }
      int id=uni20::choose(logits->x,std::move(choices),opt,rng);
      if(id==1) break;
      if(generated_tokens) ++*generated_tokens;
      string bytes=carry+base->tok.pieces[id];size_t n=0;
      need(uni20::prefix(bytes,n),"Invalid generated UTF-8");out+=bytes.substr(0,n);carry=bytes.substr(n);
      if(step+1<limit) logits=next(id);
    }
    return out;
  }
  int render(int kind,const string &prompt,const string &out,int limit) {
    uni20::Options o;o.max_tokens=limit;
    if(!compact_quant && (!infer050::wants_int8() || gpu::current_mode()==gpu::Mode::Vulkan))
      return uni20::render(*base,kind,prompt,"","",out,o);
    need(gpu::current_mode()!=gpu::Mode::Vulkan,"Compact INT8 requires CPU backend");
    const auto *q=inference_quant();need(q!=nullptr,"Missing INT8 weights");
    uni20::check_options(o);need(kind==0 || kind==1,"Invalid media kind");
    need(base->flags & (kind?4:2),"Model has no trained target for this modality");
    auto ext=util::u8(out).extension().string();
    for(char &c:ext) if(c>='A' && c<='Z') c+=32;
    need(ext==(kind?".wav":".png") && !util::fs::exists(util::u8(out)),"Expected new PNG or WAV output");
    Ids ids{0};uni20::append_message(ids,{"user",prompt},base->tok);ids.push_back(3);
    ids.push_back(kind?syn17::audio_tag:syn17::image_tag);
    auto &m=base->weights->model;
    int count=kind?std::min(o.max_tokens,av16::max_audio_tokens):(base->book.side/8)*(base->book.side/8);
    // No media is supplied to this public render operation.
    auto media=av16::media("","");
    auto pre=m.prefix(media);
    need(pre->n+int(ids.size())+count<=m.c.context,"Media request exceeds context");
    infer050::Stream stream(m,pre->n+int(ids.size())+count,nullptr,q);
    T logits=stream.prefill(pre,ids);
    int lo=uni20::first_code+(kind?base->book.k:0);
    Ids codes;std::mt19937 rng(o.seed);
    for(int i=0;i<count;i++) {
      std::vector<int> choices(base->book.k);std::iota(choices.begin(),choices.end(),lo);
      if(kind && i>0) choices.push_back(1);
      int id=uni20::choose(logits->x,std::move(choices),o,rng);
      if(id==1) break;
      codes.push_back(id-lo);if(i+1<count) logits=stream.token(id);
    }
    syn17::output(base->book,out,kind!=0,codes);return int(codes.size());
  }
  string generate_text(const string &task,const string &path,const string &question,int limit=64,
                       int *generated_tokens=nullptr) {
    std::unique_ptr<media050::Tiles> tiles;
    if(task=="caption" || task=="vqa") tiles=std::make_unique<media050::Tiles>(media050::image(path,state.side,state.tiles));
    auto pre=image_prefix(tiles.get());
    return generate_messages(pre,{{"user",task=="caption"?"描述图像":question}},limit,generated_tokens);
  }
  string classify(const string &kind,const string &path) {
    const std::vector<string> *labels=nullptr;V scores;
    if(kind=="image") {
      labels=&images;need(!labels->empty(),"No image classes");
      auto x=classify_image(media050::image(path,state.side,state.tiles));scores=x->x;
    } else {
      need(kind=="audio","Expected image or audio");labels=&audios;need(!labels->empty(),"No audio classes");
      media050::Wav wav(path);scores.assign(labels->size(),0);
      int count=0;int64_t win=int64_t(wav.rate)*4;
      for(int64_t a=0;a<wav.frames;a+=win) {
        int nf=0;auto m=wav.features(double(a)/wav.rate,double(std::min(a+win,wav.frames))/wav.rate,&nf);
        auto x=classify_audio(m,nf);for(size_t i=0;i<scores.size();i++) scores[i]+=x->x[i];++count;
      }
      for(float &v:scores) v/=count;
    }
    int best=int(std::max_element(scores.begin(),scores.end())-scores.begin());
    double den=0;for(float x:scores) den+=std::exp(double(x)-scores[best]);
    return "{\"label\":"+util::quote((*labels)[best])+",\"confidence\":"+std::to_string(1./den)+"}";
  }
};
} // namespace real050
