#pragma once
#include "infer050.hpp"
#include "perf066.hpp"
#include "sampler067.hpp"
#include "sampler070.hpp"
#include "vk064.hpp"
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
  std::shared_ptr<Heads> heads;
  Settings state;
  int slot=-1;
  uint64_t fingerprint=0;
  bool policy_checked=false;
  std::optional<perf066::Policy> policy;
  std::string policy_status="unconfigured";
  std::string last_backend="none";
  std::shared_ptr<const sampler067::Ids> initial_choices;
  void init_sampler() {
    if(!initial_choices) {
      auto valid=[](const string &carry,const string &piece) {
        size_t n=0;return uni20::prefix(carry+piece,n);
      };
      initial_choices=std::make_shared<const sampler067::Ids>(
        sampler067::choices(base->tok.pieces,"",valid));
    }
  }
  bool recompute=false;
  // Only API inference handles may cache a transposed copy. Training models
  // must never reuse packed weights after an optimizer update.
  bool inference_handle=false;
  bool compact_quant=false;
  int disk_bits=0;
  size_t released_bytes=0;
  std::mutex packed_mutex;
  std::shared_ptr<infer050::Packed> packed;
  std::shared_ptr<infer050::Quant> quant;
  // One reusable conversation per inference handle. Training never uses it.
  std::unique_ptr<infer050::Stream> conversation;
  std::unique_ptr<vk064::Stream> vk_conversation;
  V cached_prefix;
  Ids cached_ids;
  int cached_prefix_rows=0;
  uint64_t kv_budget_override=0;
  uint64_t cache_requests=0,cache_hits=0,cache_reused=0,cache_prefilled=0;
  uint64_t sampler_hits=0,sampler_misses=0;
  uint64_t kv_limit() const {
    if(kv_budget_override) return kv_budget_override;
    const char *s=std::getenv("NEULON_KV_MB");
    if(!s || !*s) return 256ull*1024*1024;
    char *end=nullptr;long v=std::strtol(s,&end,10);
    need(end!=s && !*end && v>=1 && v<=1048576,"NEULON_KV_MB must be 1..1048576");
    return uint64_t(v)*1024*1024;
  }
  bool cache_enabled() const {
    const char *s=std::getenv("NEULON_KV_REUSE");
    if(s && *s) need(string(s)=="0" || string(s)=="1","NEULON_KV_REUSE must be 0 or 1");
    return inference_handle && (!s || !*s || string(s)=="1");
  }
  uint64_t cache_bytes() const {
    return vk_conversation?vk_conversation->kv_bytes():conversation?conversation->kv_bytes():0;
  }
  void clear_cache() {
    conversation.reset();vk_conversation.reset();V().swap(cached_prefix);Ids().swap(cached_ids);cached_prefix_rows=0;
  }
  string cache_info() const {
    return "{\"requests\":"+std::to_string(cache_requests)+",\"hits\":"+std::to_string(cache_hits)+
      ",\"sampler_hits\":"+std::to_string(sampler_hits)+
      ",\"sampler_misses\":"+std::to_string(sampler_misses)+
      ",\"reused_tokens\":"+std::to_string(cache_reused)+",\"prefilled_tokens\":"+std::to_string(cache_prefilled)+
      ",\"position\":"+std::to_string(vk_conversation?vk_conversation->position():conversation?conversation->position():0)+
      ",\"capacity\":"+std::to_string(vk_conversation?vk_conversation->capacity():conversation?conversation->capacity():0)+
      ",\"kv_bytes\":"+std::to_string(vk_conversation?vk_conversation->kv_bytes():conversation?conversation->kv_bytes():0)+
      ",\"last_backend\":"+util::quote(last_backend)+
      ",\"policy_status\":"+util::quote(policy_status)+
      ",\"cpu_prefill\":"+(conversation?conversation->prefill_stats():"null")+
      ",\"gpu\":"+(vk_conversation?vk_conversation->stats():"null")+"}";
  }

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
  // Fork inference state while sharing immutable weights and media heads.
  // The source handle must not be used concurrently during this operation.
  std::unique_ptr<Model50> fork_inference() {
    need(inference_handle,"Only inference handles can be forked");
    (void)inference_weights();(void)inference_quant();
    auto copy=std::make_unique<Model50>();
    copy->base=std::make_unique<Session>(base->book.side,base->book.k);
    copy->base->book=base->book;copy->base->tok=base->tok;
    copy->base->weights=base->weights;copy->base->flags=base->flags;
    copy->base->checksum_verified=base->checksum_verified;
    copy->images=images;copy->audios=audios;copy->alphabet=alphabet;
    copy->heads=heads;copy->state=state;copy->inference_handle=true;
    copy->fingerprint=fingerprint;copy->initial_choices=initial_choices;
    copy->compact_quant=compact_quant;copy->disk_bits=disk_bits;copy->released_bytes=released_bytes;
    copy->kv_budget_override=kv_budget_override;
    copy->packed=packed;copy->quant=quant;
    return copy;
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
  string transcribe_file(const string &path,const std::function<bool()> &cancel={}) {
    need(!alphabet.empty(),"Model has no transcription vocabulary");
    media050::Wav wav(path);Ids ids;int prev=0;
    int64_t win=int64_t(wav.rate)*4,overlap=int64_t(wav.rate)*4/5,hop=win-overlap;
    for(int64_t a=0;a<wav.frames;a+=hop) {
      if(cancel && cancel()) throw std::runtime_error("Request cancelled");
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
  // An optional policy is loaded once per inference handle. Explicit backend
  // selection always wins. Invalid or stale policies safely select CPU.
  bool policy_cpu(T pre,int prompt_tokens,int limit) {
    if(!inference_handle || gpu::current_mode()!=gpu::Mode::Auto) return false;
    auto path=perf066::policy_path();
    if(path.empty()) return false;
    if(pre->n!=2) {policy_status="media_not_calibrated";return true;}
    if(!policy_checked) {
      policy_checked=true;
      try {
        policy=perf066::parse(util::read(path,2048));
        if(policy->model!=fingerprint) {policy.reset();policy_status="model_mismatch";}
        else {
          auto machine=perf066::machine_key();
          if(!machine || policy->machine!=machine) {policy.reset();policy_status="machine_mismatch";}
        }
      } catch(const std::exception &) {policy.reset();policy_status="invalid_policy";}
    }
    if(!policy) return true;
    if(policy->prompt_bucket!=perf066::bucket(prompt_tokens) ||
       policy->limit_bucket!=perf066::bucket(limit)) {
      policy_status="shape_mismatch";return true;
    }
    policy_status="matched_"+policy->backend;
    return policy->backend=="cpu";
  }
  string generate_messages(T pre,const std::vector<uni20::Message> &messages,
                           int limit,int *generated_tokens=nullptr,
                           const std::function<bool()> &cancel={},
                           perf066::Trace *trace=nullptr,
                           const uni20::Options *sampling=nullptr,
                           uni20::Callback stream=nullptr,void *stream_user=nullptr) {
    struct ModeRestore {
      gpu::Mode mode=gpu::current_mode();
      ~ModeRestore() {gpu::current_mode()=mode;}
    } restore;
    auto check_cancel=[&] {if(cancel && cancel()) throw std::runtime_error("Request cancelled");};
    check_cancel();
    need(base->flags&1,"Model has no text target");
    uni20::validate_messages(messages,false);
    std::vector<Ids> chunks;
    for(auto &msg:messages) {Ids chunk;uni20::append_message(chunk,msg,base->tok);chunks.push_back(std::move(chunk));}
    chunks.back().push_back(3);
    int model_context=base->weights->model.c.context;
    const char *infer_mode=std::getenv("NEULON_INFER");
    bool reference_mode=infer_mode && !std::strcmp(infer_mode,"reference");
    bool extend=inference_handle && !reference_mode &&
      (gpu::current_mode()!=gpu::Mode::Vulkan || vk064::requested());
    int context=extend?infer050::context_limit(model_context):model_context;
    int cap=context-pre->n;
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
    if(policy_cpu(pre,int(ids.size()),limit)) gpu::current_mode()=gpu::Mode::Cpu;
    std::unique_ptr<infer050::Stream> local;
    std::unique_ptr<vk064::Stream> local_vk;
    std::unique_ptr<av16::Stream> reference;
    infer050::Stream *fast=nullptr;
    vk064::Stream *vk=nullptr;
    if(compact_quant || infer050::wants_int8() || infer050::wants_packed())
      need(gpu::current_mode()!=gpu::Mode::Vulkan,"INT8 and packed modes require CPU backend");
    (void)infer050::enabled(); // Validate NEULON_INFER before choosing a backend.
    bool try_vk=!compact_quant && vk064::requested();
    const char *mode=std::getenv("NEULON_INFER");
    bool cpu_fast=compact_quant || (gpu::current_mode()!=gpu::Mode::Vulkan &&
      (!mode || std::strcmp(mode,"reference")!=0));
    bool reuse=cache_enabled() && (try_vk || cpu_fast);
    int needed=pre->n+int(ids.size())+limit;
    auto &decoder=base->weights->model;
    int reserve_cap=1;
    while(reserve_cap<needed && reserve_cap<context) reserve_cap=std::min(context,reserve_cap*2);
    if(kv_budget_override)
      need(infer050::Stream::kv_estimate(decoder,needed)<=kv_budget_override,"Request exceeds server KV budget");
    if(reuse) {
      ++cache_requests;
      uint64_t budget=kv_limit();
      need(infer050::Stream::kv_estimate(decoder,needed)<=budget,"KV cache exceeds NEULON_KV_MB");
      if(infer050::Stream::kv_estimate(decoder,reserve_cap)>budget) reserve_cap=needed;
    } else reserve_cap=needed;
    T logits;
    vk064::Counters before_gpu{};
    auto prepare=[&](auto &stream) {
      auto start=trace?perf066::Clock::now():perf066::Clock::time_point{};
      int common=0;
      if(reuse && cached_prefix_rows==pre->n && cached_prefix==pre->x) {
        while(common<int(ids.size()) && common<int(cached_ids.size()) &&
              ids[common]==cached_ids[common]) ++common;
      }
      if(common==int(ids.size())) --common;
      if(common>0) {
        ++cache_hits;cache_reused+=common;
        stream.rewind(pre->n+common);
        for(int i=common;i<int(ids.size());i++) stream.advance(ids[i]);
        logits=stream.logits();
      } else logits=stream.prefill(pre,ids);
      if(reuse) {
        cache_prefilled+=ids.size()-common;
        cached_prefix=pre->x;cached_prefix_rows=pre->n;cached_ids=ids;
      }
      if(trace) trace->prefill_ms+=perf066::ms(start);
    };
    if(try_vk) {
      try {
        bool existing=reuse && vk_conversation && vk_conversation->capacity()>=needed;
        if(reuse) {
          if(conversation) clear_cache();
          // A larger arena requires a fresh device allocation and a new prefill.
          if(vk_conversation && vk_conversation->capacity()<needed) clear_cache();
          if(!vk_conversation) vk_conversation=std::make_unique<vk064::Stream>(decoder,reserve_cap);
          vk=vk_conversation.get();
        } else {local_vk=std::make_unique<vk064::Stream>(decoder,reserve_cap);vk=local_vk.get();}
        vk->set_profiling(trace!=nullptr);
        if(trace && existing) before_gpu=vk->counters();
        prepare(*vk);
      } catch(const std::exception &) {
        clear_cache();local_vk.reset();vk=nullptr;
        if(gpu::current_mode()==gpu::Mode::Vulkan) throw;
        cpu_fast=true;
      }
    }
    if(!vk && cpu_fast) {
      if(reuse) {
        if(vk_conversation) clear_cache();
        try {
          if(!conversation) conversation=std::make_unique<infer050::Stream>(
            decoder,reserve_cap,inference_weights(),inference_quant());
          else if(conversation->capacity()<needed) conversation->reserve_capacity(reserve_cap);
          fast=conversation.get();prepare(*fast);
        } catch(...) {clear_cache();throw;}
      } else {
        local=std::make_unique<infer050::Stream>(decoder,reserve_cap,inference_weights(),inference_quant());
        fast=local.get();prepare(*fast);
      }
    } else if(!vk && !cpu_fast) {
      reference=std::make_unique<av16::Stream>(decoder);
      reference->reset(pre);
      auto start=trace?perf066::Clock::now():perf066::Clock::time_point{};
      for(int id:ids) logits=reference->token(id);
      if(trace) trace->prefill_ms+=perf066::ms(start);
    }
    last_backend=vk?"vulkan":"cpu";
    if(trace) trace->backend=last_backend;
    Ids consumed;
    auto next=[&](int id) {
      try {
        T result;
        if(vk) {
          try {result=vk->token(id);}
          catch(const std::exception &) {
            if(gpu::current_mode()==gpu::Mode::Vulkan) throw;
            clear_cache();local_vk.reset();vk=nullptr;reuse=false;
            last_backend="mixed";if(trace) trace->backend=last_backend;
            local=std::make_unique<infer050::Stream>(decoder,needed,inference_weights(),inference_quant());
            fast=local.get();fast->prefill(pre,ids);
            for(int previous:consumed) fast->advance(previous);
            result=fast->token(id);
          }
        } else result=fast?fast->token(id):reference->token(id);
        consumed.push_back(id);
        if(reuse) cached_ids.push_back(id);
        return result;
      } catch(...) {if(reuse) clear_cache();throw;}
    };
    check_cancel();
    string out,carry;if(generated_tokens) *generated_tokens=0;
    uni20::Options opt=sampling?*sampling:uni20::Options{};
    if(sampling) {opt.max_tokens=limit;uni20::check_options(opt);}
    std::mt19937 rng(sampling?opt.seed:state.seed);
    std::unordered_set<int> emitted;
    bool reference_sampler=sampler067::reference() || sampling;
    sampler070::Cache candidate_cache;
    if(!reference_sampler) init_sampler();
    perf066::Clock::time_point first_token{};
    auto valid=[](const string &partial,const string &piece) {
      size_t n=0;return uni20::prefix(partial+piece,n);
    };
    for(int step=0;step<limit;step++) {
      check_cancel();
      int id;
      if(reference_sampler) {
        auto choices=sampler067::choices(base->tok.pieces,carry,valid);
        if(sampling && opt.penalty!=1 && !emitted.empty()) {
          V scores=logits->x;
          for(int prev:emitted) scores[prev]=scores[prev]<0?scores[prev]*opt.penalty:scores[prev]/opt.penalty;
          id=uni20::choose(scores,std::move(choices),opt,rng);
        } else id=uni20::choose(logits->x,std::move(choices),opt,rng);
      } else if(carry.empty()) id=sampler067::greedy(logits->x,*initial_choices);
      else {
        const auto &choices=candidate_cache.get(base->tok.pieces,carry,valid);
        id=sampler067::greedy(logits->x,choices);
      }
      if(trace && step==0) {
        first_token=perf066::Clock::now();
        trace->first_token_ms=std::chrono::duration<double,std::milli>(first_token-trace->start).count();
      }
      if(id==1) break;
      if(trace) ++trace->tokens;
      if(generated_tokens) ++*generated_tokens;
      string bytes=carry+base->tok.pieces[id];size_t n=0;
      need(uni20::prefix(bytes,n),"Invalid generated UTF-8");
      string chunk=bytes.substr(0,n);out+=chunk;carry=bytes.substr(n);
      if(sampling) emitted.insert(id);
      if(stream && !chunk.empty() && stream(chunk.c_str(),stream_user))
        throw std::runtime_error("Request cancelled");
      if(step+1<limit) logits=next(id);
    }
    sampler_hits+=candidate_cache.hits;sampler_misses+=candidate_cache.misses;
    if(trace) {
      if(first_token!=perf066::Clock::time_point{}) trace->decode_ms=perf066::ms(first_token);
      if(vk) {
        auto after=vk->counters();
        trace->dispatches=after.dispatches-before_gpu.dispatches;
        trace->uploaded=after.uploaded-before_gpu.uploaded;
        trace->downloaded=after.downloaded-before_gpu.downloaded;
        trace->submit_wait_ms=after.submit_wait_ms-before_gpu.submit_wait_ms;
        trace->host_copy_ms=after.host_copy_ms-before_gpu.host_copy_ms;
        trace->submissions=after.submissions-before_gpu.submissions;
        trace->flushed=after.flushed-before_gpu.flushed;
        trace->invalidated=after.invalidated-before_gpu.invalidated;
        trace->pipeline_binds=after.pipeline_binds-before_gpu.pipeline_binds;
        trace->descriptor_binds=after.descriptor_binds-before_gpu.descriptor_binds;
      }
    }
    return out;
  }
  int render(int kind,const string &prompt,const string &out,int limit,
             const std::function<bool()> &cancel={}) {
    uni20::Options o;o.max_tokens=limit;
    if(!compact_quant && (!infer050::wants_int8() || gpu::current_mode()==gpu::Mode::Vulkan))
      return uni20::render(*base,kind,prompt,"","",out,o,cancel);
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
      if(cancel && cancel()) throw std::runtime_error("Request cancelled");
      std::vector<int> choices(base->book.k);std::iota(choices.begin(),choices.end(),lo);
      if(kind && i>0) choices.push_back(1);
      int id=uni20::choose(logits->x,std::move(choices),o,rng);
      if(id==1) break;
      codes.push_back(id-lo);if(i+1<count) logits=stream.token(id);
    }
    syn17::output(base->book,out,kind!=0,codes);return int(codes.size());
  }
  string generate_text(const string &task,const string &path,const string &question,int limit=64,
                       int *generated_tokens=nullptr,const std::function<bool()> &cancel={}) {
    if(cancel && cancel()) throw std::runtime_error("Request cancelled");
    std::unique_ptr<media050::Tiles> tiles;
    if(task=="caption" || task=="vqa") tiles=std::make_unique<media050::Tiles>(media050::image(path,state.side,state.tiles));
    auto pre=image_prefix(tiles.get());
    return generate_messages(pre,{{"user",task=="caption"?"描述图像":question}},limit,generated_tokens,cancel);
  }
  string classify(const string &kind,const string &path,const std::function<bool()> &cancel={}) {
    const std::vector<string> *labels=nullptr;V scores;
    if(kind=="image") {
      labels=&images;need(!labels->empty(),"No image classes");
      auto x=classify_image(media050::image(path,state.side,state.tiles));scores=x->x;
    } else {
      need(kind=="audio","Expected image or audio");labels=&audios;need(!labels->empty(),"No audio classes");
      media050::Wav wav(path);scores.assign(labels->size(),0);
      int count=0;int64_t win=int64_t(wav.rate)*4;
      for(int64_t a=0;a<wav.frames;a+=win) {
        if(cancel && cancel()) throw std::runtime_error("Request cancelled");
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
