#include "training.hpp"
#include "train16.hpp"
#include "synth17.hpp"
#include "train17.hpp"
#include "unified20.hpp"
#include "train20.hpp"
#include "alignment030.hpp"
#include "train030.hpp"
#include "gpu_check.hpp"
#include "media050.hpp"
#include "ctc050.hpp"
#include "recompute055.hpp"
#include "metrics056.hpp"
#include "batch056.hpp"
#include "real050.hpp"
#include "checkpoint050.hpp"
#include "train050.hpp"
#include "language075.hpp"
#include "train080.hpp"
#include "packed076.hpp"
#include "grow076.hpp"
#include "compare076.hpp"
static thread_local std::string last_error;
template <class F, class R> static R guard(F fn, R failure) noexcept {
  try {
    last_error.clear();
    return fn();
  } catch (const std::exception &e) {
    last_error = e.what();
  } catch (...) {
    last_error = "Unknown engine error";
  }
  return failure;
}
const char *nl_version() { return "0.8.4-alpha"; }
const char *nl_error() { return last_error.c_str(); }
nl_model *nl_open(const char *path) {
  return guard(
      [&] {
        util::need(path && *path, "Missing model path");
        return new nl_model(path);
      },
      (nl_model *)nullptr);
}
void nl_close(nl_model *m) { delete m; }
void nl_reset(nl_model *m) {
  if (m)
    m->history.clear();
}
const char *nl_info(nl_model *m) { return m ? m->info.c_str() : nullptr; }
const char *nl_generate(nl_model *m, const char *text, const char *image,
                        const char *audio, const nl_options *opt) {
  return guard(
      [&] {
        util::need(m && text, "Missing model or prompt");
        m->generate(text, image ? image : "", audio ? audio : "",
                    opt ? *opt : nl_options{48, 24, 0, .9f, 1.08f, 0, 0});
        return m->answer.c_str();
      },
      (const char *)nullptr);
}
int nl_history_saved(nl_model *m) { return m && m->saved; }
int nl_uncertain(nl_model *m) { return !m || m->uncertain; }
float nl_confidence(nl_model *m) { return m ? m->confidence : 0; }
int nl_train(const char *mode, const char *corpus, const char *directory,
             const char *profile, int epochs, int batch, int accumulation,
             float lr) {
  return guard(
      [&] {
        util::need(mode && corpus && directory, "Missing training argument");
        std::string op = mode, preset = profile ? profile : "av16-micro";
        if ((op == "train" && preset.starts_with("av16-")) ||
            (op != "train" && av16::is16(util::join(directory, "model.bin"))))
          av16::train(op, corpus, directory, preset, epochs, batch, accumulation, lr);
        else
          adapter::train(op, corpus, directory, preset, epochs, batch, accumulation, lr);
        return 0;
      },
      -1);
}
int nl_matmul(const float *a, const float *b, float *out, int n, int k, int d) {
  return guard(
      [&] {
        check(a && b && out && n > 0 && k > 0 && d > 0 &&
              1LL * n * k <= 100000000 && 1LL * k * d <= 100000000 &&
              1LL * n * d <= 100000000);
        std::fill_n(out, n * d, 0.f);
        cpu::gemm(a, b, out, n, k, d);
        return 0;
      },
      -1);
}
int nl_legacy(int argc, char **argv) {
  return guard(
      [&] {
        check(argc > 0 && argv);
        return legacy_main(argc, argv);
      },
      -1);
}

struct nl_synth {
  std::shared_ptr<syn17::Session> session;
  std::string info;
  explicit nl_synth(const std::string &dir)
      : session(syn17::Session::load(util::join(dir,"model.bin"))) {
    auto c=session->weights.model.c; size_t count=0;
    for(auto p:session->weights.model.params) count+=p->x.size();
    info="{\"format\":\"NEULM017\",\"params\":"+std::to_string(count)+
      ",\"side\":"+std::to_string(session->book.side)+",\"codes\":"+std::to_string(session->book.k)+
      ",\"width\":"+std::to_string(c.d)+",\"layers\":"+std::to_string(c.layers)+
      ",\"context\":"+std::to_string(c.context)+",\"epochs\":"+std::to_string(session->weights.epoch)+
      ",\"steps\":"+std::to_string(session->weights.opt.t)+"}";
  }
};
nl_synth *nl_synth_open(const char *dir) {
  return guard([&] { util::need(dir && *dir,"Missing synthesis directory"); return new nl_synth(dir); },
               (nl_synth *)nullptr);
}
void nl_synth_close(nl_synth *s) { delete s; }
nl_synth *nl_synth_fork(nl_synth *s) {
  return guard([&] {util::need(s,"Missing synthesis handle");return new nl_synth(*s);},(nl_synth *)nullptr);
}
const char *nl_synth_info(nl_synth *s) { return s?s->info.c_str():nullptr; }
int nl_synth_render(nl_synth *s,int kind,const char *prompt,const char *image,
                    const char *audio,const char *out,const nl_synth_options *opt) {
  return guard([&] {
    util::need(s && prompt && out && (kind==0 || kind==1),"Invalid synthesis arguments");
    auto o=opt?*opt:nl_synth_options{64,24,0,97};
    return syn17::render(*s->session,kind==1,prompt,image?image:"",audio?audio:"",out,
                         o.max_tokens,o.temperature,o.top_k,o.seed);
  },-1);
}
int nl_synth_reconstruct(nl_synth *s,int kind,const char *input,const char *out) {
  return guard([&] {
    util::need(s && input && out && (kind==0 || kind==1),"Invalid codec arguments");
    return syn17::reconstruct(*s->session,kind==1,input,out);
  },-1);
}
int nl_synth_train(const char *mode,const char *corpus,const char *dir,const char *profile,
                   int side,int codes,int epochs,int batch,int accumulation,float lr) {
  return guard([&] {
    util::need(mode && corpus && dir,"Missing synthesis training argument");
    syn17::train(mode,corpus,dir,profile?profile:"micro",side,codes,epochs,batch,accumulation,lr);
    return 0;
  },-1);
}

struct nl20 {
  std::shared_ptr<uni20::Session> session;
  std::vector<uni20::Message> history;
  std::string info,text;
  explicit nl20(const std::string &dir)
    :session(uni20::Session::load(util::join(dir,"model.bin"))) {
    auto c=session->weights->model.c; size_t n=0;
    for(auto p:session->weights->model.params) n+=p->x.size();
    info="{\"format\":\""+std::string(session->trainer.active?"NEULM030":session->checksum_verified?"NEULM021":"NEULM020")+
      "\",\"integrity\":\""+(session->checksum_verified?"crc32":"legacy-unverified")+
      "\",\"params\":"+std::to_string(n)+
      ",\"vocab\":"+std::to_string(c.vocab)+",\"merges\":"+std::to_string(session->tok.merges.size())+
      ",\"characters\":"+std::to_string(session->tok.alphabet.size())+
      ",\"width\":"+std::to_string(c.d)+",\"layers\":"+std::to_string(c.layers)+
      ",\"context\":"+std::to_string(c.context)+",\"flags\":"+std::to_string(session->flags)+
      ",\"side\":"+std::to_string(session->book.side)+",\"codes\":"+std::to_string(session->book.k)+
      ",\"epochs\":"+std::to_string(session->weights->epoch)+
      ",\"steps\":"+std::to_string(session->weights->opt.t);
    if(session->trainer.active) {
      auto &t=session->trainer;
      info+=",\"trainer\":{\"completed\":"+std::to_string(t.completed)+
        ",\"epochs\":"+std::to_string(t.epochs)+",\"steps\":"+std::to_string(t.steps)+
        ",\"total_steps\":"+std::to_string(t.total_steps)+",\"stale\":"+std::to_string(t.stale)+"}";
    }
    info+="}";
  }
};
static uni20::Options options20(const nl20_options *o) {
  return o?uni20::Options{o->max_tokens,o->top_k,o->temperature,o->top_p,o->penalty,o->seed}:
           uni20::Options{};
}
nl20 *nl20_open(const char *dir) {
  return guard([&] {util::need(dir && *dir,"Missing model directory");return new nl20(dir);},
               (nl20 *)nullptr);
}
void nl20_close(nl20 *s) {delete s;}
nl20 *nl20_fork(nl20 *s) {
  return guard([&] {
    util::need(s,"Missing unified handle");
    auto *copy=new nl20(*s);copy->history.clear();copy->text.clear();return copy;
  },(nl20 *)nullptr);
}
void nl20_reset(nl20 *s) {if(s) {s->history.clear();s->text.clear();}}
const char *nl20_info(nl20 *s) {return s?s->info.c_str():nullptr;}
int nl20_integrity(nl20 *s) {return s?(s->session->checksum_verified?1:0):-1;}
int nl20_export(nl20 *s,const char *directory) {
  return guard([&] {
    util::need(s && directory && *directory,"Missing model or export directory");
    auto dir=util::u8(directory);
    util::need(util::fs::create_directories(dir),"Export directory must be new");
    auto file=util::join(directory,"model.bin");
    try {
      s->session->save(file);
    } catch (...) {
      std::error_code ignored;
      util::fs::remove(util::u8(file+".tmp"),ignored);
      util::fs::remove(dir,ignored);
      throw;
    }
    return 0;
  },-1);
}
const char *nl20_text(nl20 *s) {return s?s->text.c_str():nullptr;}
int nl20_complete(nl20 *s,const nl20_message *messages,int count,const char *image,
                  const char *audio,const nl20_options *options,nl20_callback cb,void *user) {
  return guard([&] {
    util::need(s && messages && count>=1 && count<=128,"Invalid messages");
    std::vector<uni20::Message> ms;
    for(int i=0;i<count;i++) {
      util::need(messages[i].role && messages[i].content,"Invalid message");
      ms.push_back({messages[i].role,messages[i].content});
    }
    return uni20::complete(*s->session,ms,image?image:"",audio?audio:"",options20(options),s->text,cb,user);
  },-1);
}
int nl20_chat(nl20 *s,const char *prompt,const char *image,const char *audio,
              const nl20_options *options,nl20_callback cb,void *user) {
  return guard([&] {
    util::need(s && prompt && *prompt,"Missing prompt");
    auto ms=s->history;ms.push_back({"user",prompt});
    int status=uni20::complete(*s->session,ms,image?image:"",audio?audio:"",
                               options20(options),s->text,cb,user);
    if(status==0 && !s->text.empty()) {
      s->history.push_back({"user",prompt});s->history.push_back({"assistant",s->text});
      while(s->history.size()>126) s->history.erase(s->history.begin(),s->history.begin()+2);
    }
    return status;
  },-1);
}
int nl20_render(nl20 *s,int kind,const char *prompt,const char *image,const char *audio,
                const char *output,const nl20_options *options) {
  return guard([&] {
    util::need(s && prompt && output,"Invalid render arguments");
    return uni20::render(*s->session,kind,prompt,image?image:"",audio?audio:"",
                        output,options20(options));
  },-1);
}
int nl20_train(const char *mode,const char *corpus,const char *dir,const nl20_train_options *o) {
  return guard([&] {
    util::need(mode && corpus && dir && o,"Invalid training arguments");
    uni20::TrainOptions opts;
    opts.profile=o->profile?o->profile:"micro";opts.validation=o->validation?o->validation:"";
    opts.side=o->side;opts.codes=o->codes;opts.merges=o->merges;opts.epochs=o->epochs;
    opts.batch=o->batch;opts.accum=o->accumulation;opts.lr=o->lr;opts.reset_best=o->reset_best!=0;
    uni20::train20(mode,corpus,dir,opts);return 0;
  },-1);
}
void nl30_default_options(nl30_options *o) {
  if(o) *o={sizeof(nl30_options),nullptr,nullptr,nullptr,nullptr,"small",
             32,32,256,10,4,1,0,0,97,0,.001f,.01f,1,.07f,1};
}
int nl30_train(const char *mode,const char *corpus,const char *dir,const nl30_options *o) {
  return guard([&] {
    util::need(mode && corpus && dir && o && o->size==sizeof(nl30_options),"Invalid 030 options");
    train030::Options v;
    v.init=o->init?o->init:"";v.pairs=o->pairs?o->pairs:"";
    v.validation=o->validation?o->validation:"";v.pair_validation=o->pair_validation?o->pair_validation:"";
    v.base.profile=o->profile?o->profile:"small";v.base.side=o->side;
    v.base.codes=o->codes;v.base.merges=o->merges;
    auto &t=v.state;
    util::need(o->epochs>0 && o->batch>=2 && o->accumulation>0 && o->warmup>=0 &&
      o->patience>=0 && o->limit_epochs>=0,"Invalid 030 settings");
    t.epochs=o->epochs;t.batch=o->batch;t.accumulation=o->accumulation;t.warmup=o->warmup;
    t.patience=o->patience;t.seed=o->seed;t.lr=o->lr;t.decay=o->decay;
    t.alignment=o->alignment;t.temperature=o->temperature;t.clip=o->clip;v.limit=o->limit_epochs;
    train030::run(mode,corpus,dir,v);return 0;
  },-1);
}
int nl30_embed(nl20 *s,int kind,const char *input,float *out,int capacity) {
  return guard([&] {
    util::need(s && kind>=0 && kind<=2,"Invalid embedding handle or kind");
    int d=s->session->weights->model.c.d;
    if(!out && capacity==0) return d;
    util::need(input && *input && out && capacity>=d,"Invalid embedding buffer or input");
    auto x=align030::embed(*s->session,kind,input);
    for(float v:x->x) util::need(std::isfinite(v),"Nonfinite embedding");
    std::copy(x->x.begin(),x->x.end(),out);return d;
  },-1);
}

// Backend selection applies to the calling thread. Returned JSON is thread-local.
static thread_local std::string backend_json;
int nl_backend_set(const char *mode) {
  return guard([&]{util::need(mode!=nullptr,"Missing backend mode");gpu::set_mode(mode);return 0;},-1);
}
int nl_backend_release() {
  return guard([&]{gpu::release();return 0;},-1);
}
const char *nl_backend_info() {
  return guard([&]()->const char *{backend_json=gpu::info();return backend_json.c_str();},(const char *)nullptr);
}
const char *nl_backend_stats(int reset) {
  return guard([&]()->const char *{backend_json=gpu::stats(reset!=0);return backend_json.c_str();},(const char *)nullptr);
}

const char *nl_backend_check() {
  return guard([&]()->const char *{backend_json=gpucheck::check();return backend_json.c_str();},(const char *)nullptr);
}
const char *nl_backend_bench(int size,int iterations) {
  return guard([&]()->const char *{backend_json=gpucheck::bench(size,iterations);return backend_json.c_str();},(const char *)nullptr);
}

struct nl50 {
  std::unique_ptr<real050::Model50> model;
  std::string info,result;
  explicit nl50(real050::Model50 *unused) {}
  explicit nl50(const std::string &path):model(packed076::is_file(path)?
      packed076::load(path):real050::load(path,true)) {
    if(model->disk_bits) util::need(gpu::current_mode()!=gpu::Mode::Vulkan,
      "NEULQ076 requires CPU or auto backend");
    model->inference_handle=true;model->init_sampler();
    auto c=model->base->weights->model.c;
    uint64_t base=0,heads=0;
    for(auto p:model->base->weights->model.params) base+=uint64_t(p->n)*p->d;
    for(auto p:model->heads->params) heads+=p->x.size();
    auto layer_count=[](const omni::Layer &l) {
      uint64_t n=0;
      for(auto p:{l.q.w,l.q.b,l.k.w,l.k.b,l.v.w,l.v.b,l.proj.w,l.proj.b,
                  l.gate.w,l.gate.b,l.up.w,l.up.b,l.down.w,l.down.b}) n+=uint64_t(p->n)*p->d;
      return n;
    };
    auto &decoder=model->base->weights->model;
    uint64_t blocks=0;for(auto &l:decoder.blocks) blocks+=layer_count(l);
    uint64_t vision=layer_count(decoder.image_encoder),audio=layer_count(decoder.audio_encoder);
    info="{\"format\":\"NEULM050\",\"params\":"+std::to_string(base+heads)+
      ",\"base_params\":"+std::to_string(base)+",\"head_params\":"+std::to_string(heads)+
      ",\"decoder_params\":"+std::to_string(blocks)+
      ",\"image_encoder_params\":"+std::to_string(vision)+",\"audio_encoder_params\":"+std::to_string(audio)+
      ",\"shared_projection_params\":"+std::to_string(base-blocks-vision-audio)+
      ",\"training_resident_bytes\":"+std::to_string(16*(base+heads))+
      ",\"checkpoint_bytes_per_slot\":"+std::to_string(12*(base+heads))+
      ",\"vocab\":"+std::to_string(c.vocab)+",\"layers\":"+std::to_string(c.layers)+
      ",\"heads\":"+std::to_string(c.heads)+",\"context\":"+std::to_string(c.context)+
      ",\"width\":"+std::to_string(c.d)+
      ",\"image_classes\":"+std::to_string(model->images.size())+
      ",\"audio_classes\":"+std::to_string(model->audios.size())+
      ",\"ctc_characters\":"+std::to_string(model->alphabet.size())+
      ",\"tile_side\":"+std::to_string(model->state.side)+
      ",\"max_tiles\":"+std::to_string(model->state.tiles)+
      ",\"epochs\":"+std::to_string(model->state.completed)+
      ",\"steps\":"+std::to_string(model->state.steps)+"}";
    if(model->disk_bits) {
      info.pop_back();
      info+=",\"container\":\"NEULQ076\",\"inference_mode\":\"q"+std::to_string(model->disk_bits)+
        "\",\"quant_cache_bytes\":"+std::to_string(model->quant->bytes())+"}";
    } else if(infer050::wants_compact()) {
      model->enable_compact_quant();
      info.pop_back();
      info+=",\"inference_mode\":\"int8-compact\",\"quant_cache_bytes\":"+std::to_string(model->quant->bytes())+
        ",\"released_fp32_bytes\":"+std::to_string(model->released_bytes)+"}";
    }
  }
};
int nl076_pack(const char *source,const char *output,int bits) {
  return guard([&] {util::need(source && output,"Missing pack arguments");
    packed076::pack(source,output,bits);return 0;},-1);
}
int nl076_grow(const char *source,const char *output,int layers) {
  return guard([&] {util::need(source && output,"Missing growth arguments");
    grow076::run(source,output,layers);return 0;},-1);
}
const char *nl076_compare(const char *source,const char *packed,const char *prompt,int steps) {
  static thread_local std::string result;
  return guard([&]()->const char * {
    util::need(source && packed && prompt,"Missing comparison arguments");
    result=compare076::run(source,packed,prompt,steps);return result.c_str();
  },(const char *)nullptr);
}
void nl50_default_options(nl50_options *o) {
  if(o) *o={sizeof(nl50_options),nullptr,nullptr,"micro",10,97,1,64,4,0,.001f};
}
int nl50_train(const char *mode,const char *data,const char *dir,const nl50_options *o) {
  return guard([&] {
    util::need(mode && data && dir && o && o->size==sizeof(nl50_options),"Invalid 050 options");
    real050::Options v;
    v.init=o->init?o->init:"";v.validation=o->validation?o->validation:"";
    v.profile=o->profile?o->profile:"micro";v.epochs=o->epochs;v.seed=o->seed;
    v.accum=o->accumulation;v.side=o->tile_side;v.tiles=o->max_tiles;v.limit=o->limit_epochs;v.lr=o->lr;
    real050::run(mode,data,dir,v);return 0;
  },-1);
}
nl50 *nl50_open(const char *dir) {
  return guard([&]{util::need(dir && *dir,"Missing 050 model directory");return new nl50(dir);},(nl50 *)nullptr);
}
void nl50_close(nl50 *m) {delete m;}
nl50 *nl50_fork(nl50 *m) {
  return guard([&] {
    util::need(m,"Missing 050 handle");
    auto copy=std::make_unique<nl50>(m->model.get());
    copy->model=m->model->fork_inference();copy->info=m->info;
    return copy.release();
  },(nl50 *)nullptr);
}
const char *nl50_cache_stats(nl50 *m) {
  return guard([&]()->const char * {
    util::need(m,"Missing model");m->result=m->model->cache_info();return m->result.c_str();
  },(const char *)nullptr);
}
int nl50_set_kv_budget(nl50 *m,uint64_t bytes) {
  return guard([&] {
    util::need(m && bytes>=1024*1024,"KV budget must be at least 1 MiB");
    m->model->clear_cache();m->model->kv_budget_override=bytes;return 0;
  },-1);
}
uint64_t nl50_cache_bytes(nl50 *m) {
  return guard([&]()->uint64_t {util::need(m,"Missing 050 handle");return m->model->cache_bytes();},uint64_t(0));
}
int nl50_cache_clear(nl50 *m) {
  return guard([&] {util::need(m,"Missing model");m->model->clear_cache();return 0;},-1);
}
const char *nl50_info(nl50 *m) {return m?m->info.c_str():nullptr;}
const char *nl50_complete_ex(nl50 *m,const nl20_message *messages,int count,int limit,
                              nl50_cancel_fn cancel,void *user) {
  return guard([&]()->const char * {
    util::need(m && messages && count>=1 && count<=128 && limit>=1 && limit<=512,"Invalid chat arguments");
    std::vector<uni20::Message> ms;
    for(int i=0;i<count;i++) {
      util::need(messages[i].role && messages[i].content,"Invalid message");
      ms.push_back({messages[i].role,messages[i].content});
    }
    auto &model=*m->model;
    std::function<bool()> stop;
    if(cancel) stop=[&] {return cancel(user)!=0;};
    auto text=model.generate_messages(model.image_prefix(nullptr),ms,limit,nullptr,stop);
    m->result="{\"text\":"+util::quote(text)+"}";
    return m->result.c_str();
  },(const char *)nullptr);
}
const char *nl50_complete(nl50 *m,const nl20_message *messages,int count,int limit) {
  return nl50_complete_ex(m,messages,count,limit,nullptr,nullptr);
}
void nl080_train_defaults(nl080_train_options *o) {
  if(o) *o={sizeof(*o),3,97,4,128,20,0,4,100,0,.001f,"micro",nullptr,nullptr};
}
int nl080_train(const char *mode,const char *data,const char *dir,const nl080_train_options *o) {
  return guard([&] {
    util::need(mode && data && dir && o && o->size==sizeof(*o),"Invalid 080 training arguments");
    train080::Options v;
    v.language.profile=o->profile?o->profile:"micro";v.language.init=o->init?o->init:"";
    v.language.validation=o->validation?o->validation:"";v.language.epochs=o->epochs;
    v.language.seed=o->seed;v.language.accum=o->accumulation;v.language.context=o->context;
    v.language.warmup=o->warmup;v.language.patience=o->patience;v.language.lr=o->lr;
    util::need(o->batch>=1 && o->batch<=8,"Batch must be 1..8");
    v.batch=int(o->batch);v.checkpoint_steps=o->checkpoint_steps;v.stop_steps=o->stop_steps;
    train080::run(mode,data,dir,v);return 0;
  },-1);
}
void nl070_train_defaults(nl070_train_options *o) {
  if(o) *o={sizeof(*o),3,97,4,128,20,0,0,.001f,"micro",nullptr,nullptr};
}
int nl070_train(const char *mode,const char *data,const char *dir,const nl070_train_options *o) {
  return guard([&] {
    util::need(mode && data && dir && o && o->size==sizeof(*o),"Invalid 075 training arguments");
    lang075::Options v;
    v.profile=o->profile?o->profile:"micro";v.init=o->init?o->init:"";
    v.validation=o->validation?o->validation:"";v.epochs=o->epochs;v.seed=o->seed;
    v.accum=o->accumulation;v.context=o->context;v.warmup=o->warmup;
    v.patience=o->patience;v.limit=o->limit_epochs;v.lr=o->lr;
    lang075::run(mode,data,dir,v);return 0;
  },-1);
}
void nl070_chat_defaults(nl070_chat_options *o) {
  if(o) *o={sizeof(*o),97,128,40,.7f,.9f,1.05f};
}
const char *nl070_chat(nl50 *m,const nl20_message *messages,int count,
                       const nl070_chat_options *o,nl070_stream_fn stream,
                       nl50_cancel_fn cancel,void *user) {
  return guard([&]()->const char * {
    util::need(m && messages && count>=1 && count<=128 && o && o->size==sizeof(*o),
               "Invalid 075 chat arguments");
    uni20::Options opt{o->max_tokens,o->top_k,o->temperature,o->top_p,o->repetition_penalty,o->seed};
    uni20::check_options(opt);std::vector<uni20::Message> ms;
    for(int i=0;i<count;i++) {
      util::need(messages[i].role && messages[i].content,"Invalid message");
      ms.push_back({messages[i].role,messages[i].content});
    }
    std::function<bool()> stop;
    if(cancel) stop=[&] {return cancel(user)!=0;};
    auto &model=*m->model;
    auto text=model.generate_messages(model.image_prefix(nullptr),ms,opt.max_tokens,
                                     nullptr,stop,nullptr,&opt,stream,user);
    m->result="{\"text\":"+util::quote(text)+"}";
    return m->result.c_str();
  },(const char *)nullptr);
}
const char *nl50_bench(nl50 *m,const char *prompt,int limit,int warmup,int iterations) {
  return guard([&]()->const char * {
    util::need(m && prompt && *prompt && limit>=1 && limit<=512 && warmup>=0 && warmup<=10 &&
               iterations>=1 && iterations<=30,"Invalid benchmark arguments");
    auto &model=*m->model;int tokens=0;double fastest=INFINITY,slowest=0,total=0;
    auto run=[&](int &n) {return model.generate_text("chat","",prompt,limit,&n);};
    for(int i=0;i<warmup;i++) {int n=0;run(n);}
    auto before=gpu::stats(false);
    for(int i=0;i<iterations;i++) {
      int n=0;auto start=metrics056::Clock::now();run(n);
      double t=metrics056::seconds(start);tokens+=n;total+=t;
      fastest=std::min(fastest,t);slowest=std::max(slowest,t);
    }
    std::ostringstream out;
    out<<"{\"iterations\":"<<iterations<<",\"warmup\":"<<warmup<<",\"generated_tokens\":"<<tokens
       <<",\"mean_seconds\":"<<total/iterations<<",\"min_seconds\":"<<fastest
       <<",\"max_seconds\":"<<slowest<<",\"tokens_per_second\":"<<(total?tokens/total:0)
       <<",\"peak_rss_bytes\":"<<metrics056::peak_bytes()
       <<",\"backend_before\":"<<before<<",\"backend_after\":"<<gpu::stats(false)<<"}";
    m->result=out.str();return m->result.c_str();
  },(const char *)nullptr);
}
#include "profile066.hpp"
const char *nl50_predict_ex(nl50 *m,const char *task,const char *input,const char *question,int limit,
                             nl50_cancel_fn cancel,void *user) {
  return guard([&]()->const char * {
    util::need(m && task && input && question && limit>=1 && limit<=512,"Invalid 050 prediction");
    auto &s=*m->model;std::string t=task,p=input,q=question;
    std::function<bool()> stop;if(cancel) stop=[&] {return cancel(user)!=0;};
    if(stop && stop()) throw std::runtime_error("Request cancelled");
    if(t=="image_class" || t=="audio_class") {
      util::need(!p.empty(),"Missing media path");m->result=s.classify(t=="image_class"?"image":"audio",p,stop);
    } else {
      std::string text;
      if(t=="transcribe") {util::need(!p.empty(),"Missing audio path");text=s.transcribe_file(p,stop);}
      else {
        util::need(t=="caption" || t=="vqa" || t=="chat","Unknown 050 task");
        util::need((t=="chat" || !p.empty()) && (t=="caption" || !q.empty()),"Missing input or question");
        text=s.generate_text(t,p,q,limit,nullptr,stop);
      }
      m->result="{\"text\":"+util::quote(text)+"}";
    }
    return m->result.c_str();
  },(const char *)nullptr);
}
const char *nl50_predict(nl50 *m,const char *task,const char *input,const char *question,int limit) {
  return nl50_predict_ex(m,task,input,question,limit,nullptr,nullptr);
}
int nl50_render_ex(nl50 *m,int kind,const char *prompt,const char *out,int limit,
                   nl50_cancel_fn cancel,void *user) {
  return guard([&] {
    util::need(m && prompt && out && (kind==0 || kind==1) && limit>=1 && limit<=512,"Invalid 050 render");
    std::function<bool()> stop;if(cancel) stop=[&] {return cancel(user)!=0;};
    if(stop && stop()) throw std::runtime_error("Request cancelled");
    m->model->render(kind,prompt,out,limit,stop);return 0;
  },-1);
}

int nl50_render(nl50 *m,int kind,const char *prompt,const char *out,int limit) {
  return nl50_render_ex(m,kind,prompt,out,limit,nullptr,nullptr);
}
