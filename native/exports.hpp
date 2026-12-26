#include "training.hpp"
#include "train16.hpp"
#include "synth17.hpp"
#include "train17.hpp"
#include "unified20.hpp"
#include "train20.hpp"
#include "alignment030.hpp"
#include "train030.hpp"
#include "gpu_check.hpp"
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
const char *nl_version() { return "0.4.0-alpha"; }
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
  std::unique_ptr<syn17::Session> session;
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
  std::unique_ptr<uni20::Session> session;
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
