#include "training.hpp"
#include "train16.hpp"
#include "synth17.hpp"
#include "train17.hpp"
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
const char *nl_version() { return "0.1.7-alpha"; }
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
