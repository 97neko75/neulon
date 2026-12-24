#include "training.hpp"
#include "train16.hpp"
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
const char *nl_version() { return "0.1.6-alpha"; }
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
