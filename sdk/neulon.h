#ifndef NEULON_H
#define NEULON_H
#include <stdint.h>
#ifdef _WIN32
#ifdef NEULON_BUILD
#define NL __declspec(dllexport)
#else
#define NL __declspec(dllimport)
#endif
#else
#define NL __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif
typedef struct nl_model nl_model;
typedef struct nl_options {
  int max_tokens, top_k;
  float temperature, top_p, penalty;
  int raw, stateless;
} nl_options;
/* UTF-8, caller owns all input buffers. One handle per session.
 * On failure returns NULL or -1. nl_error is per thread. */
NL const char *nl_version(void);
NL const char *nl_error(void);
NL nl_model *nl_open(const char *directory);
NL void nl_close(nl_model *model);
NL void nl_reset(nl_model *model);
/* Strings returned below belong to the handle. Copy before next call. */
NL const char *nl_info(nl_model *model);
NL const char *nl_generate(nl_model *model, const char *prompt, const char *bmp,
                           const char *wav, const nl_options *options);
NL float nl_confidence(nl_model *model);
NL int nl_history_saved(nl_model *model);
NL int nl_uncertain(nl_model *model);
NL int nl_train(const char *mode, const char *corpus, const char *directory,
                const char *profile, int epochs, int batch, int accumulation,
                float lr);
NL int nl_matmul(const float *a, const float *b, float *out, int n, int k,
                 int d);
NL int nl_legacy(int argc, char **argv);
#ifdef __cplusplus
}
#endif
#endif
