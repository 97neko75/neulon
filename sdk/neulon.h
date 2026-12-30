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
typedef struct nl_synth nl_synth;
typedef struct nl_synth_options {
  int max_tokens, top_k;
  float temperature;
  uint32_t seed;
} nl_synth_options;
typedef struct nl_options {
  int max_tokens, top_k;
  float temperature, top_p, penalty;
  int raw, stateless;
} nl_options;
/* UTF-8, caller owns all input buffers. One handle per session.
 * On failure returns NULL or -1. nl_error is per thread. */
NL const char *nl_version(void);
/* Mode is thread-local: auto, cpu or vulkan. Vulkan mode fails on GPU errors.
 * JSON pointers belong to the calling thread and are replaced by the next
 * backend info/stats call. CPU-only builds reject vulkan mode. */
NL int nl_backend_set(const char *mode);
/* Release process-wide GPU resources before unloading the DLL. No calls may
 * be in flight. The next GPU operation initializes the backend again. */
NL int nl_backend_release(void);
NL const char *nl_backend_info(void);
NL const char *nl_backend_stats(int reset);
NL const char *nl_backend_check(void);
NL const char *nl_backend_bench(int size,int iterations);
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
/* NEULM017 media synthesis. kind is 0 for image, 1 for audio.
 * Output must be a new .png or .wav file. Handles are not thread-safe. */
NL nl_synth *nl_synth_open(const char *directory);
NL nl_synth *nl_synth_fork(nl_synth *model);
NL void nl_synth_close(nl_synth *model);
NL const char *nl_synth_info(nl_synth *model);
NL int nl_synth_render(nl_synth *model, int kind, const char *prompt,
                       const char *input_image, const char *input_audio,
                       const char *output, const nl_synth_options *options);
NL int nl_synth_reconstruct(nl_synth *model, int kind, const char *input,
                            const char *output);
NL int nl_synth_train(const char *mode, const char *corpus, const char *directory,
                      const char *profile, int side, int codes, int epochs,
                      int batch, int accumulation, float lr);
/* NEULM020/021 unified model. All strings are UTF-8. Handles are not thread-safe. */
typedef struct nl20 nl20;
typedef struct nl20_message { const char *role, *content; } nl20_message;
typedef struct nl20_options {
  int max_tokens, top_k;
  float temperature, top_p, penalty;
  uint32_t seed;
} nl20_options;
typedef struct nl20_train_options {
  const char *profile, *validation;
  int side, codes, merges, epochs, batch, accumulation;
  float lr;
  int reset_best;
} nl20_train_options;
/* The callback receives complete UTF-8 chunks. Return nonzero to cancel.
 * Do not reenter the same handle from a callback. */
typedef int (*nl20_callback)(const char *chunk, void *user);
NL nl20 *nl20_open(const char *directory);
NL nl20 *nl20_fork(nl20 *model);
NL void nl20_close(nl20 *model);
NL void nl20_reset(nl20 *model);
NL const char *nl20_info(nl20 *model);
/* 1 = CRC32 verified, 0 = legacy checkpoint without CRC, -1 = null handle. */
NL int nl20_integrity(nl20 *model);
/* Write a unified checkpoint into a new directory. Preserves optimizer and trainer state. */
NL int nl20_export(nl20 *model, const char *new_directory);
NL const char *nl20_text(nl20 *model);
/* Return 0 when ended, 1 when truncated, 2 when cancelled, -1 on error. */
NL int nl20_complete(nl20 *model, const nl20_message *messages, int count,
                     const char *image, const char *audio, const nl20_options *options,
                     nl20_callback callback, void *user);
NL int nl20_chat(nl20 *model, const char *prompt, const char *image, const char *audio,
                 const nl20_options *options, nl20_callback callback, void *user);
/* kind 0 is image, 1 is audio. Output must be a new PNG or WAV file. */
NL int nl20_render(nl20 *model, int kind, const char *prompt, const char *image,
                   const char *audio, const char *output, const nl20_options *options);
NL int nl20_train(const char *mode, const char *corpus, const char *directory,
                  const nl20_train_options *options);
/* 030 shares the nl20 handle and supports the same inference functions.
 * Initialize options with nl30_default_options before changing fields. */
typedef struct nl30_options {
  uint32_t size;
  const char *init, *pairs, *validation, *pair_validation, *profile;
  int side, codes, merges, epochs, batch, accumulation, warmup, patience;
  uint32_t seed;
  int limit_epochs;
  float lr, decay, alignment, temperature, clip;
} nl30_options;
NL void nl30_default_options(nl30_options *options);
NL int nl30_train(const char *mode,const char *corpus,const char *directory,
                  const nl30_options *options);
/* kind 0=text, 1=image path, 2=audio path. Query dimension with out=NULL, capacity=0.
 * Returns dimension on success or -1 on failure. Embeddings are L2 normalized. */
NL int nl30_embed(nl20 *model,int kind,const char *input,float *out,int capacity);
/* NEULM050 tiled vision, CTC speech and multimodal task model.
 * Strings are UTF-8. A handle is not thread-safe. */
typedef struct nl50 nl50;
typedef struct nl50_options {
  uint32_t size;
  const char *init, *validation, *profile;
  uint32_t epochs, seed, accumulation, tile_side, max_tiles, limit_epochs;
  float lr;
} nl50_options;
NL void nl50_default_options(nl50_options *options);
NL int nl50_train(const char *mode,const char *manifest,const char *directory,
                  const nl50_options *options);
NL nl50 *nl50_open(const char *directory);
/* Forks independent inference state while sharing immutable CPU weights.
 * Do not fork a handle while it is being used. Each fork must be closed. */
NL nl50 *nl50_fork(nl50 *model);
NL void nl50_close(nl50 *model);
NL const char *nl50_info(nl50 *model);
/* KV cache statistics are handle-owned JSON. Clear releases cached KV memory.
 * Counters are cumulative until the handle is closed. */
NL const char *nl50_cache_stats(nl50 *model);
NL int nl50_cache_clear(nl50 *model);
/* Current KV allocation in bytes. A null handle returns zero. */
NL uint64_t nl50_cache_bytes(nl50 *model);
/* Sets a per-handle KV limit and clears existing cache. */
NL int nl50_set_kv_budget(nl50 *model,uint64_t bytes);
/* Multi-turn chat. Messages alternate user and assistant, with an optional
 * initial system message. Result is handle-owned JSON. */
typedef int (*nl50_cancel_fn)(void *user);
/* Return nonzero from cancel to stop at the next token boundary.
 * A cancelled call returns NULL and nl_error() reports Request cancelled. */
NL const char *nl50_complete_ex(nl50 *model,const nl20_message *messages,int count,int max_tokens,
                                nl50_cancel_fn cancel,void *user);
NL const char *nl50_complete(nl50 *model,const nl20_message *messages,int count,int max_tokens);
/* Greedy chat latency and token throughput, with optional warmup runs. */
NL const char *nl50_bench(nl50 *model,const char *prompt,int max_tokens,int warmup,int iterations);
/* Compare full text requests on CPU and Vulkan. Optional policy_path writes
 * a local calibration only when outputs match and at least one token are generated.
 * Result is handle-owned JSON. A NULL or empty path disables file writing. */
NL const char *nl50_profile(nl50 *model,const char *prompt,int max_tokens,int warmup,
                             int iterations,const char *policy_path);
/* task is image_class, audio_class, transcribe, caption, vqa or chat.
 * input is a UTF-8 path; question is used by vqa/chat. JSON result belongs
 * to the handle until the next call. max_tokens controls text generation. */
NL const char *nl50_predict(nl50 *model,const char *task,const char *input,
                            const char *question,int max_tokens);
NL const char *nl50_predict_ex(nl50 *model,const char *task,const char *input,
                               const char *question,int max_tokens,nl50_cancel_fn cancel,void *user);
NL int nl50_render_ex(nl50 *model,int kind,const char *prompt,const char *output,int max_tokens,
                      nl50_cancel_fn cancel,void *user);
NL int nl50_render(nl50 *model,int kind,const char *prompt,const char *output,int max_tokens);
NL int nl_legacy(int argc, char **argv);

/* 0.7 language training. Modes: pretrain, sft, resume, eval-pretrain,
 * eval-sft. Fresh training writes a new 050-compatible model directory.
 * Resume uses the saved settings; validation must match the original file. */
typedef struct nl070_train_options {
  uint32_t size, epochs, seed, accumulation, context, warmup, patience, limit_epochs;
  float lr;
  const char *profile, *init, *validation;
} nl070_train_options;
NL void nl070_train_defaults(nl070_train_options *options);
NL int nl070_train(const char *mode,const char *jsonl,const char *directory,
                   const nl070_train_options *options);

/* UTF-8 chunks are valid complete code points. A nonzero callback return
 * cancels generation. Result is handle-owned JSON, as with nl50_complete. */
typedef struct nl070_chat_options {
  uint32_t size, seed;
  int max_tokens, top_k;
  float temperature, top_p, repetition_penalty;
} nl070_chat_options;
typedef int (*nl070_stream_fn)(const char *chunk,void *user);
NL void nl070_chat_defaults(nl070_chat_options *options);
NL const char *nl070_chat(nl50 *model,const nl20_message *messages,int count,
                          const nl070_chat_options *options,nl070_stream_fn stream,
                          nl50_cancel_fn cancel,void *user);
/* NEULQ076 is an inference-only CPU container. bits must be 4 or 8.
 * Output paths must not exist. Growth appends identity-initialized blocks;
 * the resulting 050 directory must be trained further. */
NL int nl076_pack(const char *source,const char *output,int bits);
NL int nl076_grow(const char *source,const char *output,int layers);
/* Teacher-forced CPU comparison against the original source. JSON is owned
 * by the calling thread and replaced by the next comparison. */
NL const char *nl076_compare(const char *source,const char *packed,const char *prompt,int steps);
/* 0.8 language training. Modes are pretrain, sft and resume.
 * Batches group equal-length windows; checkpoints are saved only after an
 * optimizer update. Resume requires the same data and validation files.
 * stop_steps=0 runs to completion. On resume checkpoint_steps=0 retains
 * the saved interval. Inputs and option strings remain owned by the caller. */
typedef struct nl080_train_options {
  uint32_t size, epochs, seed, accumulation, context, warmup, patience;
  uint32_t batch, checkpoint_steps, stop_steps;
  float lr;
  const char *profile, *init, *validation;
} nl080_train_options;
NL void nl080_train_defaults(nl080_train_options *options);
NL int nl080_train(const char *mode,const char *jsonl,const char *directory,
                   const nl080_train_options *options);

#ifdef __cplusplus
}
#endif
#endif
