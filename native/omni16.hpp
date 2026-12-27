#pragma once
#include <climits>
#include "vision_audio.hpp"

namespace av16 {
using namespace neulon;
using omni::Config;
using omni::Ids;

// Concatenate matrices along the token axis, preserving gradients.
inline T stack(const std::vector<T> &xs) {
  check(!xs.empty());
  int d = xs[0]->d, n = 0;
  for (auto x : xs) {
    check(x->d == d && x->n <= 100000000 / d - n);
    n += x->n;
  }
  auto y = tensor(n, d);
  y->inputs = xs;
  size_t offset = 0;
  for (auto x : xs) {
    std::copy(x->x.begin(), x->x.end(), y->x.begin() + offset);
    offset += x->x.size();
  }
  y->grad = [xs](const V &g) {
    size_t p = 0;
    for (auto x : xs)
      for (float &v : x->g)
        v += g[p++];
  };
  return y;
}

struct Decoder : Model {
  Config c;
  T words, kinds, image_x, image_y, audio_pos;
  Linear image, audio, head;
  omni::Layer image_encoder, audio_encoder;
  std::vector<omni::Layer> blocks;
  T table(int n) {
    auto t = tensor(n, c.d);
    for (float &x : t->x)
      x = std::uniform_real_distribution<float>(-.08f, .08f)(rng);
    params.push_back(t);
    return t;
  }
  static Config checked(Config cfg) {cfg.validate();return cfg;}
  explicit Decoder(Config cfg,uint32_t seed=97,bool defer=false)
      : Model(seed,defer), c(checked(cfg)), image(linear(image_dim, c.d)), audio(linear(audio_dim, c.d)),
        head(linear(c.d, c.vocab)), image_encoder(*this, c.d, c.heads),
        audio_encoder(*this, c.d, c.heads) {
    c.validate();
    words = table(c.vocab);
    // 0/1 are image present/absent, 2/3 are audio present/absent.
    kinds = table(4);
    image_x = table(image_side / patch);
    image_y = table(image_side / patch);
    audio_pos = table(max_audio_tokens);
    for (int i = 0; i < c.layers; i++)
      blocks.emplace_back(*this, c.d, c.heads);
  }
  T encode(T x, omni::Layer &l) {
    auto a = omni::rms(x);
    auto q = omni::rotate(l.q(a), x->n, c.heads);
    auto k = omni::rotate(l.k(a), x->n, c.heads);
    auto z = attention(q, k, l.v(a), x->n, c.heads, {x->n}, false);
    auto res = add(x, l.proj(z));
    auto normed = omni::rms(res);
    return add(res, l.down(omni::swiglu(l.gate(normed), l.up(normed))));
  }
  T prefix(const Media &m) {
    m.validate();
    std::vector<T> parts;
    parts.push_back(embedding(kinds, {m.images() ? 0 : 1}));
    if (m.images()) {
      auto input = tensor(m.images(), image_dim);
      input->x = m.image;
      Ids xs, ys;
      for (int y = 0; y < m.rows; ++y)
        for (int x = 0; x < m.cols; ++x) {
          xs.push_back(x);
          ys.push_back(y);
        }
      auto x = add(add(add(image(input), embedding(image_x, xs)),
                       embedding(image_y, ys)), embedding(kinds, {0}));
      parts.push_back(encode(x, image_encoder));
    }
    parts.push_back(embedding(kinds, {m.audios() ? 2 : 3}));
    if (m.audios()) {
      auto input = tensor(m.audios(), audio_dim);
      input->x = m.audio;
      Ids pos;
      for (int i = 0; i < m.audios(); ++i)
        pos.push_back(i);
      auto x = add(add(audio(input), embedding(audio_pos, pos)),
                   embedding(kinds, {2}));
      parts.push_back(encode(x, audio_encoder));
    }
    return stack(parts);
  }
  T forward(const Media &m, const Ids &ids, const Ids &take) {
    check(!ids.empty() && int(ids.size()) + m.prefix() <= c.context);
    auto x = stack({prefix(m), embedding(words, ids)});
    for (auto &b : blocks)
      x = b(x, x->n);
    return head(omni::rms(embedding(x, take)));
  }
};

struct Stream {
  Decoder &m;
  int pos = 0;
  std::vector<omni::KV> caches;
  explicit Stream(Decoder &m) : m(m), caches(m.c.layers) {}
  T step(T x) {
    check(pos < m.c.context);
    for (int i = 0; i < m.c.layers; ++i)
      x = m.blocks[i](x, 1, &caches[i], pos);
    ++pos;
    return x;
  }
  void reset(T prefix) {
    pos = 0;
    caches.assign(m.c.layers, {});
    for (int i = 0; i < prefix->n; ++i) {
      auto x = tensor(1, m.c.d);
      std::copy_n(prefix->x.begin() + i * m.c.d, m.c.d, x->x.begin());
      step(x);
    }
  }
  T token(int id) {
    return m.head(omni::rms(step(embedding(m.words, {id}))));
  }
};

struct Session {
  int epoch = 0;
  Decoder model;
  Adam opt;
  bool inference_only=false;
  explicit Session(Config c,uint32_t seed=97,bool inference_only=false,bool defer=false)
      : model(c,seed,defer),opt(model,!inference_only),inference_only(inference_only) {
    check(!defer || inference_only);
  }
  void state(FILE *f, bool writing, bool require_eof = true) {
    auto transfer = [&](void *p, size_t size) {
      check((writing ? std::fwrite(p, 1, size, f) : std::fread(p, 1, size, f)) == size);
    };
    transfer(&epoch, 4);
    transfer(&opt.t, 4);
    check(epoch >= 0 && epoch < 100000000 && opt.t >= 0 && opt.t < INT_MAX);
    if(inference_only) {
      check(!writing);
      for(auto p:model.params) {
        transfer(p->x.data(),p->x.size()*sizeof(float));
        for(float x:p->x) check(std::isfinite(x));
        size_t skip=2*p->x.size()*sizeof(float);
        check(skip<=LONG_MAX && std::fseek(f,long(skip),SEEK_CUR)==0);
        V().swap(p->g);
      }
      if(require_eof) check(std::fgetc(f)==EOF && !std::ferror(f));
      return;
    }
    for (size_t i = 0; i < model.params.size(); ++i)
      for (V *v : {&model.params[i]->x, &opt.m[i], &opt.v[i]}) {
        transfer(v->data(), v->size() * sizeof(float));
        if (!writing)
          for (float x : *v)
            check(std::isfinite(x) && (v != &opt.v[i] || x >= 0));
      }
    if (!writing && require_eof)
      check(std::fgetc(f) == EOF && !std::ferror(f));
  }
  void save(const char *path) {
    check(!inference_only);
    std::string tmp = std::string(path) + ".tmp";
    auto f = open_file(tmp.c_str(), "wb");
    check(std::fwrite("NEULM016", 1, 8, f.get()) == 8 &&
          std::fwrite(&model.c, sizeof(Config), 1, f.get()) == 1);
    state(f.get(), true);
    check(std::fclose(f.release()) == 0);
#ifdef _WIN32
    if (!MoveFileExW(util::wide(tmp).c_str(), util::wide(path).c_str(),
                     MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
      throw std::runtime_error("Checkpoint rename failed");
#else
    check(std::rename(tmp.c_str(), path) == 0);
#endif
  }
  static std::unique_ptr<Session> load(const char *path) {
    auto f = open_file(path, "rb");
    char magic[8];
    Config c{};
    if (std::fread(magic, 1, 8, f.get()) != 8 ||
        std::memcmp(magic, "NEULM016", 8) ||
        std::fread(&c, sizeof(Config), 1, f.get()) != 1)
      throw std::runtime_error("Expected NEULM016 checkpoint");
    c.validate();
    auto s = std::make_unique<Session>(c);
    s->state(f.get(), false);
    return s;
  }
};

inline bool is16(const std::string &path) {
  auto f = open_file(path.c_str(), "rb");
  char magic[8];
  return std::fread(magic, 1, 8, f.get()) == 8 && !std::memcmp(magic, "NEULM016", 8);
}
} // namespace av16
