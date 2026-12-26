#pragma once
#include <array>
#include <cstdint>
namespace omni {
using Ids = std::vector<int>;
struct Config {
  int vocab, d, layers, heads, context;
  void validate() const {
    check(vocab >= 260 && vocab <= 4096 && d >= 16 && d <= 512 && layers > 0 &&
          layers <= 26 && heads > 0 && heads <= 16 && d % (heads * 2) == 0 &&
          context >= 16 && context <= 512);
  }
};
inline T rms(T a) {
  int d = a->d;
  auto y = tensor(a->n, d);
  y->inputs = {a};
  auto inverse=[a,d](int p) {
    float s=0;for(int j=0;j<d;j++) s+=a->x[p+j]*a->x[p+j];
    return 1/std::sqrt(s/d+1e-5f);
  };
  if(!gpu::run(9,a->n,{gpu::input(a->x),gpu::output(y->x)},{uint32_t(d)}))
    for(int i=0;i<a->n;i++) {
      int p=i*d;float inv=inverse(p);
      for(int j=0;j<d;j++) y->x[p+j]=a->x[p+j]*inv;
    }
  y->grad=[a,d,inverse,z=y->x](const V &g) {
    if(gpu::run(10,a->n,{gpu::input(a->x),gpu::input(g),gpu::inout(a->g)},{uint32_t(d)})) return;
    for(int i=0;i<a->n;i++) {
      int p=i*d;float dot=0,inv=inverse(p);
      for(int j=0;j<d;j++) dot+=g[p+j]*z[p+j];
      for(int j=0;j<d;j++) a->g[p+j]+=inv*(g[p+j]-z[p+j]*(dot/d));
    }
  };
  return y;
}
inline T rotate(T a, int len, int heads, int offset = 0) {
  check(len > 0 && heads > 0 && a->d % (2 * heads) == 0 && offset>=0);
  auto y = tensor(a->n, a->d);
  y->inputs = {a};
  int h = a->d / heads;
  auto each = [=](auto f) {
    for (int j = 0; j < h; j += 2) {
      float freq = std::pow(10000.f, -float(j) / h);
      for (int i = 0; i < len; i++) {
        float angle = (offset + i) * freq, c = std::cos(angle),
              s = std::sin(angle);
        for (int n = i; n < a->n; n += len)
          for (int k = 0; k < heads; k++)
            f(n * a->d + k * h + j, c, s);
      }
    }
  };
  if(!gpu::run(13,a->x.size()/2,{gpu::input(a->x),gpu::output(y->x)},
               {uint32_t(a->d),uint32_t(heads),uint32_t(len),uint32_t(offset)}))
  each([&](int p, float c, float s) {
    y->x[p] = c * a->x[p] - s * a->x[p + 1];
    y->x[p + 1] = s * a->x[p] + c * a->x[p + 1];
  });
  y->grad = [=](const V &g) {
    if(gpu::run(14,g.size()/2,{gpu::input(g),gpu::inout(a->g)},
                {uint32_t(a->d),uint32_t(heads),uint32_t(len),uint32_t(offset)})) return;
    each([&](int p, float c, float s) {
      a->g[p] += c * g[p] + s * g[p + 1];
      a->g[p + 1] += c * g[p + 1] - s * g[p];
    });
  };
  return y;
}
inline T swiglu(T a, T b) {
  check(a->n == b->n && a->d == b->d);
  auto y = tensor(a->n, a->d);
  y->inputs = {a, b};
  if(!gpu::run(6,a->x.size(),{gpu::input(a->x),gpu::input(b->x),gpu::output(y->x)}))
    for(size_t i=0;i<a->x.size();i++) {
      float sig=1/(1+std::exp(-a->x[i]));y->x[i]=a->x[i]*sig*b->x[i];
    }
  y->grad=[a,b](const V &g) {
    bool da=gpu::run(7,g.size(),{gpu::input(a->x),gpu::input(b->x),gpu::input(g),gpu::inout(a->g)});
    bool db=gpu::run(8,g.size(),{gpu::input(a->x),gpu::input(b->x),gpu::input(g),gpu::inout(b->g)});
    if(da && db) return;
    for(size_t i=0;i<g.size();i++) {
      float sig=1/(1+std::exp(-a->x[i]));
      if(!da) a->g[i]+=g[i]*b->x[i]*sig*(1+a->x[i]*(1-sig));
      if(!db) b->g[i]+=g[i]*a->x[i]*sig;
    }
  };
  return y;
}
struct KV {
  V keys, values;
  T step(T q, T k, T v, int heads) {
    int d = q->d, h = d / heads;
    keys.insert(keys.end(), k->x.begin(), k->x.end());
    values.insert(values.end(), v->x.begin(), v->x.end());
    int n = keys.size() / d;
    auto y = tensor(1, d);
    if(gpu::run(39,heads,{gpu::input(q->x),gpu::input(keys),gpu::input(values),gpu::output(y->x)},
                {uint32_t(d),uint32_t(heads),uint32_t(n)})) return y;
    V scores(n);
    for (int start = 0; start < d; start += h) {
      float mx = -INFINITY, total = 0;
      for (int j = 0; j < n; j++) {
        float z = 0;
        for (int i = start; i < start + h; i++)
          z += q->x[i] * keys[j * d + i];
        scores[j] = z * (1 / std::sqrt(float(h)));
        mx = std::max(mx, scores[j]);
      }
      for (float &z : scores)
        total += (z = std::exp(z - mx));
      for (int j = 0; j < n; j++)
        for (int i = start; i < start + h; i++)
          y->x[i] += (scores[j] / total) * values[j * d + i];
    }
    return y;
  }
};
struct Layer {
  Model::Linear q, k, v, proj, gate, up, down;
  int heads;
  Layer(Model &m, int d, int h)
      : q(m.linear(d, d)), k(m.linear(d, d)), v(m.linear(d, d)),
        proj(m.linear(d, d)), gate(m.linear(d, 3 * d)), up(m.linear(d, 3 * d)),
        down(m.linear(3 * d, d)), heads(h) {}
  T operator()(T x, int len, KV *cache = nullptr, int pos = 0) {
    auto a = rms(x), Q = rotate(q(a), len, heads, pos),
         K = rotate(k(a), len, heads, pos), Vv = v(a);
    auto mix =
        cache ? cache->step(Q, K, Vv, heads)
              : attention(Q, K, Vv, len, heads, Ids(x->n / len, len), true);
    auto res = add(x, proj(mix)), z = rms(res);
    return add(res, down(swiglu(gate(z), up(z))));
  }
};
struct Decoder : Model {
  Config c;
  T words;
  Linear image, audio, head;
  std::vector<Layer> blocks;
  Decoder(Config cfg)
      : c(cfg), words(tensor(c.vocab, c.d)), image(linear(256, c.d)),
        audio(linear(256, c.d)), head(linear(c.d, c.vocab)) {
    for (auto &x : words->x)
      x = std::uniform_real_distribution<float>(-.22f, .22f)(rng);
    params.push_back(words);
    for (int i = 0; i < c.layers; i++)
      blocks.emplace_back(*this, c.d, c.heads);
  }
  T forward(T img, T wav, const Ids &ids, int len, const Ids &take) {
    int n = img->n;
    auto x = reshape(concat({image(img), audio(wav),
                             reshape(embedding(words, ids), {n, len * c.d})}),
                     {n * (len + 2), c.d});
    for (auto &layer : blocks)
      x = layer(x, len + 2);
    return head(rms(embedding(x, take)));
  }
};
struct Stream {
  Decoder &m;
  int pos = 0;
  std::vector<KV> caches;
  explicit Stream(Decoder &model) : m(model), caches(m.c.layers) {}
  T step(T x) {
    check(pos < m.c.context);
    for (int i = 0; i < m.c.layers; i++)
      x = m.blocks[i](x, 1, &caches[i], pos);
    pos++;
    return x;
  }
  void reset(T img, T wav) {
    pos = 0;
    caches.assign(m.c.layers, KV{});
    step(m.image(img));
    step(m.audio(wav));
  }
  T token(int id) { return m.head(rms(step(embedding(m.words, {id})))); }
};
struct Session {
  int epoch = 0;
  Decoder model;
  Adam opt;
  Session(Config c) : model(c), opt(model) {}
  void state(FILE *f, bool writing) {
    auto transfer = [&](void *p, size_t size) {
      if ((writing ? std::fwrite(p, 1, size, f) : std::fread(p, 1, size, f)) !=
          size)
        throw std::runtime_error("Checkpoint I/O failed");
    };
    transfer(&epoch, 4);
    transfer(&opt.t, 4);
    check(epoch >= 0 && epoch < 100000000 && opt.t >= 0 && opt.t < INT_MAX);
    for (size_t i = 0; i < model.params.size(); i++) {
      for (V *v : {&model.params[i]->x, &opt.m[i], &opt.v[i]}) {
        transfer(v->data(), v->size() * 4);
        for (float x : *v)
          check(std::isfinite(x) && (v != &opt.v[i] || x >= 0));
      }
    }
    if (!writing)
      check(std::fgetc(f) == EOF && !std::ferror(f));
  }
  void save(const char *path) {
    std::string tmp = std::string(path) + ".tmp";
    auto f = open_file(tmp.c_str(), "wb");
    check(std::fwrite("NEULM013", 1, 8, f.get()) == 8 &&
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
        std::memcmp(magic, "NEULM013", 8) ||
        std::fread(&c, sizeof(Config), 1, f.get()) != 1)
      throw std::runtime_error("Expected NEULM013 checkpoint");
    c.validate();
    auto s = std::make_unique<Session>(c);
    s->state(f.get(), false);
    return s;
  }
};
struct Row {
  std::array<float, 512> media{};
  Ids ids;
  int start;
};
bool readrow(FILE *f, Row &row, Config c) {
  int header[3];
  auto n = std::fread(header, 1, sizeof(header), f);
  if (n == 0 && std::feof(f))
    return false;
  check(n == sizeof(header));
  int len = header[0];
  row.start = header[1];
  int mask = header[2];
  check(len >= 2 && len <= c.context - 1 && row.start >= 1 && row.start < len &&
        mask >= 0 && mask < 4);
  row.ids.resize(len);
  check(std::fread(row.ids.data(), 4, len, f) == size_t(len));
  for (int id : row.ids)
    check(id >= 0 && id < c.vocab);
  for (int j = 0; j < 2; j++)
    if (mask & (1 << j))
      check(std::fread(row.media.data() + 256 * j, 4, 256, f) == 256);
  for (float x : row.media)
    check(std::isfinite(x) && std::abs(x) < 10000);
  return true;
}
struct Accumulator {
  Session &s;
  std::vector<V> sum;
  int tokens = 0, micro = 0;
  Accumulator(Session &s) : s(s) {
    for (auto a : s.model.params)
      sum.emplace_back(a->x.size());
  }
  void collect(int count) {
    tokens += count;
    micro++;
    for (size_t i = 0; i < sum.size(); i++)
      cpu::axpy(sum[i].data(), s.model.params[i]->g.data(), float(count),
                sum[i].size());
  }
  void flush(float lr) {
    if (!tokens)
      return;
    double ss = 0;
    for (auto &v : sum)
      for (float x : v)
        ss += double(x) * x;
    check(std::isfinite(ss) && s.opt.t < INT_MAX - 1);
    float scale = 1 / std::max(double(tokens), std::sqrt(ss));
    for (size_t j = 0; j < sum.size(); j++) {
      auto p = s.model.params[j];
      for (size_t i = 0; i < sum[j].size(); i++) {
        p->g[i] = sum[j][i] * scale;
        sum[j][i] = 0;
      }
    }
    int step = s.opt.t + 1;
    s.opt.step(lr * std::min({1.f, step / 8.f, std::sqrt(400.f / step)}));
    micro = tokens = 0;
  }
};
void fit(Session &s, const char *path, const char *out, int epochs, int batch,
         int accum, float lr, bool train, FILE *prepared = nullptr) {
  auto c = s.model.c;
  check(epochs >= 1 && epochs < 10000000 - s.epoch && batch > 0 &&
        batch <= 64 && accum >= 1 && accum <= 256 && lr > 0 && lr <= .1f);
  Accumulator grad(s);
  for (int e = 0; e < epochs; e++) {
    File f(nullptr, fclose);
    if (!prepared)
      f = open_file(path, "rb");
    else
      check(!fseek(prepared, 0, SEEK_SET));
    double total = 0;
    size_t tokens = 0, hits = 0;
    std::mt19937 rng(97 + s.epoch);
    // A bounded shuffle buffer keeps training memory independent of corpus
    // length.
    while (true) {
      std::vector<Row> rows;
      for (int i = 0; i < 512; i++) {
        Row row;
        if (!readrow(prepared ? prepared : f.get(), row, c))
          break;
        rows.push_back(std::move(row));
      }
      if (rows.empty())
        break;
      if (train)
        for (int i = int(rows.size()) - 1; i > 0; i--)
          std::swap(rows[i], rows[rng() % (i + 1)]);
      for (int j = 0; j < int(rows.size()); j += batch) {
        int n = std::min(batch, int(rows.size()) - j), len = 0;
        Ids ids, take, labels;
        for (int i = 0; i < n; i++)
          len = std::max(len, int(rows[j + i].ids.size()) - 1);
        check(1LL * n * (len + 2) * (len + 2) * c.heads * c.layers <=
                  64000000 &&
              1LL * n * len * c.vocab <= 16000000);
        auto img = tensor(n, 256), wav = tensor(n, 256);
        for (int i = 0; i < n; i++) {
          auto &r = rows[j + i];
          std::copy_n(r.media.begin(), 256, img->x.begin() + 256 * i);
          std::copy_n(r.media.begin() + 256, 256, wav->x.begin() + 256 * i);
          for (int k = r.start; k < int(r.ids.size()); k++) {
            take.push_back(i * (len + 2) + 2 + k - 1);
            labels.push_back(r.ids[k]);
          }
          ids.insert(ids.end(), r.ids.begin(), r.ids.end() - 1);
          ids.resize((i + 1) * len, 0);
        }
        auto logits = s.model.forward(img, wav, ids, len, take);
        auto loss = cross_entropy(logits, labels);
        for (size_t t = 0; t < labels.size(); t++) {
          auto p = logits->x.begin() + t * c.vocab;
          hits += std::max_element(p, p + c.vocab) - p == labels[t];
        }
        total += double(loss->x[0]) * labels.size();
        tokens += labels.size();
        if (train) {
          backward(loss);
          grad.collect(labels.size());
          if (grad.micro == accum)
            grad.flush(lr);
        }
      }
    }
    check(tokens > 0);
    if (train) {
      grad.flush(lr);
      s.epoch++;
    }
    std::printf(
        "epoch=%d steps=%d tokens=%zu loss=%.6f ppl=%.3f token_acc=%.2f%%\n",
        s.epoch, s.opt.t, tokens, total / tokens, std::exp(total / tokens),
        100. * hits / tokens);
    if (train && (s.epoch % 5 == 0 || e == epochs - 1))
      s.save(out);
  }
}
void parity(Decoder &m) {
  auto img = tensor(1, 256), wav = tensor(1, 256);
  for (int i = 0; i < 256; i++) {
    img->x[i] = std::sin(i);
    wav->x[i] = std::cos(i);
  }
  Stream stream(m);
  stream.reset(img, wav);
  Ids ids, take;
  V result;
  int length = m.c.context - 2;
  for (int i = 0; i < length; i++) {
    ids.push_back(i % m.c.vocab);
    take.push_back(i + 2);
    auto y = stream.token(ids.back());
    result.insert(result.end(), y->x.begin(), y->x.end());
  }
  auto ref = m.forward(img, wav, ids, length, take);
  float error = 0;
  for (size_t i = 0; i < result.size(); i++) {
    float delta = std::abs(result[i] - ref->x[i]);
    check(std::isfinite(delta));
    error = std::max(error, delta);
  }
  std::printf("cache check length=%d max_error=%.8g\n", length + 2, error);
  check(error < .002f);
}
void serve(Decoder &m) {
  Stream stream(m);
  char line[65536];
  bool active = false;
  while (std::fgets(line, sizeof(line), stdin)) {
    char *p = line;
    auto read = [&]() {
      char *end;
      float x = std::strtof(p, &end);
      check(end != p && std::isfinite(x));
      p = end;
      return x;
    };
    if (*p == '!') {
      p++;
      auto img = tensor(1, 256), wav = tensor(1, 256);
      for (auto x : {img, wav})
        for (auto &v : x->x)
          v = read();
      stream.reset(img, wav);
      active = true;
    }
    check(active);
    T z;
    while (true) {
      char *end;
      long id = std::strtol(p, &end, 10);
      if (end == p)
        break;
      check(id >= 0 && id < m.c.vocab);
      p = end;
      z = stream.token(int(id));
    }
    check(bool(z));
    std::string reply;
    for (float x : z->x) {
      check(std::isfinite(x));
      reply += std::to_string(x);
      reply += ' ';
    }
    std::puts(reply.c_str());
  }
}
int run(int argc, char **argv) {
  static_assert(sizeof(Config) == 20 && sizeof(int) == 4 && sizeof(float) == 4);
  check(argc >= 3);
  std::string cmd = argv[1];
  bool create = cmd == "omni-new";
  std::unique_ptr<Session> s;
  if (create) {
    check(argc == 8);
    Config c{number(argv[3]), number(argv[4]), number(argv[5]), number(argv[6]),
             number(argv[7])};
    c.validate();
    s = std::make_unique<Session>(c);
    s->save(argv[2]);
  } else
    s = Session::load(argv[2]);
  if (cmd == "omni-serve") {
    serve(s->model);
    return 0;
  }
  auto c = s->model.c;
  size_t count = 0;
  for (auto p : s->model.params)
    count += p->x.size();
  std::printf("NEULM013 params=%zu vocab=%d width=%d layers=%d heads=%d "
              "context=%d epochs=%d steps=%d\n",
              count, c.vocab, c.d, c.layers, c.heads, c.context, s->epoch,
              s->opt.t);
  if (cmd == "omni-check")
    parity(s->model);
  else if (cmd == "omni-fit" || cmd == "omni-eval") {
    check(argc == 8);
    fit(*s, argv[3], argv[2], number(argv[4]), number(argv[5]), number(argv[6]),
        std::strtof(argv[7], nullptr), cmd == "omni-fit");
  } else
    check(create || cmd == "omni-info");
  return 0;
}
} // namespace omni
