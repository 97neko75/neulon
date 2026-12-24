#pragma once
namespace lm {
constexpr int D = 48, L = 64, H = 4;
using IDs = std::vector<int>;
struct Decoder : Model {
  T table(int n) {
    auto a = tensor(n, D);
    for (auto &x : a->x)
      x = std::uniform_real_distribution<float>(-.16f, .16f)(rng);
    params.push_back(a);
    return a;
  }
  T words, pos;
  Block first, second;
  Linear output;
  explicit Decoder(int vocab)
      : words(table(vocab)), pos(table(L)), first(*this, D, H),
        second(*this, D, H), output(linear(D, vocab)) {}
  T forward(const IDs &ids, int len, const IDs &take) {
    IDs positions;
    for (int i = 0; i < int(ids.size()); i++)
      positions.push_back(i % len);
    auto x = add(embedding(words, ids), embedding(pos, positions));
    IDs lengths(ids.size() / len, len);
    return output(norm(embedding(
        second(first(x, len, lengths, true), len, lengths, true), take)));
  }
};
// Incremental inference keeps projected keys and values for both layers.
struct Cache {
  V keys, values;
  T step(Block &block, T x) {
    auto a = norm(x);
    auto q = block.q(a), k = block.k(a), v = block.v(a);
    keys.insert(keys.end(), k->x.begin(), k->x.end());
    values.insert(values.end(), v->x.begin(), v->x.end());
    int n = keys.size() / D;
    constexpr int h = D / H;
    auto mix = tensor(1, D);
    for (int off = 0; off < D; off += h) {
      V scores(n);
      float m = -INFINITY, s = 0;
      for (int j = 0; j < n; j++) {
        for (int r = off; r < off + h; r++)
          scores[j] += q->x[r] * keys[j * D + r];
        scores[j] *= 1 / std::sqrt(float(h));
        m = std::max(m, scores[j]);
      }
      for (auto &z : scores)
        s += (z = std::exp(z - m));
      for (int j = 0; j < n; j++)
        for (int r = off; r < off + h; r++)
          mix->x[r] += scores[j] / s * values[j * D + r];
    }
    auto res = add(x, block.proj(mix));
    return add(res, block.down(activate(block.up(norm(res)))));
  }
};
struct Stream {
  Cache a, b;
  int used = 0;
  T push(Decoder &m, int id) {
    check(used < L);
    auto x = add(embedding(m.words, {id}), embedding(m.pos, {used++}));
    return m.output(norm(b.step(m.second, a.step(m.first, x))));
  }
};
struct Session {
  int classes, epoch = 0;
  Decoder model;
  Adam opt;
  explicit Session(int c) : classes(c), model(c), opt(model) {}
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
    check(std::fwrite("NEULM003", 1, 8, f.get()) == 8 &&
          std::fwrite(&classes, 4, 1, f.get()) == 1);
    state(f.get(), true);
    check(std::fclose(f.release()) == 0);
#ifdef _WIN32
    if (!MoveFileExA(tmp.c_str(), path,
                     MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
      throw std::runtime_error("Checkpoint rename failed");
#else
    check(std::rename(tmp.c_str(), path) == 0);
#endif
  }
  static std::unique_ptr<Session> load(const char *path) {
    auto f = open_file(path, "rb");
    char magic[8];
    int c = 0;
    if (std::fread(magic, 1, 8, f.get()) != 8 ||
        std::memcmp(magic, "NEULM003", 8) ||
        std::fread(&c, 4, 1, f.get()) != 1 || c < 260 || c > 4096)
      throw std::runtime_error("Expected NEULM003 checkpoint");
    auto s = std::make_unique<Session>(c);
    s->state(f.get(), false);
    return s;
  }
};
struct Example {
  int start;
  IDs tokens;
};
int run(int argc, char **argv) {
  check(argc >= 3);
  std::string cmd = argv[1];
  if (cmd == "lm-serve" || cmd == "lm-check") {
    auto s = Session::load(argv[2]);
    Stream stream;
    if (cmd == "lm-check") {
      IDs ids;
      float error = 0;
      for (int i = 0; i < L; i++) {
        ids.push_back((i * 17) % s->classes);
        auto x = stream.push(s->model, ids.back());
        auto y = s->model.forward(ids, i + 1, {i});
        for (int j = 0; j < s->classes; j++) {
          float e = std::abs(x->x[j] - y->x[j]);
          check(std::isfinite(e));
          error = std::max(error, e);
        }
      }
      check(error < .001f);
      std::printf("KV max error %.8g\n", error);
      return 0;
    }
    char line[1024];
    while (std::fgets(line, sizeof(line), stdin)) {
      if (line[0] == '!')
        stream = Stream{};
      char *p = line + (line[0] == '!');
      T result;
      while (true) {
        char *end;
        long id = std::strtol(p, &end, 10);
        if (end == p)
          break;
        check(id >= 0 && id < s->classes);
        result = stream.push(s->model, int(id));
        p = end;
      }
      check(bool(result));
      std::string reply;
      for (float x : result->x) {
        check(std::isfinite(x));
        reply += std::to_string(x);
        reply += ' ';
      }
      std::puts(reply.c_str());
    }
    return 0;
  }
  check(argc == 7 && (cmd == "lm-fit" || cmd == "lm-eval"));
  auto f = open_file(argv[2], "rb");
  int vocab;
  check(std::fscanf(f.get(), "%d", &vocab) == 1 && vocab >= 260 &&
        vocab <= 4096);
  std::vector<Example> rows;
  int len, start;
  while (true) {
    int rc = std::fscanf(f.get(), "%d%d", &len, &start);
    if (rc == EOF)
      break;
    check(rc == 2 && len >= 2 && len <= L + 1 && start >= 1 && start < len);
    Example r{start, IDs(len)};
    for (int &id : r.tokens)
      check(std::fscanf(f.get(), "%d", &id) == 1 && id >= 0 && id < vocab);
    rows.push_back(std::move(r));
  }
  check(!rows.empty() && !std::ferror(f.get()));
  int epochs = number(argv[3]), batch = number(argv[4]);
  bool train = cmd == "lm-fit";
  auto s = std::strcmp(argv[5], "-") ? Session::load(argv[5])
                                     : std::make_unique<Session>(vocab);
  check(s->classes == vocab && epochs > 0 && epochs < 10000000 - s->epoch &&
        batch >= 1 && batch <= 64);
  size_t count = 0;
  for (auto p : s->model.params)
    count += p->x.size();
  std::printf("params=%zu vocab=%d examples=%zu context=%d\n", count, vocab,
              rows.size(), L);
  IDs order(rows.size());
  for (int e = 0; e < epochs; e++) {
    std::iota(order.begin(), order.end(), 0);
    std::mt19937 rng(97 + s->epoch);
    if (train)
      for (int j = int(order.size()) - 1; j > 0; j--)
        std::swap(order[j], order[rng() % (j + 1)]);
    double total = 0;
    size_t tokens = 0, correct = 0;
    for (int i = 0; i < int(order.size()); i += batch) {
      int stop = std::min(int(order.size()), i + batch), width = 0;
      for (int j = i; j < stop; j++)
        width = std::max(width, int(rows[order[j]].tokens.size()) - 1);
      IDs ids, take, labels;
      for (int j = i; j < stop; j++) {
        auto &r = rows[order[j]];
        int offset = ids.size();
        for (int k = r.start; k < int(r.tokens.size()); k++) {
          take.push_back(offset + k - 1);
          labels.push_back(r.tokens[k]);
        }
        ids.insert(ids.end(), r.tokens.begin(), r.tokens.end() - 1);
        ids.resize(offset + width, 0);
      }
      auto logits = s->model.forward(ids, width, take);
      auto loss = cross_entropy(logits, labels);
      for (size_t j = 0; j < labels.size(); j++) {
        auto p = logits->x.begin() + j * vocab;
        correct += std::max_element(p, p + vocab) - p == labels[j];
      }
      tokens += labels.size();
      total += loss->x[0] * labels.size();
      if (train) {
        backward(loss);
        double ss = 0;
        for (auto p : s->model.params)
          for (float g : p->g)
            ss += double(g) * g;
        check(std::isfinite(ss) && s->opt.t < INT_MAX - 1);
        float scale = 1 / std::sqrt(std::max(ss, 1.));
        for (auto p : s->model.params)
          for (float &g : p->g)
            g *= scale;
        int step = s->opt.t + 1;
        s->opt.step(.003f *
                    std::min({1.f, step / 8.f, std::sqrt(300.f / step)}));
      }
    }
    if (train)
      s->epoch++;
    std::printf(
        "epoch=%d step=%d tokens=%zu loss=%.6f ppl=%.4f accuracy=%.2f%%\n",
        s->epoch, s->opt.t, tokens, total / tokens, std::exp(total / tokens),
        100. * correct / tokens);
    if (train && (s->epoch % 5 == 0 || e + 1 == epochs))
      s->save(argv[6]);
  }
  return 0;
}
} // namespace lm
