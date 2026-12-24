#pragma once
#include "layers.hpp"
#include <array>
#include <chrono>
#include <numeric>
struct Row {
  int label;
  std::array<int, 24> ids;
  std::array<float, 512> features;
};
using Rows = std::vector<Row>;
Rows read_rows(const char *path) {
  auto f = open_file(path, "rb");
  Rows rows;
  char buf[32768];
  while (std::fgets(buf, sizeof(buf), f.get())) {
    Row r{};
    char *p = buf;
    auto invalid = [&]() {
      throw std::runtime_error("Invalid .n2 row " +
                               std::to_string(rows.size() + 1));
    };
    if (!std::strchr(buf, '\n') && !std::feof(f.get()))
      invalid();
    auto next = [&]() {
      if (p != buf && *p != ' ' && *p != '\t')
        invalid();
      char *end;
      float v = std::strtof(p, &end);
      if (!std::isfinite(v) || p == end)
        invalid();
      p = end;
      return v;
    };
    auto integer = [&](int limit) {
      float v = next();
      if (v < 0 || v > limit || v != std::floor(v))
        invalid();
      return int(v);
    };
    r.label = integer(4095);
    bool padding = false;
    for (auto &id : r.ids) {
      id = integer(256);
      if (!id)
        padding = true;
      else if (padding)
        invalid();
    }
    for (float &x : r.features) {
      x = next();
      if (std::abs(x) > 1000)
        invalid();
    }
    if (p[std::strspn(p, " \r\t\n")])
      invalid();
    rows.push_back(r);
  }
  if (rows.empty() || std::ferror(f.get()))
    throw std::runtime_error("No usable data");
  return rows;
}
struct Batch {
  int n, len = 1;
  std::vector<int> labels, ids, lengths, first, positions;
  T image, sound;
  Batch(const Rows &rows, const std::vector<int> &order, int start, int count,
        int mask)
      : n(count), image(tensor({n, 1, 16, 16})), sound(tensor({n, 1, 16, 16})) {
    for (int i = 0; i < n; i++) {
      const auto &r = rows[order[start + i]];
      labels.push_back(r.label);
      int l = 1;
      if (mask != 1)
        for (int id : r.ids)
          l += id != 0;
      len = std::max(len, l);
      lengths.push_back(l);
      if (mask != 2)
        std::copy_n(r.features.begin(), 256, image->x.begin() + 256 * i);
      if (mask != 3)
        std::copy_n(r.features.begin() + 256, 256, sound->x.begin() + 256 * i);
    }
    for (int i = 0; i < n; i++) {
      first.push_back(i * len);
      auto &r = rows[order[start + i]];
      for (int j = 0; j < len; j++) {
        ids.push_back(!j ? 257 : j < lengths[i] ? r.ids[j - 1] : 0);
        positions.push_back(j);
      }
    }
  }
};
struct Multi : Model {
  T weights(Shape shape, float limit) {
    auto a = tensor(shape);
    for (float &x : a->x)
      x = std::uniform_real_distribution<float>(-limit, limit)(rng);
    params.push_back(a);
    return a;
  }
  T words = weights({258, 16}, .25f), pos = weights({25, 16}, .13f);
  Block language{*this, 16, 2};
  T visual = weights({4, 1, 3, 3}, .3f), acoustic = weights({4, 1, 3, 3}, .3f);
  Linear vision = linear(196, 16), audio = linear(196, 16);
  Block fusion{*this, 16, 2};
  Linear hidden = linear(48, 32), head;
  explicit Multi(int classes) : head(linear(32, classes)) {}
  T forward(const Batch &b) {
    auto tokens = add(embedding(words, b.ids), embedding(pos, b.positions));
    auto text = embedding(language(tokens, b.len, b.lengths), b.first);
    auto encode = [&](T x, T kernel, Linear layer) {
      auto maps = activate(conv2d(x, kernel));
      return layer(reshape(pool2d(maps), {b.n, 196}));
    };
    auto img = encode(b.image, visual, vision),
         snd = encode(b.sound, acoustic, audio);
    auto seq = reshape(concat({text, img, snd}), {3 * b.n, 16});
    auto combined = fusion(seq, 3, std::vector<int>(b.n, 3));
    return head(activate(hidden(reshape(combined, {b.n, 48}))));
  }
};
struct Session {
  int classes, epoch = 0;
  Multi model;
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
    check(std::fwrite("NEULON02", 1, 8, f.get()) == 8 &&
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
        std::memcmp(magic, "NEULON02", 8) ||
        std::fread(&c, 4, 1, f.get()) != 1 || c < 2 || c > 4096)
      throw std::runtime_error("Expected NEULON02 checkpoint");
    auto s = std::make_unique<Session>(c);
    s->state(f.get(), false);
    return s;
  }
  void fit(const Rows &rows, int epochs, int batch, const char *path) {
    check(epochs > 0 && epochs < 100000000 - epoch && batch > 0 &&
          batch <= 512);
    for (auto &r : rows)
      check(r.label < classes);
    std::vector<int> order(rows.size());
    for (int e = 0; e < epochs; e++) {
      std::iota(order.begin(), order.end(), 0);
      std::mt19937 rng(97 + epoch);
      for (int i = int(order.size()) - 1; i > 0; i--)
        std::swap(order[i], order[rng() % (i + 1)]);
      double total = 0;
      for (int i = 0; i < int(rows.size()); i += batch) {
        Batch b(rows, order, i, std::min(batch, int(rows.size()) - i), 0);
        auto loss = cross_entropy(model.forward(b), b.labels);
        total += loss->x[0] * b.n;
        backward(loss);
        double ss = 0;
        for (auto p : model.params)
          for (float x : p->g)
            ss += double(x) * x;
        check(std::isfinite(ss) && opt.t < INT_MAX - 1);
        if (ss > 1)
          for (auto p : model.params)
            for (float &x : p->g)
              x *= float(1 / std::sqrt(ss));
        opt.step(.002f);
      }
      epoch++;
      std::printf("epoch %d steps %d loss %.7f\n", epoch, opt.t,
                  total / rows.size());
      if (epoch % 5 == 0 || e + 1 == epochs)
        save(path);
    }
  }
  void eval(const Rows &rows, bool predict) {
    std::vector<int> order(rows.size());
    std::iota(order.begin(), order.end(), 0);
    const char *names[] = {"all", "no text", "no image", "no audio"};
    for (int mask = 0; mask < (predict ? 1 : 4); mask++) {
      int hits = 0;
      for (int i = 0; i < int(rows.size()); i += 32) {
        Batch b(rows, order, i, std::min(32, int(rows.size()) - i), mask);
        auto y = model.forward(b);
        for (int j = 0; j < b.n; j++) {
          auto p = y->x.begin() + classes * j;
          int id = int(std::max_element(p, p + classes) - p);
          if (predict) {
            double sum = 0;
            for (int k = 0; k < classes; k++)
              sum += std::exp(p[k] - p[id]);
            check(std::isfinite(sum));
            std::printf("%d\t%.6f\n", id, 1 / sum);
          } else {
            check(b.labels[j] < classes);
            hits += id == b.labels[j];
          }
        }
      }
      if (!predict)
        std::printf("%s %d/%zu\n", names[mask], hits, rows.size());
    }
  }
};
