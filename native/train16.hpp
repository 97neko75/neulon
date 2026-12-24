#pragma once
// Variable-length multimodal training. Included after training.hpp.
namespace av16 {
struct Sample {
  Media media;
  Ids ids, take, labels;
};
struct Pack {
  File file;
  std::vector<int64_t> offsets;
  static int64_t tell(FILE *f) {
#ifdef _WIN32
    return _ftelli64(f);
#else
    return ftello(f);
#endif
  }
  static int seek(FILE *f, int64_t offset) {
#ifdef _WIN32
    return _fseeki64(f, offset, SEEK_SET);
#else
    return fseeko(f, offset, SEEK_SET);
#endif
  }
  Pack()
#ifdef _WIN32
      : file(nullptr, fclose) {
    wchar_t dir[MAX_PATH + 1]{}, path[MAX_PATH + 1]{};
    DWORD n = GetTempPathW(MAX_PATH, dir);
    need(n && n < MAX_PATH && GetTempFileNameW(dir, L"n16", 0, path),
         "Cannot create temporary file");
    file.reset(_wfopen(path, L"w+bD"));
    if (!file) DeleteFileW(path);
#else
      : file(std::tmpfile(), fclose) {
#endif
    need(bool(file), "Cannot open temporary file");
  }
  void put(const void *p, size_t n, size_t size) {
    if (n) need(fwrite(p, size, n, file.get()) == n, "Temporary write failed");
  }
  void get(void *p, size_t n, size_t size) {
    if (n) need(fread(p, size, n, file.get()) == n, "Temporary read failed");
  }
  void write(const Sample &s) {
    int64_t offset = tell(file.get());
    need(offset >= 0 && offsets.size() < 10000000, "Training pack too large");
    offsets.push_back(offset);
    int h[] = {s.media.cols, s.media.rows, s.media.audios(),
               int(s.ids.size()), int(s.take.size())};
    put(h, 5, 4);
    put(s.media.image.data(), s.media.image.size(), 4);
    put(s.media.audio.data(), s.media.audio.size(), 4);
    put(s.ids.data(), s.ids.size(), 4);
    put(s.take.data(), s.take.size(), 4);
    put(s.labels.data(), s.labels.size(), 4);
  }
  Sample read(size_t index, Config c) {
    need(index < offsets.size() && !seek(file.get(), offsets[index]),
         "Temporary seek failed");
    int h[5];
    get(h, 5, 4);
    need(h[0] >= 0 && h[0] <= image_side / patch && h[1] >= 0 &&
         h[1] <= image_side / patch && h[2] >= 0 && h[2] <= max_audio_tokens &&
         h[3] > 0 && h[3] <= c.context && h[4] > 0 && h[4] <= h[3],
         "Invalid temporary sample");
    Sample s;
    s.media.cols = h[0]; s.media.rows = h[1];
    s.media.image.resize(size_t(s.media.images()) * image_dim);
    s.media.audio.resize(size_t(h[2]) * audio_dim);
    s.media.validate();
    need(s.media.prefix() + h[3] <= c.context, "Invalid sample context");
    s.ids.resize(h[3]); s.take.resize(h[4]); s.labels.resize(h[4]);
    get(s.media.image.data(), s.media.image.size(), 4);
    get(s.media.audio.data(), s.media.audio.size(), 4);
    get(s.ids.data(), s.ids.size(), 4);
    get(s.take.data(), s.take.size(), 4);
    get(s.labels.data(), s.labels.size(), 4);
    return s;
  }
};
inline void prepare(Pack &pack, const string &src, const adapter::Tokens &tok,
                    Config c) {
  adapter::records(src, [&](adapter::Record &r) {
    Media m = media(r.bmp, r.wav);
    int limit = c.context - m.prefix();
    need(limit >= 4, "Media exceeds context; resize image or shorten audio");
    Ids ids{0}, targets{0};
    auto push = [&](int id, bool target) {
      ids.push_back(id); targets.push_back(target ? 1 : 0);
    };
    auto append = [&](const string &text, bool target) {
      for (int id : tok.encode(text)) push(id, target);
    };
    if (r.fields.size() == 1) {
      append(r.fields[0], true);
      push(1, true);
    } else {
      for (size_t i = 0; i < r.fields.size(); i += 2) {
        push(2, false); append(r.fields[i], false); push(3, false);
        append(r.fields[i + 1], true); push(1, true);
      }
    }
    // Each target occurs once. Later windows retain some preceding context.
    int start = 1;
    while (start < int(ids.size())) {
      int left = start == 1 ? 0 : std::max(0, start - limit / 2);
      int end = std::min(int(ids.size()), left + limit + 1);
      Sample s;
      for (int t = start; t < end; ++t)
        if (targets[t]) {
          s.take.push_back(m.prefix() + t - left - 1);
          s.labels.push_back(ids[t]);
        }
      if (!s.labels.empty()) {
        s.media = m;
        s.ids.assign(ids.begin() + left, ids.begin() + end - 1);
        pack.write(s);
      }
      start = end;
    }
  });
  need(!pack.offsets.empty() && !fflush(pack.file.get()), "Empty training data");
}
inline void train(const string &mode, const string &src, const string &dir,
                  const string &profile, int epochs, int batch, int accum,
                  float lr) {
  bool fresh = mode == "train", update = mode != "eval";
  need(fresh || mode == "resume" || !update, "Use train, resume or eval");
  need(!dir.empty() && epochs >= 1 && epochs < 10000000 && batch >= 1 &&
       batch <= 64 && accum >= 1 && accum <= 256 && lr > 0 && lr <= .1f,
       "Invalid training settings");
  string model = util::join(dir, "model.bin"), cfg = util::join(dir, "config.json");
  adapter::Tokens tok;
  std::unique_ptr<Session> session;
  if (fresh) {
    need(!util::fs::exists(util::u8(model)) && !util::fs::exists(util::u8(cfg)) &&
         !util::fs::exists(util::u8(util::join(dir, "links.json"))),
         "Choose a new directory or resume");
    std::map<unsigned, int> freq;
    std::vector<unsigned> seen;
    adapter::records(src, [&](adapter::Record &r) {
      for (auto &s : r.fields)
        for (size_t i = 0; i < s.size();) {
          unsigned c = util::next(s, i);
          if (c > 127 && freq[c]++ == 0) seen.push_back(c);
        }
    });
    std::stable_sort(seen.begin(), seen.end(), [&](unsigned a, unsigned b) {
      return freq[a] > freq[b];
    });
    for (unsigned c : seen) {
      if (tok.parts.size() >= 2048) break;
      tok.append(util::symbol(c));
    }
    int n = int(tok.parts.size());
    std::map<string, Config> profiles = {
      {"av16-micro", {n, 32, 2, 4, 256}},
      {"av16-small", {n, 64, 3, 4, 512}},
      {"av16-1m", {n, 96, 5, 8, 512}},
      {"av16-3m", {n, 160, 6, 8, 512}}
    };
    need(profiles.count(profile), "Unknown av16 profile");
    session = std::make_unique<Session>(profiles.at(profile));
  } else {
    adapter::ModelData existing(dir);
    need(bool(existing.av), "Expected NEULM016");
    session = std::move(existing.av);
    tok = std::move(existing.tok);
  }
  auto c = session->model.c;
  Pack pack;
  prepare(pack, src, tok, c);
  if (fresh) {
    util::fs::create_directories(util::u8(dir));
    string json = "{\"chars\":[";
    for (size_t i = 260; i < tok.parts.size(); i++) {
      if (i != 260) json += ',';
      json += util::quote(tok.parts[i]);
    }
    json += "],\"width\":" + std::to_string(c.d) +
            ",\"layers\":" + std::to_string(c.layers) +
            ",\"heads\":" + std::to_string(c.heads) +
            ",\"context\":" + std::to_string(c.context) + "}";
    auto f = open_file(cfg.c_str(), "wb");
    need(fwrite(json.data(), 1, json.size(), f.get()) == json.size() &&
         fflush(f.get()) == 0, "Config write failed");
    session->save(model.c_str());
  }
  printf("NEULM016 sequences=%zu context=%d vocab=%d batch=%d accumulation=%d\n",
         pack.offsets.size(), c.context, c.vocab, batch, accum);
  std::vector<size_t> order(pack.offsets.size());
  std::iota(order.begin(), order.end(), 0);
  std::vector<V> sums;
  if (update)
    for (auto p : session->model.params) sums.emplace_back(p->x.size(), 0.f);
  for (int epoch = 0; epoch < (update ? epochs : 1); epoch++) {
    if (update) {
      std::iota(order.begin(), order.end(), 0);
      std::mt19937 rng(97 + session->epoch);
      std::shuffle(order.begin(), order.end(), rng);
    }
    double total = 0;
    size_t tokens = 0, correct = 0, pending_tokens = 0;
    int pending = 0;
    auto step = [&] {
      if (!pending) return;
      double norm = 0;
      for (auto &v : sums)
        for (float g : v) { double z = g / double(pending_tokens); norm += z * z; }
      need(std::isfinite(norm), "Nonfinite gradient");
      float scale = float(1. / (pending_tokens * std::max(1., std::sqrt(norm))));
      for (size_t i = 0; i < sums.size(); i++) {
        auto &g = session->model.params[i]->g;
        for (size_t j = 0; j < g.size(); j++) { g[j] = sums[i][j] * scale; sums[i][j] = 0; }
      }
      session->opt.step(lr);
      pending = 0; pending_tokens = 0;
    };
    for (size_t index : order) {
      auto s = pack.read(index, c);
      if (update)
        for (auto p : session->model.params) std::fill(p->g.begin(), p->g.end(), 0.f);
      auto logits = session->model.forward(s.media, s.ids, s.take);
      auto loss = cross_entropy(logits, s.labels);
      total += loss->x[0] * s.labels.size();
      tokens += s.labels.size();
      for (int i = 0; i < logits->n; i++) {
        auto p = logits->x.begin() + i * logits->d;
        correct += int(std::max_element(p, p + logits->d) - p) == s.labels[i];
      }
      if (update) {
        backward(loss);
        for (size_t i = 0; i < sums.size(); i++) {
          auto &g = session->model.params[i]->g;
          for (size_t j = 0; j < g.size(); j++) sums[i][j] += g[j] * s.labels.size();
        }
        pending_tokens += s.labels.size();
        if (++pending >= batch * accum) step();
      }
    }
    if (update) { step(); ++session->epoch; session->save(model.c_str()); }
    double mean = total / tokens;
    printf("%s=%d steps=%d tokens=%zu loss=%.6f ppl=%.3f token_acc=%.2f%%\n",
           update ? "epoch" : "eval", session->epoch, session->opt.t, tokens,
           mean, std::exp(std::min(80., mean)), 100. * correct / tokens);
    fflush(stdout);
  }
}
} // namespace av16
