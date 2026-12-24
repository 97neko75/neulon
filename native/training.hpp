#pragma once
#include "decoder.hpp"
namespace adapter {
struct Record {
  std::vector<string> fields;
  string bmp, wav;
};
template <class F> void records(const string &path, F fn) {
  auto f = open_file(path.c_str(), "rb");
  string ext = u8(path).extension().string();
  for (char &c : ext)
    if (c >= 'A' && c <= 'Z')
      c += 32;
  string dir = util::path(u8(path).parent_path());
  int line = 0;
  string buf;
  for (;;) {
    buf.clear();
    int ch;
    while ((ch = fgetc(f.get())) != EOF && ch != '\n') {
      need(buf.size() < 4 * 1024 * 1024, "Line exceeds 4 MiB");
      buf += char(ch);
    }
    if (buf.empty() && ch == EOF)
      break;
    line++;
    try {
      if (line == 1 && buf.starts_with("\xef\xbb\xbf"))
        buf.erase(0, 3);
      if (buf.find_first_not_of(" \r\t") == string::npos)
        continue;
      Record r;
      if (ext == ".jsonl") {
        auto j = Parser{buf}.parse();
        if (j.obj.count("text"))
          r.fields.push_back(j.get("text"));
        else if (j.obj.count("turns")) {
          for (auto &t : j.at("turns").list)
            r.fields.push_back(t.str());
          need(r.fields.size() >= 2 && r.fields.size() % 2 == 0,
               "Expected alternating user and assistant turns");
        } else
          r.fields = {j.get("prompt"), j.get("answer")};
        if (!j.get("image").empty())
          r.bmp = join(dir, j.get("image"));
        if (!j.get("audio").empty())
          r.wav = join(dir, j.get("audio"));
      } else if (ext == ".tsv") {
        size_t p = 0;
        for (;;) {
          auto q = buf.find('\t', p);
          r.fields.push_back(buf.substr(p, q - p));
          if (q == string::npos)
            break;
          p = q + 1;
        }
      } else
        r.fields = {buf};
      need(!r.fields.empty() &&
               (r.fields.size() == 1 || r.fields.size() % 2 == 0),
           "Invalid turns");
      for (size_t j = 0; j < r.fields.size(); j++) {
        auto &v = r.fields[j];
        v = normalize(v, r.fields.size() > 1 && j % 2 == 0);
        need(!v.empty(), "Empty field");
      }
      fn(r);
    } catch (const std::exception &e) {
      throw std::runtime_error(path + " line " + std::to_string(line) + ": " +
                               e.what());
    }
  }
  need(!ferror(f.get()), "Error reading data");
}
inline void train(string mode, string src, string dir, string profile,
                  int epochs, int batch, int accum, float lr) {
  bool fresh = mode == "train";
  need(fresh || mode == "eval" || mode == "resume",
       "Use train, resume or eval");
  need(!dir.empty() && epochs >= 1 && epochs < 10000000 && batch >= 1 &&
           batch <= 64 && accum >= 1 && accum <= 256 && lr > 0 && lr <= .1f,
       "Invalid training settings");
  string model = join(dir, "model.bin"), cfg = join(dir, "config.json");
  Tokens tok;
  std::unique_ptr<omni::Session> sess;
  if (fresh) {
    need(!fs::exists(u8(model)) && !fs::exists(u8(cfg)) &&
             !fs::exists(u8(join(dir, "links.json"))),
         "Choose a new directory or resume");
    std::map<unsigned, int> freq;
    std::vector<unsigned> seen;
    records(src, [&](Record &r) {
      for (auto &text : r.fields)
        for (size_t i = 0; i < text.size();) {
          auto x = next(text, i);
          if (x > 127 && freq[x]++ == 0)
            seen.push_back(x);
        }
    });
    std::stable_sort(seen.begin(), seen.end(),
                     [&](unsigned a, unsigned b) { return freq[a] > freq[b]; });
    for (auto x : seen) {
      if (tok.parts.size() >= 2048)
        break;
      tok.append(symbol(x));
    }
    int n = tok.parts.size();
    std::map<string, omni::Config> presets = {{"micro", {n, 32, 2, 4, 128}},
                                              {"small", {n, 64, 3, 4, 256}},
                                              {"1m", {n, 128, 5, 8, 512}},
                                              {"3m", {n, 192, 6, 8, 512}}};
    need(presets.count(profile), "Profile must be micro, small, 1m or 3m");
    sess = std::make_unique<omni::Session>(presets.at(profile));
  } else {
    ModelData obj(dir);
    sess = std::move(obj.s);
    tok = std::move(obj.tok);
  }
  auto c = sess->model.c;
#ifdef _WIN32
  wchar_t tmpdir[MAX_PATH + 1]{}, temp[MAX_PATH + 1]{};
  DWORD nch = GetTempPathW(MAX_PATH, tmpdir);
  need(nch > 0 && nch < MAX_PATH && GetTempFileNameW(tmpdir, L"nln", 0, temp),
       "Windows temp folder unavailable");
  File packed(_wfopen(temp, L"w+bD"), fclose);
  if (!packed)
    DeleteFileW(temp);
#else
  File packed(std::tmpfile(), fclose);
#endif
  need(bool(packed), "Cannot create temporary training file");
  size_t count = 0;
  records(src, [&](Record &r) {
    int mask = (!r.bmp.empty()) + 2 * (!r.wav.empty());
    auto img = picture(r.bmp), snd = audio(r.wav);
    Ids ids{0};
    auto write = [&](const void *p, size_t n) {
      need(fwrite(p, 4, n, packed.get()) == n, "Temporary file write failed");
    };
    auto emit = [&](int start) {
      while (start < int(ids.size())) {
        int left = start < c.context - 1 ? 0 : start - c.context / 2,
            end = std::min(int(ids.size()), left + c.context - 1);
        int header[] = {end - left, start - left, mask};
        write(header, 3);
        write(ids.data() + left, end - left);
        if (mask & 1)
          write(img.data(), 256);
        if (mask & 2)
          write(snd.data(), 256);
        count++;
        start = end;
      }
    };
    auto append = [&](const string &text) {
      auto v = tok.encode(text);
      ids.insert(ids.end(), v.begin(), v.end());
    };
    if (r.fields.size() == 1) {
      append(r.fields[0]);
      ids.push_back(1);
      emit(1);
    } else
      for (size_t i = 0; i < r.fields.size(); i += 2) {
        ids.push_back(2);
        append(r.fields[i]);
        ids.push_back(3);
        int start = ids.size();
        append(r.fields[i + 1]);
        ids.push_back(1);
        emit(start);
      }
  });
  need(count && fflush(packed.get()) == 0, "Empty or unwritable training data");
  if (fresh) {
    fs::create_directories(u8(dir));
    string data = "{\"chars\":[";
    for (size_t i = 260; i < tok.parts.size(); i++) {
      if (i != 260)
        data += ',';
      data += quote(tok.parts[i]);
    }
    data += "],\"width\":" + std::to_string(c.d) +
            ",\"layers\":" + std::to_string(c.layers) +
            ",\"heads\":" + std::to_string(c.heads) +
            ",\"context\":" + std::to_string(c.context) + "}";
    auto f = open_file(cfg.c_str(), "wb");
    need(fwrite(data.data(), 1, data.size(), f.get()) == data.size() &&
             fflush(f.get()) == 0,
         "Failed to save config");
    sess->save(model.c_str());
  }
  printf("sequences=%zu context=%d vocab=%d batch=%d accumulation=%d\n", count,
         c.context, c.vocab, batch, accum);
  omni::fit(*sess, nullptr, model.c_str(), mode == "eval" ? 1 : epochs, batch,
            accum, lr, mode != "eval", packed.get());
}
} // namespace adapter
