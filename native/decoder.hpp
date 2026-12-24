#pragma once
#include "../sdk/neulon.h"
#include "media.hpp"
#include "omni16.hpp"
#include <numeric>
#include <set>
namespace adapter {
using Ids = omni::Ids;
inline string normalize(const string &s, bool ask) {
  string out;
  bool ascii = true;
  for (size_t i = 0; i < s.size();) {
    unsigned x = next(s, i);
    if (x >= 0xff01 && x <= 0xff5e)
      x -= 0xfee0;
    if (x == 0x3000)
      x = 32;
    ascii &= x < 128;
    out += symbol(x);
  }
  auto first = out.find_first_not_of(" \r\n\t");
  if (first == string::npos)
    return "";
  out = out.substr(first, out.find_last_not_of(" \r\n\t") - first + 1);
  if (ask && ascii) {
    string key;
    for (char &c : out) {
      if (c >= 'A' && c <= 'Z')
        c += 32;
      if (!strchr(" !?0123456789-", c))
        key += c;
    }
    static const std::map<string, string> aliases = {
        {"nihao", "你好"},         {"nihaoma", "你好吗"},
        {"zaoshanghao", "早上好"}, {"wanan", "晚安"},
        {"xiexie", "谢谢"},        {"zaijian", "再见"},
        {"nishishui", "你是谁"}};
    if (auto it = aliases.find(key); it != aliases.end())
      out = it->second;
  }
  return out;
}
struct Tokens {
  std::vector<string> parts;
  std::map<unsigned, int> index;
  Tokens() : parts(4) {
    for (int i = 0; i < 256; i++)
      parts.emplace_back(1, char(i));
  }
  void append(const string &s) {
    size_t i = 0;
    auto c = next(s, i);
    need(i == s.size() && c > 127 && !index.count(c) && parts.size() < 4096,
         "Bad vocabulary");
    index[c] = int(parts.size());
    parts.push_back(s);
  }
  Ids encode(const string &s) const {
    Ids ids;
    for (size_t i = 0; i < s.size();) {
      auto begin = i;
      unsigned c = next(s, i);
      auto it = index.find(c);
      if (it != index.end())
        ids.push_back(it->second);
      else
        for (; begin < i; begin++)
          ids.push_back(4 + (unsigned char)s[begin]);
    }
    return ids;
  }
};
inline bool allowed(const string &s, string &remain) {
  if (s.empty())
    return false;
  unsigned lead = (unsigned char)s[0];
  int n = lead < 128    ? 1
          : lead < 194  ? 0
          : lead < 224  ? 2
          : lead < 240  ? 3
          : lead <= 244 ? 4
                        : 0;
  if (!n || int(s.size()) > n || (lead < 32 && lead != 9 && lead != 10))
    return false;
  for (size_t i = 1; i < s.size(); i++)
    if ((s[i] & 192) != 128)
      return false;
  if (s.size() >= 2) {
    unsigned c = (unsigned char)s[1];
    if ((lead == 224 && c < 160) || (lead == 237 && c >= 160) ||
        (lead == 240 && c < 144) || (lead == 244 && c >= 144))
      return false;
  }
  remain = int(s.size()) < n ? s : "";
  return true;
}
struct ModelData {
  std::unique_ptr<omni::Session> s;
  std::unique_ptr<av16::Session> av;
  Tokens tok;
  std::map<string, std::set<string>> links;
  bool linked = false;
  string info;
  ModelData(const string &folder) {
    auto cfg = Parser{read(join(folder, "config.json"), 1024 * 1024)}.parse();
    for (auto &v : cfg.at("chars").list)
      tok.append(v.str());
    auto file = join(folder, "model.bin");
    if (av16::is16(file))
      av = av16::Session::load(file.c_str());
    else
      s = omni::Session::load(file.c_str());
    auto c = av ? av->model.c : s->model.c;
    auto val = [&](string k) { return integer(cfg.at(k).val, 1, 4096); };
    need(int(tok.parts.size()) == c.vocab && val("width") == c.d &&
             val("layers") == c.layers && val("heads") == c.heads &&
             val("context") == c.context,
         "Config and checkpoint mismatch");
    string path = join(folder, "links.json");
    if (fs::exists(u8(path))) {
      auto l = Parser{read(path, 1024 * 1024)}.parse();
      linked = true;
      for (auto &[q, prev] : l.obj)
        for (auto &x : prev.list)
          links[q].insert(x.str());
    }
    size_t count = 0;
    for (auto p : (av ? av->model.params : s->model.params))
      count += p->x.size();
    char str[400];
    snprintf(
        str, sizeof(str),
        R"({"format":"%s","params":%zu,"vocab":%d,"width":%d,"layers":%d,"heads":%d,"context":%d,"epochs":%d,"steps":%d})",
        av ? "NEULM016" : "NEULM013", count, c.vocab, c.d, c.layers, c.heads, c.context, av ? av->epoch : s->epoch, av ? av->opt.t : s->opt.t);
    info = str;
  }
};
} // namespace adapter
struct nl_model : adapter::ModelData {
  using ModelData::ModelData;
  std::vector<std::pair<std::string, omni::Ids>> history;
  std::string answer;
  float confidence = 0;
  bool uncertain = false, saved = false;
  std::mt19937 rng{97};
  void generate(const std::string &prompt, const std::string &bmp,
                const std::string &wav, nl_options o);
};
inline void nl_model::generate(const std::string &prompt,
                               const std::string &bmp, const std::string &wav,
                               nl_options o) {
  using namespace adapter;
  saved = false;
  need(o.max_tokens > 0 && o.max_tokens <= 2048 && o.temperature >= 0 &&
           o.temperature <= 5 && o.top_k >= 1 && o.top_p > 0 && o.top_p <= 1 &&
           o.penalty >= 1 && o.penalty <= 3,
       "Invalid generation options");
  auto text = normalize(prompt, !o.raw);
  need(!text.empty(), "Empty prompt");
  auto turn = tok.encode(text);
  if (!o.raw) {
    turn.insert(turn.begin(), 2);
    turn.push_back(3);
  }
  av16::Media media;
  if (av)
    media = av16::media(bmp, wav);
  int context = av ? av->model.c.context : s->model.c.context;
  int prefix_size = av ? media.prefix() : 2;
  need(prefix_size + 3 <= context, "Media exceeds model context; reduce image or audio length");
  size_t cap = context - prefix_size;
  need(turn.size() + 1 <= cap, "Input exceeds context");
  Ids ids{0};
  ids.insert(ids.end(), turn.begin(), turn.end());
  bool memory = !o.raw && !o.stateless && (av || (bmp.empty() && wav.empty()));
  if (memory) {
    string key = text;
    while (!key.empty() && key.back() == '?')
      key.pop_back();
    for (auto it = history.rbegin(); it != history.rend(); ++it) {
      if (linked && (!links.count(key) || !links.at(key).count(it->first)))
        continue;
      if (ids.size() + it->second.size() > cap)
        break;
      ids.insert(ids.begin() + 1, it->second.begin(), it->second.end());
      if (linked)
        break;
    }
  }
  T img, snd, prefix;
  std::unique_ptr<omni::Stream> legacy;
  std::unique_ptr<av16::Stream> modern;
  if (av) {
    prefix = av->model.prefix(media);
    modern = std::make_unique<av16::Stream>(av->model);
  } else {
    img = tensor(1, 256);
    snd = tensor(1, 256);
    img->x = picture(bmp);
    snd->x = audio(wav);
    legacy = std::make_unique<omni::Stream>(s->model);
  }
  auto reset = [&] { if (modern) modern->reset(prefix); else legacy->reset(img, snd); };
  auto token = [&](int id) { return modern ? modern->token(id) : legacy->token(id); };
  Ids output, order(tok.parts.size());
  string carry;
  confidence = 1;
  answer.clear();
  bool ended = false;
  for (int step = 0; step < o.max_tokens; step++) {
    T logits;
    if (!step || ids.size() > cap) {
      if (ids.size() > cap)
        ids.erase(ids.begin(), ids.end() - cap);
      reset();
      for (int id : ids)
        logits = token(id);
    } else
      logits = token(ids.back());
    auto &scores = logits->x;
    float max = *std::max_element(scores.begin(), scores.end());
    double total = 0;
    for (float x : scores)
      total += std::exp(double(x - max));
    need(std::isfinite(total), "Nonfinite logits");
    V tmp = scores;
    std::set<int> recent(output.end() - std::min(size_t(24), output.size()),
                         output.end());
    for (int id : recent)
      tmp[id] = tmp[id] > 0 ? tmp[id] / o.penalty : tmp[id] * o.penalty;
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return tmp[a] > tmp[b]; });
    std::vector<std::pair<int, string>> choices;
    for (int id : order) {
      string rest;
      if ((id == 1 && carry.empty()) ||
          (id >= 4 && allowed(carry + tok.parts[id], rest)))
        choices.emplace_back(id, rest);
      if (!choices.empty() &&
          (!o.temperature || int(choices.size()) >= o.top_k))
        break;
    }
    need(!choices.empty(), "Cannot decode token");
    int selected = 0;
    if (o.temperature) {
      std::vector<double> weights;
      double sum = 0;
      for (auto &entry : choices) {
        double w =
            std::exp(double(tmp[entry.first] - tmp[choices.front().first]) /
                     o.temperature);
        weights.push_back(w);
        sum += w;
      }
      double mass = 0;
      size_t n = 0;
      do {
        mass += weights[n++];
      } while (mass < sum * o.top_p && n < weights.size());
      selected = std::discrete_distribution<int>(weights.begin(),
                                                 weights.begin() + n)(rng);
    }
    auto [id, rest] = choices[selected];
    confidence =
        std::min(confidence, float(std::exp(double(scores[id] - max)) / total));
    if (id == 1) {
      ended = true;
      break;
    }
    if (rest.empty())
      answer += carry + tok.parts[id];
    carry = rest;
    output.push_back(id);
    ids.push_back(id);
  }
  uncertain = !ended || confidence < .45f || answer.empty();
  if (memory && ended && !answer.empty() && (av || !uncertain)) {
    turn.insert(turn.end(), output.begin(), output.end());
    turn.push_back(1);
    history.emplace_back(text, std::move(turn));
    saved = true;
    size_t used = 0;
    for (auto &pair : history)
      used += pair.second.size();
    while (used >= cap) {
      used -= history.front().second.size();
      history.erase(history.begin());
    }
  }
}
