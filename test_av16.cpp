#include "native/util.hpp"
#include "neulon.hpp"
#include "layers.hpp"
#include <climits>
using namespace neulon;
using File = std::unique_ptr<FILE, int (*)(FILE *)>;
File open_file(const char *path, const char *mode) {
  File f(util::file(path, mode), fclose);
  util::need(bool(f), "File open failed");
  return f;
}
int number(const char *s) { return std::atoi(s); }
#include "omni.hpp"
#include "native/media.hpp"
#include "native/omni16.hpp"

int main() try {
  av16::Session session({280, 16, 1, 2, 128});
  auto &m = session.model;
  av16::Media media;
  media.cols = 2; media.rows = 2;
  media.image.resize(4 * av16::image_dim);
  media.audio.resize(2 * av16::audio_dim);
  for (size_t i = 0; i < media.image.size(); i++) media.image[i] = std::sin(i * .17f);
  for (size_t i = 0; i < media.audio.size(); i++) media.audio[i] = std::cos(i * .13f);
  omni::Ids ids{0, 2, 70, 71, 3, 80, 81}, take;
  for (int i = 0; i < int(ids.size()); i++) take.push_back(media.prefix() + i);
  auto full = m.forward(media, ids, take);
  av16::Stream stream(m);
  stream.reset(m.prefix(media));
  float max_error = 0;
  for (int i = 0; i < int(ids.size()); i++) {
    auto out = stream.token(ids[i]);
    for (int j = 0; j < m.c.vocab; j++)
      max_error = std::max(max_error, std::abs(out->x[j] - full->x[i * m.c.vocab + j]));
  }
  check(max_error < 2e-4f);
  printf("multimodal KV max error %.8g\n", max_error);
  omni::Ids target{90};
  auto loss = [&] { return cross_entropy(m.forward(media, ids, {take.back()}), target); };
  auto l = loss();
  backward(l);
  for (auto p : {m.image.w, m.audio.w, m.image_encoder.q.w, m.audio_encoder.q.w}) {
    size_t i = size_t(std::max_element(p->g.begin(), p->g.end(),
      [](float a, float b) { return std::abs(a) < std::abs(b); }) - p->g.begin());
    float analytic = p->g[i], old = p->x[i], eps = .002f;
    p->x[i] = old + eps; float hi = loss()->x[0];
    p->x[i] = old - eps; float lo = loss()->x[0];
    p->x[i] = old;
    float numerical = (hi - lo) / (2 * eps);
    printf("gradient analytical %.6g numerical %.6g\n", analytic, numerical);
    check(std::abs(analytic) > 1e-6f &&
          std::abs(analytic - numerical) < .003f + .08f * std::abs(analytic));
  }
  auto altered = ids; altered.back() = 99;
  auto a = m.forward(media, ids, take), b = m.forward(media, altered, take);
  for (int j = 0; j < (int(ids.size()) - 1) * m.c.vocab; j++)
    check(std::abs(a->x[j] - b->x[j]) < 1e-5f);
  puts("multimodal gradients, cache and causal masking passed");
  return 0;
} catch (const std::exception &e) {
  fprintf(stderr, "av16 selftest: %s\n", e.what());
  return 1;
}
