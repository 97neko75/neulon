// Finite differences on the same graph as supervised multimodal training.
#include "native/util.hpp"
#include "layers.hpp"
#include <array>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
using namespace neulon;
using File = std::unique_ptr<FILE, int (*)(FILE *)>;
File open_file(const char *path, const char *mode) {
  return File(fopen(path, mode), fclose);
}
int number(const char *s) { return std::stoi(s); }
#include "omni.hpp"
int main() {
  omni::Decoder m({260, 16, 1, 2, 16});
  auto image = tensor(1, 256), audio = tensor(1, 256);
  for (int i = 0; i < 256; i++) {
    image->x[i] = std::sin(i);
    audio->x[i] = std::cos(i);
  }
  auto loss = [&] {
    return cross_entropy(m.forward(image, audio, {0, 2, 9, 3}, 4, {4, 5}),
                         {42, 1});
  };
  backward(loss());
  std::vector<T> inputs = m.params;
  inputs.push_back(image);
  inputs.push_back(audio);
  float error = 0;
  for (auto p : inputs) {
    auto max = std::max_element(p->g.begin(), p->g.end(), [](float x, float y) {
      return std::abs(x) < std::abs(y);
    });
    int i = max - p->g.begin();
    float orig = p->x[i];
    float h = .001f;
    p->x[i] = orig + h;
    float u = loss()->x[0];
    p->x[i] = orig - h;
    float v = loss()->x[0];
    p->x[i] = orig;
    float diff = std::abs((u - v) / (2 * h) - *max);
    check(std::isfinite(diff) && diff < .003f + .003f * std::abs(*max));
    error = std::max(diff, error);
  }
  for (auto t : {image, audio})
    check(std::any_of(t->g.begin(), t->g.end(),
                      [](float g) { return std::abs(g) > 1e-6; }));
  std::printf("Omni gradient test: %zu tensors, max error %.7g\n",
              inputs.size(), error);
}
