#pragma once
#include "layers.hpp"
#include <cstdio>
namespace neulon {
inline void layer_checks() {
  std::mt19937 rng(15);
  auto random = [&](Shape shape) {
    auto a = tensor(shape);
    for (float &x : a->x)
      x = std::uniform_real_distribution<float>(-.7, .7)(rng);
    return a;
  };
  auto verify = [](const char *name, std::vector<T> inputs, auto loss) {
    backward(loss());
    double error = 0;
    for (auto p : inputs)
      for (size_t i = 0; i < p->x.size(); i++) {
        float orig = p->x[i];
        p->x[i] = orig + .001f;
        float hi = loss()->x[0];
        p->x[i] = orig - .001f;
        float lo = loss()->x[0];
        p->x[i] = orig;
        double delta = std::abs((hi - lo) / .002 - p->g[i]);
        check(std::isfinite(delta));
        error = std::max(error, delta);
      }
    std::printf("%s max gradient error %.6g\n", name, error);
    check(error < .002);
  };
  auto a = random({1, 2, 5, 5}), w = random({2, 2, 2, 2}),
       b = random({1, 2, 1, 1});
  verify("conv+avgpool+broadcast", {a, w, b}, [&] {
    return cross_entropy(
        reshape(pool2d(broadcast(conv2d(a, w), b, true)), {1, 8}), {1});
  });
  verify("maxpool", {a},
         [&] { return cross_entropy(reshape(pool2d(a, true), {1, 8}), {3}); });
  auto q = random({4, 4}), k = random({4, 4}), v = random({4, 4});
  verify("masked attention+norm", {q, k, v}, [&] {
    return cross_entropy(attention(norm(q), k, v, 2, 2, {2, 1}), {1, 2, 3, 0});
  });
  verify("embedding", {q},
         [&] { return cross_entropy(embedding(q, {0, 2, 2}), {1, 2, 3}); });
  auto x = attention(q, k, v, 4, 2, {4}, true);
  for (int i = 0; i < 4; i++)
    check(x->x[i] == v->x[i]);
  auto m = random({128, 128}), n = random({128, 129});
  auto modes = std::pair{cpu::threads, cpu::simd};
  cpu::threads = 1;
  cpu::simd = false;
  auto ref = matmul(m, n);
  cpu::threads = modes.first;
  cpu::simd = modes.second;
  auto fast = matmul(m, n);
  for (size_t i = 0; i < ref->x.size(); i++)
    check(std::abs(ref->x[i] - fast->x[i]) < .0001f);
  std::puts("causal mask and CPU parity passed");
}
} // namespace neulon
