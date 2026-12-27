#include "cpu.hpp"
#pragma once
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <functional>
#include <memory>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <vector>
namespace neulon {
using V = std::vector<float>;
inline void check(bool b) {
  if (!b)
    throw std::runtime_error("Invalid data or tensor shape");
}
struct Node;
using T = std::shared_ptr<Node>;
using Shape = std::vector<int>;
struct Node {
  int n, d;
  V x, g;
  std::vector<T> inputs;
  std::function<void(const V &)> grad;
  Shape shape;
};
inline T tensor(int n, int d) {
  check(n > 0 && d > 0 && n <= 100000000 / d);
  return std::make_shared<Node>(Node{n, d, V(n * d), V(n * d), {}, {}, {n, d}});
}
using LeafSet=std::unordered_set<Node *>;
inline void backward_impl(T y, const V &seed,const LeafSet *preserve) {
  check(y && y->x.size() == seed.size());
  std::unordered_set<Node *> seen;
  std::vector<T> order;
  std::function<void(T)> visit = [&](T a) {
    if (!seen.insert(a.get()).second)
      return;
    for (auto b : a->inputs)
      visit(b);
    if(!preserve || !preserve->count(a.get()))
      std::fill(a->g.begin(), a->g.end(), 0);
    order.push_back(a);
  };
  visit(y);
  y->g = seed;
  std::reverse(order.begin(), order.end());
  for (auto a : order)
    if (a->grad)
      a->grad(a->g);
}
inline void backward_seed(T y,const V &seed) {backward_impl(y,seed,nullptr);}
// Leaves in preserve accumulate gradients across independent backward passes.
inline void backward_accumulate(T y,const V &seed,const LeafSet &preserve) {
  backward_impl(y,seed,&preserve);
}
inline void backward(T y) {
  check(y && y->x.size() == 1);
  backward_seed(y, V{1.f});
}
inline T matmul(T a, T b) {
  check(a->d == b->n);
  auto y = tensor(a->n, b->d);
  y->inputs = {a, b};
  cpu::gemm(a->x.data(), b->x.data(), y->x.data(), a->n, a->d, b->d);
  y->grad = [a, b](const V &g) {
    int n = a->n, k = a->d, d = b->d;
    if (!gpu::matrix(g.data(),b->x.data(),a->g.data(),n,d,k,false,true,true))
    cpu::rows(n, 1LL * n * k * d, [&](int lo, int hi) {
      for (int i = lo; i < hi; i++)
        for (int p = 0; p < k; p++) {
          float sum = cpu::dot(g.data() + i * d, b->x.data() + p * d, d);
          a->g[i * k + p] += sum;
        }
    });
    if (!gpu::matrix(a->x.data(),g.data(),b->g.data(),k,n,d,true,false,true))
    cpu::rows(k, 1LL * n * k * d, [&](int lo, int hi) {
      for (int p = lo; p < hi; p++)
        for (int i = 0; i < n; i++)
          cpu::axpy(b->g.data() + p * d, g.data() + i * d, a->x[i * k + p], d);
    });
  };
  return y;
}
inline T add(T a, T b) {
  check(a->d == b->d && (b->n == 1 || b->n == a->n));
  auto y = tensor(a->n, a->d);
  y->shape = a->shape;
  y->inputs = {a, b};
  if(!gpu::run(1,a->x.size(),{gpu::input(a->x),gpu::input(b->x),gpu::output(y->x)},
               {uint32_t(b->x.size())}))
    for (size_t i = 0; i < a->x.size(); i++)
      y->x[i] = a->x[i] + b->x[i % b->x.size()];
  y->grad = [a, b](const V &g) {
    if(!gpu::axpy(g,a->g)) for(size_t i=0;i<g.size();i++) a->g[i]+=g[i];
    if(!gpu::run(2,b->g.size(),{gpu::input(g),gpu::inout(b->g)},{uint32_t(g.size())}))
      for(size_t i=0;i<g.size();i++) b->g[i%b->g.size()]+=g[i];
  };
  return y;
}
inline T activate(T a, bool relu = false) {
  auto y = tensor(a->n, a->d);
  y->shape = a->shape;
  y->inputs = {a};
  if(!gpu::run(4,a->x.size(),{gpu::input(a->x),gpu::output(y->x)},{uint32_t(relu)}))
    for (size_t i = 0; i < a->x.size(); i++)
      y->x[i] = relu ? std::max(0.f, a->x[i]) : std::tanh(a->x[i]);
  y->grad = [a, relu, v = y->x](const V &g) {
    if(gpu::run(5,g.size(),{gpu::input(a->x),gpu::input(g),gpu::inout(a->g)},{uint32_t(relu)})) return;
    for (size_t i = 0; i < g.size(); i++)
      a->g[i] += g[i] * (relu ? float(v[i] > 0) : 1 - v[i] * v[i]);
  };
  return y;
}
inline T concat(std::vector<T> parts) {
  check(!parts.empty());
  int n = parts.front()->n, d = 0;
  for (auto a : parts) {
    check(n == a->n && d <= 100000000 - a->d);
    d += a->d;
  }
  auto y = tensor(n, d);
  y->inputs = parts;
  auto each = [parts, n](auto f) {
    int p = 0;
    for (int i = 0; i < n; i++)
      for (auto a : parts)
        for (int j = 0; j < a->d; j++)
          f(p++, *a, i * a->d + j);
  };
  each([&](int p, Node &a, int k) { y->x[p] = a.x[k]; });
  y->grad = [each](const V &g) {
    each([&](int p, Node &a, int k) { a.g[k] += g[p]; });
  };
  return y;
}
inline T cross_entropy(T a, const std::vector<int> &labels) {
  check(int(labels.size()) == a->n);
  auto y = tensor(1, 1);
  y->inputs = {a};
  V v = a->x, row_loss(a->n);
  bool gpu_done=gpu::run(29,a->n,{gpu::input(a->x),gpu::input(labels),gpu::output(v),gpu::output(row_loss)},
                         {uint32_t(a->d)});
  if(gpu_done) {for(float x:row_loss) y->x[0]+=x;}
  else for (int i = 0; i < a->n; i++) {
    int k = labels[i];
    check(k >= 0 && k < a->d);
    float *p = v.data() + i * a->d;
    float m = *std::max_element(p, p + a->d), s = 0;
    y->x[0] += (m - p[k]) / a->n;
    for (int j = 0; j < a->d; j++)
      s += (p[j] = std::exp(p[j] - m));
    y->x[0] += std::log(s) / a->n;
    for (int j = 0; j < a->d; j++)
      p[j] = (p[j] / s - (j == k)) / a->n;
  }
  check(std::isfinite(y->x[0]));
  y->grad = [a, v](const V &g) {
    if(gpu::axpy(v,a->g,g[0])) return;
    for (size_t i = 0; i < v.size(); i++)
      a->g[i] += v[i] * g[0];
  };
  return y;
}
struct Model {
  std::mt19937 rng;
  bool defer_linear=false;
  explicit Model(uint32_t seed=97,bool defer=false):rng(seed),defer_linear(defer) {}
  std::vector<T> params;
  struct Linear {
    T w, b;
    T operator()(T x) const { return add(matmul(x, w), b); }
  };
  Linear linear(int n, int d) {
    check(n>0 && d>0 && n<=100000000/d);
    auto w=defer_linear?std::make_shared<Node>(Node{n,d,{},{},{},{},{n,d}}):tensor(n,d);
    auto b=tensor(1,d);
    if(!defer_linear) {
      float s=std::sqrt(6.f/(n+d));
      for(auto &x:w->x) x=std::uniform_real_distribution<float>(-s,s)(rng);
    }
    params.push_back(w);
    params.push_back(b);
    return {w, b};
  }
};
struct Adam {
  std::vector<T> params;
  std::vector<V> m, v;
  int t = 0;
  explicit Adam(const Model &model,bool allocate_state=true) : params(model.params) {
    if(!allocate_state) return;
    for (auto a : params) {
      m.emplace_back(a->x.size());
      v.emplace_back(a->x.size());
    }
  }
  void step(float lr,float decay=0) {
    check(m.size()==params.size() && v.size()==params.size());
    ++t;
    float c1 = 1 - std::pow(.9, t), c2 = 1 - std::pow(.999, t);
    for (size_t k = 0; k < params.size(); k++) {
      auto a = params[k];
      float wd=a->n>1?decay:0;
      if(gpu::run(30,a->x.size(),{gpu::inout(a->x),gpu::input(a->g),gpu::inout(m[k]),gpu::inout(v[k])},
          {gpu::bits(lr),gpu::bits(c1),gpu::bits(c2),gpu::bits(wd)})) {
        for(float x:a->x) check(std::isfinite(x));
        continue;
      }
      for (size_t i = 0; i < a->x.size(); i++) {
        float g = a->g[i], &u = m[k][i], &s = v[k][i];
        u = .9f * u + .1f * g;
        s = .999f * s + .001f * g * g;
        a->x[i] *= 1-lr*wd;
        a->x[i] -= lr * (u / c1) / (std::sqrt(s / c2) + 1e-8f);
        check(std::isfinite(a->x[i]));
      }
    }
  }
};
} // namespace neulon
