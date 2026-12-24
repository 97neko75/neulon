#pragma once
#include <algorithm>
#include <cstdlib>
#include <thread>
#include <vector>
#if defined(__x86_64__) && defined(__GNUC__)
#include <cpuid.h>
#include <immintrin.h>
#endif

#ifdef NEULON_VK
#include "gpu/vulkan.hpp"
#endif
namespace neulon::cpu {
inline int threads = []() {
  auto env = std::getenv("NEULON_THREADS");
  return std::clamp(env ? std::atoi(env) : 4, 1, 32);
}();
#if defined(__x86_64__) && defined(__GNUC__)
inline bool available() {
  unsigned a, b, c, d;
  if (!__get_cpuid(1, &a, &b, &c, &d) || !(c & bit_OSXSAVE) || !(c & bit_AVX) ||
      !(c & bit_FMA))
    return false;
  unsigned lo, hi;
  __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
  return (lo & 6) == 6 && __get_cpuid_count(7, 0, &a, &b, &c, &d) &&
         (b & bit_AVX2);
}
inline bool simd = !std::getenv("NEULON_SCALAR") && available();
__attribute__((target("avx2,fma"))) inline void
axpy8(float *out, const float *x, float a, int d) {
  int j = 0;
  auto scale = _mm256_set1_ps(a);
  for (; j + 8 <= d; j += 8)
    _mm256_storeu_ps(out + j, _mm256_fmadd_ps(_mm256_loadu_ps(x + j), scale,
                                              _mm256_loadu_ps(out + j)));
  for (; j < d; j++)
    out[j] += a * x[j];
}
#else
inline bool simd = false;
#endif
#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("avx2,fma"))) inline float dot8(const float *x,
                                                      const float *y, int n) {
  __m256 sum = _mm256_setzero_ps();
  int j = 0;
  for (; j + 8 <= n; j += 8)
    sum = _mm256_fmadd_ps(_mm256_loadu_ps(x + j), _mm256_loadu_ps(y + j), sum);
  float lanes[8];
  _mm256_storeu_ps(lanes, sum);
  float z = 0;
  for (float a : lanes)
    z += a;
  for (; j < n; j++)
    z += x[j] * y[j];
  return z;
}
#endif
inline float dot(const float *x, const float *y, int n) {
#if defined(__x86_64__) && defined(__GNUC__)
  if (simd && n >= 16)
    return dot8(x, y, n);
#endif
  float s = 0;
  for (int i = 0; i < n; i++)
    s += x[i] * y[i];
  return s;
}
inline void axpy(float *out, const float *x, float a, int d) {
#if defined(__x86_64__) && defined(__GNUC__)
  if (simd && d >= 8)
    return axpy8(out, x, a, d);
#endif
  for (int j = 0; j < d; j++)
    out[j] += a * x[j];
}
template <class F> void rows(int n, long long work, F f) {
  int count = work >= 2000000 ? std::min(n, threads) : 1;
  if (count == 1) {
    f(0, n);
    return;
  }
  std::vector<std::thread> pool;
  try {
    for (int i = 1; i < count; i++)
      pool.emplace_back(f, int(1LL * n * i / count),
                        int(1LL * n * (i + 1) / count));
  } catch (...) {
    for (auto &t : pool)
      t.join();
    throw;
  }
  f(0, n / count);
  for (auto &t : pool)
    t.join();
}
inline void gemm(const float *a, const float *b, float *y, int n, int k,
                 int d) {
#ifdef NEULON_VK
  if (vk::compute(a, b, y, n, k, d))
    return;
#endif
  rows(n, 1LL * n * k * d, [=](int lo, int hi) {
    for (int i = lo; i < hi; i++)
      for (int p = 0; p < k; p++)
        axpy(y + i * d, b + p * d, a[i * k + p], d);
  });
}

} // namespace neulon::cpu
