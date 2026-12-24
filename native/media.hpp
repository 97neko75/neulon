#pragma once
#include "util.hpp"
#include <complex>
namespace adapter {
using namespace util;
inline uint32_t u32(const string &b, size_t i) {
  uint32_t x;
  need(i + 4 <= b.size(), "Truncated media");
  memcpy(&x, b.data() + i, 4);
  return x;
}
inline uint16_t u16(const string &b, size_t i) {
  uint16_t x;
  need(i + 2 <= b.size(), "Truncated media");
  memcpy(&x, b.data() + i, 2);
  return x;
}
inline V picture(const string &path) {
  V result(256);
  if (path.empty())
    return result;
  auto b = read(path);
  int64_t w = int32_t(u32(b, 18)), h = int32_t(u32(b, 22)), off = u32(b, 10),
          bits = u16(b, 28), header = u32(b, 14);
  need(b.substr(0, 2) == "BM" && header >= 40 && off >= 14 + header && w > 0 &&
           h && w <= 100000 && std::abs(h) <= 100000 && u16(b, 26) == 1 &&
           (bits == 24 || bits == 32) && u32(b, 30) == 0,
       "Expected uncompressed 24/32-bit BMP");
  auto stride = (w * (bits / 8) + 3) & ~3LL;
  need(off + stride * std::abs(h) <= int64_t(b.size()), "Truncated BMP");
  for (int y = 0; y < 16; y++)
    for (int x = 0; x < 16; x++) {
      auto row = (2 * y + 1) * std::abs(h) / 32;
      auto p = off + (h > 0 ? h - 1 - row : row) * stride +
               ((2 * x + 1) * w / 32) * (bits / 8);
      auto c = (const unsigned char *)b.data() + p;
      result[y * 16 + x] =
          float((.299 * c[2] + .587 * c[1] + .114 * c[0]) / 127.5 - 1);
    }
  return result;
}
inline V audio(const string &path) {
  V result(256);
  if (path.empty())
    return result;
  auto b = read(path);
  need(b.substr(0, 4) == "RIFF" && b.substr(8, 4) == "WAVE", "Invalid WAV");
  unsigned channels = 0, rate = 0;
  size_t start = 0, size = 0;
  for (size_t p = 12; p + 8 <= b.size();) {
    size_t n = u32(b, p + 4);
    string tag = b.substr(p, 4);
    p += 8;
    need(n <= b.size() - p, "Truncated WAV");
    if (tag == "fmt ") {
      need(n >= 16 && u16(b, p) == 1 && u16(b, p + 14) == 16,
           "Expected PCM16 WAV");
      channels = u16(b, p + 2);
      rate = u32(b, p + 4);
    }
    if (tag == "data") {
      start = p;
      size = n;
    }
    p += n + n % 2;
  }
  need(rate >= 1000 && rate <= 192000 && (channels == 1 || channels == 2) &&
           size >= 2 * channels,
       "Invalid WAV channels/rate");
  int frames = int(std::min(size / (2 * channels), size_t(rate)));
  auto sample = [&](int i) {
    double v = 0;
    for (unsigned j = 0; j < channels; j++)
      v += int16_t(u16(b, start + 2 * (i * channels + j)));
    return v / (32768. * channels);
  };
  int len = int(8000LL * frames / rate);
  std::vector<double> x(std::max(128, len));
  for (int i = 0; i < len; i++) {
    double index = double(i) * rate / 8000;
    int j = int(index);
    x[i] = sample(j) +
           (sample(std::min(j + 1, frames - 1)) - sample(j)) * (index - j);
  }
  constexpr double tau = 6.283185307179586;
  for (int frame = 0; frame < 16; frame++) {
    std::complex<double> f[128];
    for (int i = 0; i < 128; i++) {
      int r = 0;
      for (int k = 0; k < 7; k++)
        r = 2 * r + ((i >> k) & 1);
      f[r] = x[frame * (x.size() - 128) / 15 + i] *
             (.5 - .5 * std::cos(tau * i / 127));
    }
    for (int n = 2; n <= 128; n *= 2)
      for (int i = 0; i < 128; i += n)
        for (int j = 0; j < n / 2; j++) {
          auto a = f[i + j],
               z = f[i + j + n / 2] * std::polar(1., -tau * j / n);
          f[i + j] = a + z;
          f[i + j + n / 2] = a - z;
        }
    double edge[18];
    for (int i = 0; i < 18; i++)
      edge[i] = 700 * (std::pow(1 + 4000. / 700, i / 17.) - 1);
    for (int k = 0; k < 16; k++) {
      double a = edge[k], m = edge[k + 1], c = edge[k + 2], energy = 0;
      for (int j = 0; j <= 64; j++) {
        double hz = j * 62.5;
        energy += std::norm(f[j]) * std::max(0., std::min((hz - a) / (m - a),
                                                          (c - hz) / (c - m)));
      }
      result[16 * frame + k] = float(std::log1p(energy) / 5);
    }
  }
  return result;
}
} // namespace adapter
