#pragma once
#include "media.hpp"
#include <complex>

namespace av16 {
using neulon::V;
using util::string;
using util::need;
constexpr int patch = 8, image_side = 128, image_dim = patch * patch * 3;
constexpr int mel_bins = 40, frame_pack = 8, audio_dim = mel_bins * frame_pack;
constexpr int audio_rate = 16000, audio_hop = 160, max_seconds = 10;
constexpr int max_audio_tokens = max_seconds * audio_rate / audio_hop / frame_pack;
void decode_image(const unsigned char *, int, int &, int &,
                  std::vector<unsigned char> &);

// Each row is one RGB patch or one group of consecutive log-Mel frames.
// Dimensions and token ordering are part of the NEULM016 format.
struct Media {
  int cols = 0, rows = 0;
  V image, audio;
  int images() const { return cols * rows; }
  int audios() const { return int(audio.size() / audio_dim); }
  int prefix() const { return 2 + images() + audios(); }
  void validate() const {
    need(cols >= 0 && rows >= 0 && cols <= image_side / patch &&
             rows <= image_side / patch && ((cols == 0) == (rows == 0)) &&
             image.size() == size_t(images()) * image_dim &&
             audio.size() % audio_dim == 0 && audios() <= max_audio_tokens,
         "Invalid media features");
  }
};

inline void image_features(const std::string &path, Media &m) {
  if (path.empty())
    return;
  auto data = util::read(path);
  int w = 0, h = 0;
  std::vector<unsigned char> rgba;
  decode_image((const unsigned char *)data.data(), int(data.size()), w, h, rgba);
  double scale = std::min(1., double(image_side) / std::max(w, h));
  int rw = std::max(1, int(std::round(w * scale)));
  int rh = std::max(1, int(std::round(h * scale)));
  m.cols = (rw + patch - 1) / patch;
  m.rows = (rh + patch - 1) / patch;
  m.image.resize(size_t(m.images()) * image_dim);
  auto pixel = [&](int x, int y, int c) {
    auto p = rgba.data() + (size_t(y) * w + x) * 4;
    return (p[c] * (p[3] / 255.f) + 127.5f * (1.f - p[3] / 255.f));
  };
  for (int py = 0; py < m.rows; py++)
    for (int px = 0; px < m.cols; px++)
      for (int y = 0; y < patch; y++)
        for (int x = 0; x < patch; x++) {
          double sx = std::clamp((std::min(px * patch + x, rw - 1) + .5) *
                                     w / rw - .5, 0., double(w - 1));
          double sy = std::clamp((std::min(py * patch + y, rh - 1) + .5) *
                                     h / rh - .5, 0., double(h - 1));
          int x0 = int(sx), y0 = int(sy);
          int x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
          float fx = float(sx - x0), fy = float(sy - y0);
          for (int c = 0; c < 3; c++) {
            float top = pixel(x0, y0, c) * (1 - fx) + pixel(x1, y0, c) * fx;
            float bot = pixel(x0, y1, c) * (1 - fx) + pixel(x1, y1, c) * fx;
            int i = (((py * m.cols + px) * patch + y) * patch + x) * 3 + c;
            m.image[i] = (top * (1 - fy) + bot * fy) / 127.5f - 1.f;
          }
        }
}

inline void fft(std::complex<double> *f, int n) {
  for (int i = 1, j = 0; i < n; i++) {
    int bit = n >> 1;
    for (; j & bit; bit >>= 1)
      j ^= bit;
    j ^= bit;
    if (i < j)
      std::swap(f[i], f[j]);
  }
  constexpr double tau = 6.283185307179586;
  for (int len = 2; len <= n; len *= 2) {
    auto step = std::polar(1., -tau / len);
    for (int i = 0; i < n; i += len) {
      std::complex<double> w(1, 0);
      for (int j = 0; j < len / 2; j++, w *= step) {
        auto a = f[i + j], b = f[i + j + len / 2] * w;
        f[i + j] = a + b;
        f[i + j + len / 2] = a - b;
      }
    }
  }
}

inline int audio_features_bytes(const std::string &b, Media &m, bool floor_padding=false) {
  using adapter::u16;
  using adapter::u32;
  need(b.size() >= 12 && b.substr(0, 4) == "RIFF" && b.substr(8, 4) == "WAVE",
       "Expected RIFF/WAVE");
  unsigned channels = 0, rate = 0;
  size_t start = 0, size = 0;
  for (size_t p = 12; p + 8 <= b.size();) {
    size_t n = u32(b, p + 4);
    auto tag = b.substr(p, 4);
    p += 8;
    need(n <= b.size() - p, "Truncated WAV");
    if (tag == "fmt ") {
      need(n >= 16 && u16(b, p) == 1 && u16(b, p + 14) == 16,
           "Expected PCM16 WAV");
      channels = u16(b, p + 2);
      rate = u32(b, p + 4);
    } else if (tag == "data" && !start) {
      start = p;
      size = n;
    }
    p += n + (n & 1);
  }
  need((channels == 1 || channels == 2) && rate >= 8000 && rate <= 192000 &&
           start && size >= 2 * channels && size % (2 * channels) == 0,
       "Invalid PCM16 WAV channels, rate or data");
  size_t frames = size / (2 * channels);
  need(frames <= size_t(rate) * max_seconds, "WAV exceeds 10 s; split the clip");
  int count = std::max(1, int(1LL * frames * audio_rate / rate));
  std::vector<double> signal(count);
  auto sample = [&](size_t i) {
    double s = 0;
    for (unsigned c = 0; c < channels; c++)
      s += int16_t(u16(b, start + 2 * (i * channels + c)));
    return s / (32768. * channels);
  };
  for (int i = 0; i < count; i++) {
    double t = double(i) * rate / audio_rate;
    size_t j = std::min(size_t(t), frames - 1);
    double frac = t - j;
    signal[i] = sample(j) * (1 - frac) + sample(std::min(j + 1, frames - 1)) * frac;
  }
  int nf = (count + audio_hop - 1) / audio_hop;
  int nt = (nf + frame_pack - 1) / frame_pack;
  m.audio.assign(size_t(nt) * audio_dim, floor_padding ? float(std::log(1e-8)/10.) : 0.f);
  double edge[mel_bins + 2];
  for (int k = 0; k < mel_bins + 2; k++)
    edge[k] = 700 * (std::pow(1 + 8000. / 700, double(k) / (mel_bins + 1)) - 1);
  constexpr double tau = 6.283185307179586;
  for (int t = 0; t < nf; t++) {
    std::complex<double> f[512]{};
    for (int i = 0; i < 400; i++) {
      int j = t * audio_hop + i - 200;
      if (j >= 0 && j < count)
        f[i] = signal[j] * (.5 - .5 * std::cos(tau * i / 399));
    }
    fft(f, 512);
    for (int k = 0; k < mel_bins; k++) {
      double energy = 0;
      for (int j = 0; j <= 256; j++) {
        double hz = j * (audio_rate / 512.);
        double weight = std::max(0., std::min((hz - edge[k]) / (edge[k+1] - edge[k]),
                                      (edge[k+2] - hz) / (edge[k+2] - edge[k+1])));
        energy += std::norm(f[j]) * weight;
      }
      m.audio[(t / frame_pack) * audio_dim + (t % frame_pack) * mel_bins + k] =
          float(std::log(std::max(energy, 1e-8)) / 10.);
    }
  }
  return nf;
}
inline void audio_features(const std::string &path, Media &m, bool floor_padding=false) {
  if(!path.empty()) audio_features_bytes(util::read(path),m,floor_padding);
}
inline Media media(const std::string &image, const std::string &audio) {
  Media m;
  image_features(image, m);
  audio_features(audio, m);
  m.validate();
  return m;
}
} // namespace av16
