#include "native/util.hpp"
#include "neulon.hpp"
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
using namespace neulon;

using File = std::unique_ptr<std::FILE, int (*)(std::FILE *)>;
File open_file(const char *path, const char *mode) {

  File f(util::file(path, mode), std::fclose);
  if (!f)
    throw std::runtime_error(std::string(path) + ": " + std::strerror(errno));
  return f;
}
int number(const char *s) {
  char *end = nullptr;
  errno = 0;
  long v = std::strtol(s, &end, 10);
  if (errno || end == s || *end || v < 0 || v >= INT_MAX)
    throw std::runtime_error("Expected nonnegative integer");
  return int(v);
}
#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif
#include "checks.hpp"
#include "language.hpp"
#include "multimodal.hpp"
#include "omni.hpp"
struct Data {
  T text, image, audio;
  std::vector<int> labels;
  explicit Data(const char *path) {
    auto f = open_file(path, "rb");
    std::vector<char> line(65536);
    V data;
    while (std::fgets(line.data(), int(line.size()), f.get())) {
      const auto row = labels.size() + 1;
      auto bad = [&]() {
        throw std::runtime_error(std::string(path) + " row " +
                                 std::to_string(row) +
                                 ": expected label and 160 finite numbers");
      };
      if (!std::strchr(line.data(), '\n') && !std::feof(f.get()))
        bad();
      char *p = line.data();
      char *end;
      errno = 0;
      long label = std::strtol(p, &end, 10);
      if (errno || p == end || label < 0 || label >= 4096)
        bad();
      labels.push_back(int(label));
      p = end;
      for (int i = 0; i < 160; i++) {
        if (!*p || !std::strchr(" \t", *p))
          bad();
        float x = std::strtof(p, &end);
        if (p == end || !std::isfinite(x))
          bad();
        data.push_back(x);
        p = end;
      }
      if (p[std::strspn(p, " \t\r\n")])
        bad();
    }
    if (std::ferror(f.get()) || labels.empty())
      throw std::runtime_error("Empty or unreadable dataset");
    check(labels.size() <= 100000000 / 64);
    int n = int(labels.size());
    text = tensor(n, 64);
    image = tensor(n, 64);
    audio = tensor(n, 32);
    for (int i = 0; i < n; i++) {
      const float *src = data.data() + 160 * i;
      std::copy_n(src, 64, text->x.data() + 64 * i);
      std::copy_n(src + 64, 64, image->x.data() + 64 * i);
      std::copy_n(src + 128, 32, audio->x.data() + 32 * i);
    }
    std::fprintf(stderr, "[data] %d rows\n", n);
  }
};
struct Net : Model {
  Linear lang = linear(64, 12), vision = linear(64, 12), sound = linear(32, 12),
         mix = linear(36, 32), head;
  Net(int classes) : head(linear(32, classes)) {}
  T forward(Data &d, int mask = 0) {
    auto encode = [&](Linear layer, T x, int id) {
      return activate(layer(mask == id ? tensor(x->n, x->d) : x));
    };
    return head(activate(
        mix(concat({encode(lang, d.text, 1), encode(vision, d.image, 2),
                    encode(sound, d.audio, 3)}))));
  }

  void save(const char *path) {
    auto f = open_file(path, "wb");
    std::fprintf(f.get(), "NEULON01 %d\n", head.b->d);
    for (auto p : params)
      for (float x : p->x)
        std::fprintf(f.get(), "%.9g\n", double(x));
    bool failed = std::ferror(f.get());
    if (std::fclose(f.release()) || failed)
      throw std::runtime_error("Model write failed");
  }
};
void test() {
  Model m;
  auto l = m.linear(2, 2);
  auto a = tensor(2, 2);
  a->x = {1, 2, -1, .5};
  auto loss = [&]() {
    auto h = activate(l(a));
    return cross_entropy(concat({h, add(h, h)}), {0, 3});
  };
  backward(loss());
  for (auto t : {a, l.w, l.b})
    for (size_t i = 0; i < t->x.size(); i++) {
      auto &x = t->x[i];
      float orig = x;
      x = orig + .001f;
      float u = loss()->x[0];
      x = orig - .001f;
      float v = loss()->x[0];
      x = orig;
      check(std::abs((u - v) / .002f - t->g[i]) < .001f);
    }

  std::puts("gradient check passed");
}
int legacy_main(int argc, char **argv) try {
  std::setvbuf(stderr, nullptr, _IONBF, 0);
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::fprintf(stderr, "[neulon 0.2.0-alpha] %s\n",
               argc > 1 ? argv[1] : "selftest");
  std::string cmd = argc > 1 ? argv[1] : "";
  if (cmd.starts_with("omni-"))
    return omni::run(argc, argv);
  if (cmd.starts_with("lm-"))
    return lm::run(argc, argv);
  if (cmd == "fit" && argc == 7) {
    int c = number(argv[3]);
    check(c >= 2 && c <= 4096);
    Session session(c);
    session.fit(read_rows(argv[2]), number(argv[4]), number(argv[5]), argv[6]);
    return 0;
  }
  if (cmd == "resume" && argc == 7) {
    auto session = Session::load(argv[2]);
    session->fit(read_rows(argv[3]), number(argv[4]), number(argv[5]), argv[6]);
    return 0;
  }
  if ((cmd == "score" || cmd == "infer") && argc == 4) {
    auto session = Session::load(argv[2]);
    session->eval(read_rows(argv[3]), cmd == "infer");
    return 0;
  }
  if (cmd == "info" && argc == 3) {
    auto s = Session::load(argv[2]);
    size_t count = 0;
    for (auto p : s->model.params)
      count += p->x.size();
    std::printf("NEULON02 classes=%d params=%zu epochs=%d steps=%d\n",
                s->classes, count, s->epoch, s->opt.t);
    return 0;
  }
#ifdef NEULON_VK
  if (cmd == "vk-check") {
    auto a = tensor(127, 131), b = tensor(131, 133);
    std::mt19937 rng(9);
    for (auto p : {a, b})
      for (float &x : p->x)
        x = std::uniform_real_distribution<float>(-1, 1)(rng);
    vk::enabled = false;
    auto cpuResult = matmul(a, b);
    vk::enabled = true;
    auto gpuResult = matmul(a, b);
    float err = 0;
    for (size_t i = 0; i < cpuResult->x.size(); i++) {
      float e = std::abs(cpuResult->x[i] - gpuResult->x[i]);
      check(std::isfinite(e));
      err = std::max(err, e);
    }
    std::printf("Vulkan 127x131x133 max_error=%.8g\n", err);
    check(err < .0001f);
    return 0;
  }
#endif
  if (cmd == "bench") {
    auto a = tensor(256, 256), b = tensor(256, 256);
    std::mt19937 rng(88);
    for (auto t : {a, b})
      for (auto &x : t->x)
        x = std::uniform_real_distribution<float>(-1, 1)(rng);
    auto start = std::chrono::steady_clock::now();
    float sum = 0;
    for (int i = 0; i < 12; i++)
      sum += matmul(a, b)->x[i];
    double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    std::printf("CPU %s threads<=%d 256x256 %.3f ms/matmul %.3f GFLOP/s "
                "checksum=%.5f\n",
                cpu::simd ? "AVX2+FMA" : "portable", cpu::threads,
                secs * 1000 / 12, 2. * 256 * 256 * 256 * 12 / secs / 1e9, sum);
    return 0;
  }
  if (cmd == "--help") {
    std::puts("python omni.py --help | omni-info MODEL | omni-check MODEL");
    std::puts(
        "fit DATA CLASSES EPOCHS BATCH OUT | resume MODEL DATA EPOCHS BATCH "
        "OUT | score MODEL DATA | infer MODEL DATA | info MODEL | bench | "
        "train DATA CLASSES EPOCHS OUT | eval MODEL DATA | predict MODEL DATA");
    return 0;
  }
  if (argc == 1) {
    test();
    layer_checks();
    return 0;
  }
  if (!std::strcmp(argv[1], "train") && argc == 6) {
    Data d(argv[2]);
    int classes = number(argv[3]), epochs = number(argv[4]);
    check(classes >= 2 && classes <= 4096 && epochs > 0);
    if (*std::max_element(d.labels.begin(), d.labels.end()) >= classes)
      throw std::runtime_error("Label exceeds class range");
    std::fprintf(stderr, "[init] classes=%d epochs=%d\n", classes, epochs);
    Net net(classes);
    Adam opt(net);
    for (int e = 1; e <= epochs; e++) {
      if (e == 1)
        std::fprintf(stderr, "[forward]\n");
      auto loss = cross_entropy(net.forward(d), d.labels);
      if (e == 1)
        std::fprintf(stderr, "[backward]\n");
      backward(loss);
      opt.step(.01f);
      if (e == 1 || e % 20 == 0 || e == epochs)
        std::printf("%d loss %.8g\n", e, double(loss->x[0]));
    }
    net.save(argv[5]);
    return 0;
  }
  bool predict = !std::strcmp(argv[1], "predict");
  if ((!std::strcmp(argv[1], "eval") || predict) && argc == 4) {
    auto f = open_file(argv[2], "rb");
    char buf[128];
    auto token = [&]() {
      if (std::fscanf(f.get(), "%127s", buf) != 1)
        throw std::runtime_error("Truncated model");
      return buf;
    };
    if (std::strcmp(token(), "NEULON01"))
      throw std::runtime_error("Invalid model header");
    int c = number(token());
    check(c >= 2 && c <= 4096);
    Net net(c);
    for (auto p : net.params)
      for (auto &x : p->x) {
        char *end;
        token();
        x = std::strtof(buf, &end);
        check(end != buf && !*end && std::isfinite(x));
      }
    Data d(argv[3]);
    const char *names[] = {"all", "no text", "no image", "no audio"};
    for (int mask = 0; mask < (predict ? 1 : 4); mask++) {
      auto y = net.forward(d, mask);
      int hits = 0;
      for (int i = 0; i < y->n; i++) {
        auto p = y->x.begin() + i * c;
        int id = int(std::max_element(p, p + c) - p);
        if (predict)
          std::printf("%d\n", id);
        hits += id == d.labels[i];
      }
      if (!predict)
        std::printf("%s %d/%d\n", names[mask], hits, y->n);
    }
    return 0;
  }
  std::fprintf(stderr, "train DATA CLASSES EPOCHS MODEL | eval MODEL DATA | "
                       "predict MODEL DATA\n");
  return 2;
} catch (const std::exception &e) {
  std::fprintf(stderr, "error: %s\n", e.what());
  return 1;
}

#include "native/exports.hpp"
