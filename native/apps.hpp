#pragma once
#include "../sdk/neulon.h"
#include "util.hpp"
using namespace util;
using Handle = std::unique_ptr<nl_model, decltype(&nl_close)>;
inline Handle load_model(const string &path) {
  Handle m(nl_open(path.c_str()), nl_close);
  if (!m)
    throw std::runtime_error(nl_error());
  return m;
}
inline string take(const std::vector<string> &a, size_t &i) {
  need(++i < a.size(), "Missing option value");
  return a[i];
}

// Release Vulkan resources outside the Windows DLL loader lock.
struct BackendScope {
  ~BackendScope() { nl_backend_release(); }
};
