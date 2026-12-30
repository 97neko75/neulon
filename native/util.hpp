#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif
#ifndef WIN32_LEAN_AND_MEAN
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#endif
#include <windows.h>

#include <shellapi.h>
#endif
namespace util {
using std::string;
namespace fs = std::filesystem;
inline void need(bool b, const char *msg) {
  if (!b)
    throw std::runtime_error(msg);
}
inline fs::path u8(const string &s) {
  return fs::path(std::u8string(s.begin(), s.end()));
}
inline string path(const fs::path &p) {
  auto u = p.u8string();
  return string((const char *)u.data(), u.size());
}
inline string join(const string &a, const string &b) {
  return path(u8(a) / u8(b));
}
#ifdef _WIN32
inline std::wstring wide(const string &s) {
  if (s.empty())
    return {};
  int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.c_str(), -1,
                              nullptr, 0);
  need(n > 0, "Invalid UTF-8");
  std::wstring w(n, 0);
  MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), n);
  w.pop_back();
  return w;
}
inline string utf(const std::wstring &w) {
  int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, nullptr, 0, nullptr,
                              nullptr);
  need(n > 0, "Bad UTF-16");
  string s(n, 0);
  WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, s.data(), n, nullptr, nullptr);
  s.pop_back();
  return s;
}
#endif
inline FILE *file(const char *p, const char *m) {
#ifdef _WIN32
  return _wfopen(wide(p).c_str(), wide(m).c_str());
#else
  return fopen(p, m);
#endif
}
inline std::vector<string> args(int argc, char **argv) {
#ifdef _WIN32
  SetConsoleCP(CP_UTF8);
  SetConsoleOutputCP(CP_UTF8);
  int n;
  auto a = CommandLineToArgvW(GetCommandLineW(), &n);
  std::vector<string> result;
  for (int i = 0; i < n; i++)
    result.push_back(utf(a[i]));
  LocalFree(a);
  return result;
#else
  return {argv, argv + argc};
#endif
}
inline string assets() {
#ifdef _WIN32
  wchar_t p[32768];
  auto n = GetModuleFileNameW(nullptr, p, 32768);
  need(n > 0 && n < 32768, "Executable path");
  auto dir = fs::path(p).parent_path();
  if (fs::exists(dir / "demo50" / "model-example" / "CURRENT"))
    return path(dir);
  if (fs::exists(dir.parent_path() / "demo50" / "model-example" / "CURRENT"))
    return path(dir.parent_path());
#endif
  return ".";
}
inline string read(const string &p, size_t limit = 64 * 1024 * 1024) {
  std::unique_ptr<FILE, int (*)(FILE *)> f(file(p.c_str(), "rb"), fclose);
  if (!f)
    throw std::runtime_error("Cannot open " + p);
  need(!fseek(f.get(), 0, SEEK_END), "Seek failed");
  auto n = ftell(f.get());
  need(n >= 0 && size_t(n) <= limit, "File too large");
  rewind(f.get());
  string data(n, 0);
  need(fread(data.data(), 1, n, f.get()) == size_t(n), "Read failed");
  return data;
}
inline int integer(const string &s, int lo, int hi) {
  char *e;
  auto v = strtoll(s.c_str(), &e, 10);
  need(e != s.data() && !*e && v >= lo && v <= hi, "Invalid integer option");
  return int(v);
}
inline float real(const string &s) {
  char *e;
  float v = strtof(s.c_str(), &e);
  need(e != s.data() && !*e && std::isfinite(v), "Invalid numeric option");
  return v;
}
inline string symbol(unsigned c) {
  need(c > 0 && c <= 0x10ffff && !(c >= 0xd800 && c <= 0xdfff),
       "Invalid code point");
  string t;
  if (c < 128)
    t += char(c);
  else {
    if (c >= 65536) {
      t += char(240 | (c >> 18));
      t += char(128 | ((c >> 12) & 63));
    } else if (c >= 2048)
      t += char(224 | (c >> 12));
    if (c >= 2048)
      t += char(128 | ((c >> 6) & 63));
    else
      t += char(192 | (c >> 6));
    t += char(128 | (c & 63));
  }
  return t;
}
inline unsigned next(const string &s, size_t &i) {
  unsigned c = (unsigned char)s.at(i++);
  if (c < 128) {
    need(c != 0, "NUL in input");
    return c;
  }
  int n = c < 224 ? 1 : c < 240 ? 2 : 3;
  need(c >= 194 && c <= 244 && i + n <= s.size(), "Invalid UTF-8");
  unsigned x = c & (127 >> (n + 1));
  for (int j = 0; j < n; j++) {
    unsigned b = (unsigned char)s[i++];
    need((b & 192) == 128, "Invalid UTF-8");
    x = (x << 6) | (b & 63);
  }
  need(x >= (n == 1   ? 128u
             : n == 2 ? 2048u
                      : 65536u) &&
           x <= 0x10ffff && !(x >= 0xd800 && x <= 0xdfff),
       "Invalid UTF-8");
  return x;
}
inline string quote(const string &s) {
  string out = "\"";
  for (unsigned char c : s) {
    if (c == '"' || c == '\\')
      out += '\\';
    if (c < 32) {
      char tmp[8];
      snprintf(tmp, sizeof(tmp), "\\u%04x", c);
      out += tmp;
    } else
      out += c;
  }
  return out + '"';
}
struct Json {
  char type = 0;
  string val;
  std::map<string, Json> obj;
  std::vector<Json> list;
  const Json &at(const string &key) const {
    auto it = obj.find(key);
    if (it == obj.end())
      throw std::runtime_error("Missing field " + key);
    return it->second;
  }
  string str() const {
    need(type == '"', "Expected a string");
    return val;
  }
  string get(const string &k) const { return obj.count(k) ? at(k).str() : ""; }
};
struct Parser {
  const string &s;
  size_t pos = 0;
  void ws() {
    while (pos < s.size() && strchr(" \r\n\t", s[pos]))
      pos++;
  }
  bool eat(char c) {
    ws();
    if (pos < s.size() && s[pos] == c) {
      pos++;
      return true;
    }
    return false;
  }
  unsigned hex() {
    unsigned code = 0;
    for (int i = 0; i < 4; i++) {
      int x = s.at(pos++);
      if (x >= '0' && x <= '9')
        x -= '0';
      else {
        x |= 32;
        need(x >= 'a' && x <= 'f', "Bad escape");
        x = x - 'a' + 10;
      }
      code = code * 16 + x;
    }
    return code;
  }
  string quoted() {
    need(eat('"'), "Expected quoted string");
    string ret;
    while (true) {
      unsigned char c = s.at(pos++);
      if (c == '"')
        break;
      need(c >= 32, "Bad character");
      if (c != '\\') {
        ret += c;
        continue;
      }
      c = s.at(pos++);
      if (c == 'u') {
        unsigned x = hex();
        if (x >= 0xd800 && x <= 0xdbff) {
          need(s.substr(pos, 2) == "\\u", "Bad surrogate");
          pos += 2;
          unsigned y = hex();
          need(y >= 0xdc00 && y <= 0xdfff, "Bad surrogate");
          x = 65536 + (x - 0xd800) * 1024 + y - 0xdc00;
        }
        ret += symbol(x);
      } else {
        string keys = "\"\\/bfnrt";
        size_t k = keys.find(c);
        need(k != string::npos, "Invalid escape");
        ret += "\"\\/\b\f\n\r\t"[k];
      }
    }
    for (size_t i = 0; i < ret.size();)
      next(ret, i);
    return ret;
  }
  Json value(int depth) {
    need(depth < 12, "JSON nesting too deep");
    ws();
    Json v;
    v.type = s.at(pos);
    if (eat('{')) {
      if (!eat('}')) {
        do {
          string k = quoted();
          need(eat(':') && !v.obj.count(k), "Invalid or duplicate key");
          v.obj.emplace(k, value(depth + 1));
        } while (eat(','));
        need(eat('}'), "Expected }");
      }
    } else if (eat('[')) {
      if (!eat(']')) {
        do {
          v.list.push_back(value(depth + 1));
        } while (eat(','));
        need(eat(']'), "Expected ]");
      }
    } else if (v.type == '"')
      v.val = quoted();
    else if(v.type=='t' || v.type=='f' || v.type=='n') {
      const char *literal=v.type=='t'?"true":v.type=='f'?"false":"null";
      size_t len=std::strlen(literal);
      need(s.compare(pos,len,literal)==0,"Invalid JSON literal");
      pos+=len;v.type=literal[0]=='n'?'z':'b';v.val=literal;
    }
    else {
      size_t a = pos;
      auto digit = [&] { return pos < s.size() && s[pos] >= '0' && s[pos] <= '9'; };
      if (s[pos] == '-') ++pos;
      need(digit(), "Expected JSON number");
      if (s[pos] == '0') ++pos;
      else while (digit()) ++pos;
      if (pos < s.size() && s[pos] == '.') {
        ++pos; need(digit(), "Invalid fraction");
        while (digit()) ++pos;
      }
      if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
        ++pos;
        if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) ++pos;
        need(digit(), "Invalid exponent");
        while (digit()) ++pos;
      }
      v.val = s.substr(a, pos - a);
      v.type = 'n';
    }
    return v;
  }
  Json parse(char root = '{') {
    need(s.find('\0') == string::npos, "Invalid JSON");
    auto v = value(0);
    ws();
    need(pos == s.size() && v.type == root, "Unexpected JSON root");
    return v;
  }
};
} // namespace util
