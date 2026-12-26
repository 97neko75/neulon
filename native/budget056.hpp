#pragma once
#include "scale056.hpp"
#include <charconv>
#include <cstdlib>
#include <stdexcept>
#include <string>
namespace budget056 {
// Admission limit for model weights, gradients and Adam state. Activations,
// dataset and backend allocations require additional memory.
inline uint64_t limit_bytes() {
  const char *s=std::getenv("NEULON_RAM_MB");
  if(!s || !*s) return 0;
  uint64_t mb=0;const char *end=s+std::char_traits<char>::length(s);
  auto result=std::from_chars(s,end,mb);
  if(result.ec!=std::errc{} || result.ptr!=end || mb<16 || mb>1048576)
    throw std::runtime_error("NEULON_RAM_MB must be an integer in 16..1048576");
  return mb*1024*1024;
}
inline void check(uint64_t params,uint64_t bytes_per_parameter=16) {
  uint64_t limit=limit_bytes(),bytes=bytes_per_parameter*params;
  if(limit && bytes>limit)
    throw std::runtime_error("Model resident estimate "+std::to_string(bytes)+
      " bytes exceeds NEULON_RAM_MB budget "+std::to_string(limit)+" bytes");
}
}
