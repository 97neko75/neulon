#pragma once
#include <cstdint>
#include <string_view>

namespace scale056 {
// Vocab is the actual tokenizer size, including reserved tokens.
struct Profile {
  const char *name;
  int width, layers, heads, merges;
};
inline constexpr Profile profiles[]={
  {"micro",32,2,4,128},{"small",64,3,4,128},{"1m",96,5,8,128},
  {"s1m",64,8,4,512},{"s3m",128,8,8,1024},{"s8m",192,10,8,1536},
  {"s13m",256,10,8,2048},{"s27m",320,16,8,2281},
  {"s42m",384,18,12,2281},{"s62m",448,20,14,2281},{"s100m",512,26,16,2281}
};
inline const Profile *find(std::string_view name) {
  for(const auto &p:profiles) if(name==p.name) return &p;
  return nullptr;
}
inline uint64_t base_params(int d,int layers,int vocab) {
  uint64_t w=d,l=layers,v=vocab;
  return 13*(l+2)*w*w+(11*l+697)*w+2*v*w+v;
}
inline uint64_t layer_params(int d) {
  uint64_t w=d;return 13*w*w+11*w;
}
inline uint64_t head_params(int d,int images,int audios,int chars) {
  auto at_least_one=[](int n){return n>0?n:1;};
  int ctc=chars+1>2?chars+1:2;
  return uint64_t(81)*d+uint64_t(at_least_one(images)+at_least_one(audios)+ctc)*(d+1);
}
}
