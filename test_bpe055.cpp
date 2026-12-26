#include "native/bpe055.hpp"
#include <cstdio>
#include <random>
#include <utility>
#include <map>
using Pairs=std::vector<std::pair<int,int>>;
static Pairs reference(std::vector<std::vector<int>> data,int limit) {
  Pairs out;
  for(int i=0;i<limit;i++) {
    std::map<uint64_t,int> counts;
    for(auto &s:data) for(size_t j=1;j<s.size();j++) ++counts[bpe055::key(s[j-1],s[j])];
    int best=1;uint64_t key=0;
    for(auto [k,n]:counts) if(n>best) {key=k;best=n;}
    if(best<2) break;
    int a=int(key>>32),b=int(uint32_t(key)),id=20+int(out.size());
    out.emplace_back(a,b);
    for(auto &s:data) {
      size_t w=0;
      for(size_t r=0;r<s.size();r++) {
        if(s[r]==a && r+1<s.size() && s[r+1]==b) {s[w++]=id;++r;}
        else s[w++]=s[r];
      }
      s.resize(w);
    }
  }
  return out;
}
int main() try {
  std::mt19937 rng(419);
  for(int t=0;t<200;t++) {
    std::vector<std::vector<int>> data(1+rng()%12);
    for(auto &s:data) for(int n=int(rng()%80);n>0;n--) s.push_back(int(rng()%8));
    Pairs got;
    bpe055::fit(data,40,[](int,int){return true;},[&](int a,int b) {
      int id=20+int(got.size());got.emplace_back(a,b);return id;
    });
    if(got!=reference(data,40)) throw std::runtime_error("BPE mismatch");
  }
  puts("incremental BPE matches reference on 200 randomized corpora");
  return 0;
} catch(const std::exception &e) {fprintf(stderr,"%s\n",e.what());return 1;}
