#include "native/sampler070.hpp"
#include <cstdio>
#include <random>
#include <stdexcept>
static void setting(const char *v) {
#ifdef _WIN32
  _putenv_s("NEULON_SAMPLER_CACHE",v);
#else
  setenv("NEULON_SAMPLER_CACHE",v,1);
#endif
}
int main() try {
  std::vector<std::string> pieces(4096);
  std::mt19937 rng(70);
  for(size_t i=4;i<pieces.size();i++) {
    int n=1+rng()%4;
    for(int j=0;j<n;j++) pieces[i].push_back(char(128+rng()%128));
  }
  auto valid=[](const std::string &a,const std::string &b) {
    return (static_cast<unsigned char>(a[0])+static_cast<unsigned char>(b[0]))%7==0;
  };
  setting("1");sampler070::Cache cache;
  for(int i=0;i<4000;i++) {
    std::string carry(1,char(128+(i%200)));
    auto expected=sampler067::choices(pieces,carry,valid);
    auto actual=cache.get(pieces,carry,valid);
    auto repeated=cache.get(pieces,carry,valid);
    if(repeated!=expected || actual!=expected || cache.bytes()>cache.max_bytes || cache.size()>cache.max_entries)
      throw std::runtime_error("Candidate cache mismatch");
  }
  if(!cache.hits || !cache.misses) throw std::runtime_error("Cache was not exercised");
  setting("0");sampler070::Cache disabled;
  for(int i=0;i<3;i++) {
    std::string carry(1,char(0xe4));
    if(disabled.get(pieces,carry,valid)!=sampler067::choices(pieces,carry,valid))
      throw std::runtime_error("Disabled cache mismatch");
  }
  if(disabled.hits || disabled.size()) throw std::runtime_error("Disabled cache retained entries");
  printf("Candidate cache passed hits=%llu misses=%llu bytes=%zu\n",
         (unsigned long long)cache.hits,(unsigned long long)cache.misses,cache.bytes());
  return 0;
} catch(const std::exception &e) {fprintf(stderr,"%s\n",e.what());return 1;}
