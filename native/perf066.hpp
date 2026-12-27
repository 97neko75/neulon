#pragma once
// Model-aware, opt-in calibration for NEULM050 text generation.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace perf066 {
using Clock=std::chrono::steady_clock;
inline double ms(Clock::time_point t) {
  return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}
inline uint64_t hash(const std::string &s,uint64_t h=14695981039346656037ull) {
  for(unsigned char c:s) {h^=c;h*=1099511628211ull;}
  return h;
}
inline std::string env(const char *key) {
  auto p=std::getenv(key);return p?p:"";
}
inline std::string policy_path() {
#ifdef _WIN32
  DWORD n=GetEnvironmentVariableW(L"NEULON_PERF_POLICY",nullptr,0);
  if(!n) return {};
  std::wstring w(n,L'\0');
  DWORD len=GetEnvironmentVariableW(L"NEULON_PERF_POLICY",w.data(),n);
  if(!len || len>=n) return {};
  w.resize(len);return util::utf(w);
#else
  return env("NEULON_PERF_POLICY");
#endif
}
inline int bucket(int n) {
  if(n<1 || n>16384) throw std::runtime_error("Invalid performance shape");
  int b=1;while(b<n) b*=2;return b;
}
inline std::string cpu_id() {
  std::string id="neulon-perf068-v1|" + std::to_string(sizeof(void *)) + "|" +
    std::to_string(neulon::cpu::threads) + "|" + std::to_string(neulon::cpu::simd) +
    "|" + std::to_string(std::thread::hardware_concurrency());
#if defined(__x86_64__) && defined(__GNUC__)
  unsigned a,b,c,d;
  if(__get_cpuid(0,&a,&b,&c,&d)) {
    char vendor[13]{};std::memcpy(vendor,&b,4);std::memcpy(vendor+4,&d,4);std::memcpy(vendor+8,&c,4);
    id+="|"+std::string(vendor);
  }
  if(__get_cpuid(0x80000000,&a,&b,&c,&d) && a>=0x80000004) {
    char brand[49]{};
    for(unsigned i=0;i<3;i++) if(__get_cpuid(0x80000002+i,&a,&b,&c,&d)) {
      std::memcpy(brand+i*16,&a,4);std::memcpy(brand+i*16+4,&b,4);
      std::memcpy(brand+i*16+8,&c,4);std::memcpy(brand+i*16+12,&d,4);
    }
    id+="|"+std::string(brand);
  }
#endif
#ifdef __VERSION__
  id+="|compiler="+std::string(__VERSION__);
#endif
#ifdef __OPTIMIZE__
  id+="|optimized";
#endif
  // Only settings which can change the measured inference path belong here.
  for(auto key:{"NEULON_INFER","NEULON_CONTEXT","NEULON_PREFILL_CHUNK",
                "NEULON_KV_MB","NEULON_KV_REUSE","NEULON_KV_FORMAT","NEULON_MEMORY_PROFILE","NEULON_VK_RESIDENT",
                "NEULON_VK_MEMORY_MB","NEULON_VK_DEVICE","NEULON_SCALAR",
                "NEULON_VK_PREFILL_CHUNK","NEULON_VK_SYNC","NEULON_SAMPLER","NEULON_VK_MATVEC","NEULON_CPU_ATTENTION","NEULON_PREFILL_ATTN","NEULON_SAMPLER_CACHE","NEULON_VK_BARRIERS"})
    id+="|"+std::string(key)+"="+env(key);
  return id;
}
inline uint64_t machine_key() {
  std::string device=gpu::identity();
  return device.empty()?0:hash(cpu_id()+"|"+device);
}
struct Trace {
  Clock::time_point start=Clock::now();
  double prefill_ms=0,first_token_ms=0,decode_ms=0;
  double submit_wait_ms=0,host_copy_ms=0;
  uint64_t dispatches=0,uploaded=0,downloaded=0;
  uint64_t submissions=0,flushed=0,invalidated=0,pipeline_binds=0,descriptor_binds=0;
  int tokens=0;
  std::string backend="cpu";
};
struct Policy {
  uint64_t model=0,machine=0;
  int prompt_bucket=0,limit_bucket=0;
  std::string backend;
};
inline std::string serialize(const Policy &p) {
  std::ostringstream s;s<<"NEULON-PERF-068\n"<<p.model<<" "<<p.machine<<" "
    <<p.prompt_bucket<<" "<<p.limit_bucket<<" "<<p.backend<<"\n";return s.str();
}
inline Policy parse(const std::string &text) {
  std::istringstream s(text);std::string magic,extra;Policy p;
  if(!(s>>magic>>p.model>>p.machine>>p.prompt_bucket>>p.limit_bucket>>p.backend) ||
     magic!="NEULON-PERF-068" || !p.model || !p.machine ||
     p.prompt_bucket<1 || p.prompt_bucket>16384 || p.limit_bucket<1 || p.limit_bucket>512 ||
     bucket(p.prompt_bucket)!=p.prompt_bucket || bucket(p.limit_bucket)!=p.limit_bucket ||
     (p.backend!="cpu" && p.backend!="vulkan") || (s>>extra))
    throw std::runtime_error("Invalid performance policy");
  return p;
}
inline double percentile(std::vector<double> x,double q) {
  if(x.empty()) return 0;
  std::sort(x.begin(),x.end());
  size_t n=std::max<size_t>(1,size_t(std::ceil(q*x.size())));
  if(q==.5 && x.size()%2==0) return (x[x.size()/2-1]+x[x.size()/2])*.5;
  return x[std::min(n,x.size())-1];
}
struct Sample {
  double total=0,prefill=0,first=0,decode=0,wait=0,copy=0;
  uint64_t dispatches=0,uploaded=0,downloaded=0;
  uint64_t submissions=0,flushed=0,invalidated=0,pipeline_binds=0,descriptor_binds=0;
  int tokens=0;
};
inline std::string summary(const std::vector<Sample> &v) {
  if(v.empty()) return "null";
  std::vector<double> total,prefill,first,decode,wait,copy;
  uint64_t dispatches=0,up=0,down=0,submits=0,flushed=0,invalidated=0,pipes=0,sets=0;int tokens=0;
  for(auto &s:v) {
    total.push_back(s.total);prefill.push_back(s.prefill);first.push_back(s.first);
    decode.push_back(s.decode);wait.push_back(s.wait);copy.push_back(s.copy);
    dispatches+=s.dispatches;up+=s.uploaded;down+=s.downloaded;tokens+=s.tokens;
    submits+=s.submissions;flushed+=s.flushed;invalidated+=s.invalidated;
    pipes+=s.pipeline_binds;sets+=s.descriptor_binds;
  }
  double seconds=0;int after_first=0;
  for(auto &s:v) {seconds+=s.decode/1000.;after_first+=std::max(0,s.tokens-1);}
  std::ostringstream s;s<<std::setprecision(8)
    <<"{\"runs\":"<<v.size()<<",\"median_total_ms\":"<<percentile(total,.5)
    <<",\"p95_total_ms\":"<<percentile(total,.95)
    <<",\"median_prefill_ms\":"<<percentile(prefill,.5)
    <<",\"median_first_token_ms\":"<<percentile(first,.5)
    <<",\"median_decode_ms\":"<<percentile(decode,.5)
    <<",\"decode_tokens_per_second\":"<<(seconds>0?after_first/seconds:0)
    <<",\"median_submit_wait_ms\":"<<percentile(wait,.5)
    <<",\"median_host_copy_ms\":"<<percentile(copy,.5)
    <<",\"dispatches\":"<<dispatches<<",\"uploaded_bytes\":"<<up
    <<",\"downloaded_bytes\":"<<down<<",\"generated_tokens\":"<<tokens
    <<",\"submissions\":"<<submits<<",\"flushed_bytes\":"<<flushed
    <<",\"invalidated_bytes\":"<<invalidated<<",\"pipeline_binds\":"<<pipes
    <<",\"descriptor_binds\":"<<sets<<"}";
  return s.str();
}
} // namespace perf066
