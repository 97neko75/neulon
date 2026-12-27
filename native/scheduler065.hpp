#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

namespace scheduler065 {
using Clock=std::chrono::steady_clock;
using Time=Clock::time_point;
inline double ms(Time start) {
  return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}
// A bounded rolling latency sample. All counters include requests from all workers.
struct Metrics {
  std::atomic<uint64_t> accepted{0},rejected{0},completed{0},cancelled{0},expired{0};
  std::atomic<int> active{0},queued{0};
  int workers=0,queue_limit=0;
  uint64_t kv_budget=0;
  int kv_idle_ms=0;
  std::atomic<uint64_t> kv_evictions{0},kv_released_bytes{0};
  mutable std::mutex mutex;
  std::vector<double> latency;
  size_t cursor=0;
  void observe(double value) {
    std::lock_guard lock(mutex);
    if(latency.size()<1024) latency.push_back(value);
    else {latency[cursor]=value;cursor=(cursor+1)%latency.size();}
  }
  std::string json() const {
    std::vector<double> copy;
    {std::lock_guard lock(mutex);copy=latency;}
    std::sort(copy.begin(),copy.end());
    auto percentile=[&](double p) {
      return copy.empty()?0.:copy[std::min(copy.size()-1,size_t(p*(copy.size()-1)))];
    };
    return "{\"workers\":"+std::to_string(workers)+",\"queue_limit\":"+std::to_string(queue_limit)+
      ",\"kv_budget_bytes\":"+std::to_string(kv_budget)+
      ",\"kv_idle_ms\":"+std::to_string(kv_idle_ms)+
      ",\"kv_evictions\":"+std::to_string(kv_evictions.load())+
      ",\"kv_released_bytes\":"+std::to_string(kv_released_bytes.load())+
      ",\"accepted\":"+std::to_string(accepted.load())+
      ",\"rejected\":"+std::to_string(rejected.load())+",\"completed\":"+std::to_string(completed.load())+
      ",\"cancelled\":"+std::to_string(cancelled.load())+",\"expired\":"+std::to_string(expired.load())+
      ",\"active\":"+std::to_string(active.load())+",\"queued\":"+std::to_string(queued.load())+
      ",\"latency_samples\":"+std::to_string(copy.size())+",\"p50_ms\":"+std::to_string(percentile(.50))+
      ",\"p95_ms\":"+std::to_string(percentile(.95))+",\"p99_ms\":"+std::to_string(percentile(.99))+"}";
  }
};
struct Deadline {
  Time accepted,until;
  const std::atomic<bool> *stopping;
  bool timed_out() const {return Clock::now()>=until;}
  bool stopped() const {return stopping && stopping->load();}
  void shorten(int milliseconds) {
    until=std::min(until,accepted+std::chrono::milliseconds(milliseconds));
  }
};
} // namespace scheduler065
