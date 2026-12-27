#pragma once
#include "sampler067.hpp"
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <list>
#include <stdexcept>
#include <string>
#include <vector>

namespace sampler070 {
// Request-local cache for the valid token sets of incomplete UTF-8 sequences.
// A byte prefix and the vocabulary fully determine the candidate set.
class Cache {
  struct Entry {std::string carry;sampler067::Ids ids;size_t bytes;};
  std::list<Entry> entries_;
  sampler067::Ids scratch_;
  size_t bytes_=0;
  bool enabled_;
public:
  static constexpr size_t max_bytes=256*1024,max_entries=128;
  uint64_t hits=0,misses=0;
  Cache() {
    const char *s=std::getenv("NEULON_SAMPLER_CACHE");
    if(!s || !*s || !std::strcmp(s,"1")) enabled_=true;
    else if(!std::strcmp(s,"0")) enabled_=false;
    else throw std::runtime_error("NEULON_SAMPLER_CACHE must be 0 or 1");
  }
  template<class Valid>
  const sampler067::Ids &get(const std::vector<std::string> &pieces,
                             const std::string &carry,Valid valid) {
    // One Cache must be used with one immutable vocabulary and validator.
    if(enabled_) {
      for(auto it=entries_.begin();it!=entries_.end();++it) if(it->carry==carry) {
        ++hits;entries_.splice(entries_.begin(),entries_,it);
        return entries_.front().ids;
      }
    }
    ++misses;
    auto ids=sampler067::choices(pieces,carry,valid);
    size_t bytes=sizeof(Entry)+carry.size()+ids.size()*sizeof(int);
    if(!enabled_ || carry.empty() || carry.size()>3 || bytes>max_bytes) {
      scratch_=std::move(ids);return scratch_;
    }
    // choices() reserves the whole vocabulary. Store only the actual entries.
    sampler067::Ids compact(ids.begin(),ids.end());
    while(!entries_.empty() && (entries_.size()>=max_entries || bytes_+bytes>max_bytes)) {
      bytes_-=entries_.back().bytes;entries_.pop_back();
    }
    entries_.push_front({carry,std::move(compact),bytes});bytes_+=bytes;
    return entries_.front().ids;
  }
  size_t size() const {return entries_.size();}
  size_t bytes() const {return bytes_;}
};
} // namespace sampler070
