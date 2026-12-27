#pragma once
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

// Greedy text decoding only. Candidate order is the original vocabulary order.
namespace sampler067 {
using Ids=std::vector<int>;
inline bool reference() {
  const char *mode=std::getenv("NEULON_SAMPLER");
  if(!mode || !*mode || std::string(mode)=="fast") return false;
  if(std::string(mode)=="reference") return true;
  throw std::runtime_error("NEULON_SAMPLER must be fast or reference");
}
template<class Valid> Ids choices(const std::vector<std::string> &pieces,
                                 const std::string &carry,Valid valid) {
  Ids ids;
  ids.reserve(pieces.size());
  if(carry.empty()) ids.push_back(1);
  for(int id=4;id<int(pieces.size());id++)
    if(!pieces[id].empty() && valid(carry,pieces[id])) ids.push_back(id);
  return ids;
}
// A stable argmax has the same tie behavior as the reference stable sort.
// Check every candidate, including ones after the maximum.
inline int greedy(const std::vector<float> &scores,const Ids &ids) {
  if(ids.empty()) throw std::runtime_error("No valid output token");
  int best=ids[0];
  for(int id:ids) {
    if(!std::isfinite(scores[id])) throw std::runtime_error("Nonfinite logits");
    if(scores[id]>scores[best]) best=id;
  }
  return best;
}
} // namespace sampler067
