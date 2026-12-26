#pragma once
#include <algorithm>
#include <cstdint>
#include <queue>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace bpe055 {
// Incremental pair counts. Positions are retained until their token pair changes.
inline uint64_t key(int a,int b) {return (uint64_t(uint32_t(a))<<32)|uint32_t(b);}
template<class Eligible,class Emit>
void fit(const std::vector<std::vector<int>> &samples,int limit,Eligible eligible,Emit emit) {
  struct Link {int id,prev,next;};
  struct Pair {int count=0;std::vector<int> positions;};
  struct Compare {
    bool operator()(const std::pair<int,uint64_t> &a,const std::pair<int,uint64_t> &b) const {
      return a.first!=b.first?a.first<b.first:a.second>b.second;
    }
  };
  std::vector<Link> links;
  std::unordered_map<uint64_t,Pair> pairs;
  std::unordered_set<uint64_t> dirty;
  std::priority_queue<std::pair<int,uint64_t>,std::vector<std::pair<int,uint64_t>>,Compare> heap;
  for(const auto &sample:samples) {
    int start=int(links.size());
    for(size_t i=0;i<sample.size();i++) {
      int p=int(links.size());
      links.push_back({sample[i],i?p-1:-1,i+1<sample.size()?p+1:-1});
    }
    (void)start;
  }
  auto valid=[&](int p) {
    if(p<0 || links[p].id<0 || links[p].next<0) return false;
    int q=links[p].next;
    return links[q].id>=0 && eligible(links[p].id,links[q].id);
  };
  auto add=[&](int p) {
    if(!valid(p)) return;
    auto k=key(links[p].id,links[links[p].next].id);
    auto &v=pairs[k];++v.count;v.positions.push_back(p);dirty.insert(k);
  };
  auto remove=[&](int p) {
    if(!valid(p)) return;
    auto k=key(links[p].id,links[links[p].next].id);
    auto it=pairs.find(k);
    if(it==pairs.end() || it->second.count<=0) throw std::runtime_error("Invalid BPE pair count");
    --it->second.count;dirty.insert(k);
  };
  for(int p=0;p<int(links.size());p++) add(p);
  auto publish=[&] {
    for(auto k:dirty) if(pairs.at(k).count>=2) heap.push({pairs.at(k).count,k});
    dirty.clear();
  };
  publish();
  for(int step=0;step<limit && !heap.empty();) {
    auto [count,k]=heap.top();heap.pop();
    auto it=pairs.find(k);
    if(it==pairs.end() || count!=it->second.count || count<2) continue;
    int a=int(k>>32),b=int(uint32_t(k)),id=emit(a,b);
    auto positions=std::move(it->second.positions);
    std::sort(positions.begin(),positions.end());
    for(int p:positions) {
      if(!valid(p) || key(links[p].id,links[links[p].next].id)!=k) continue;
      int q=links[p].next,prev=links[p].prev,next=links[q].next;
      remove(prev);remove(p);remove(q);
      links[p].id=id;links[p].next=next;
      if(next>=0) links[next].prev=p;
      links[q].id=-1;links[q].next=links[q].prev=-1;
      add(prev);add(p);
    }
    ++step;publish();
  }
}
}
