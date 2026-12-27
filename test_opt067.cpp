#include "native/sampler067.hpp"
#include "gpu/sync_range.hpp"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <string>
#include <iostream>
#include <cstdio>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

static void check(bool ok,const char *what) {
  if(!ok) throw std::runtime_error(what);
}
template<class F> static void fails(F f,const char *what) {
  try {f();} catch(const std::runtime_error &) {return;}
  throw std::runtime_error(what);
}
static void benchmark() {
  using Clock=std::chrono::steady_clock;
  std::mt19937 rng(67);
  for(int n:{426,4096,32000}) {
    sampler067::Ids ids(n);std::iota(ids.begin(),ids.end(),0);
    std::vector<float> original(n);
    for(float &x:original) x=float(rng()%100000)/1000.f;
    int runs=n==426?1000:n==4096?150:30;
    auto run=[&](bool reference) {
      auto scores=original;uint64_t checksum=0;
      auto start=Clock::now();
      for(int i=0;i<runs;i++) {
        scores[(i*31)%n]+=0.001f;
        int best;
        if(reference) {
          auto sorted=ids;
          for(int id:sorted) check(std::isfinite(scores[id]),"nonfinite score");
          std::stable_sort(sorted.begin(),sorted.end(),[&](int a,int b){return scores[a]>scores[b];});
          best=sorted[0];
        } else best=sampler067::greedy(scores,ids);
        checksum+=best;
      }
      return std::pair<double,uint64_t>{
        std::chrono::duration<double,std::milli>(Clock::now()-start).count(),checksum};
    };
    auto ref=run(true),fast=run(false);
    check(ref.second==fast.second,"benchmark mismatch");
    std::printf("vocab=%d runs=%d reference_ms=%.3f fast_ms=%.3f ratio=%.2fx\n",
                n,runs,ref.first,fast.first,ref.first/fast.first);
  }
}
int main(int argc,char **argv) {
  try {
    using namespace sampler067;
    std::vector<std::string> pieces={"","","","","a","!","","b"};
    auto valid=[](const std::string &carry,const std::string &p) {
      return carry.empty()?p!="!":p=="b";
    };
    check(choices(pieces,"",valid)==Ids({1,4,7}),"initial choices");
    check(choices(pieces,"x",valid)==Ids({7}),"partial choices");
    std::mt19937 rng(67);
    for(int n=1;n<=200;n++) {
      Ids ids(n);std::iota(ids.begin(),ids.end(),0);
      std::shuffle(ids.begin(),ids.end(),rng);
      std::vector<float> scores(n);
      for(auto &x:scores) x=float(int(rng()%13)-6);
      Ids sorted=ids;
      std::stable_sort(sorted.begin(),sorted.end(),[&](int a,int b){return scores[a]>scores[b];});
      check(greedy(scores,ids)==sorted[0],"stable greedy mismatch");
    }
    fails([] {greedy({},{});},"empty candidates accepted");
    fails([] {greedy({2,std::numeric_limits<float>::quiet_NaN()},{0,1});},"NaN accepted");
    fails([] {greedy({std::numeric_limits<float>::infinity()},{0});},"infinity accepted");
    using namespace neulon::gpu::sync067;
    auto r=aligned(65,4,64,200);check(r.begin==64 && r.end==128,"atom alignment");
    r=aligned(195,5,64,200);check(r.begin==192 && r.end==200,"allocation tail");
    r=aligned(0,64,64,200);check(r.begin==0 && r.end==64,"exact alignment");
    r=aligned(10,3,6,20);check(r.begin==6 && r.end==18,"generic alignment");
    fails([] {aligned(199,2,64,200);},"range overflow accepted");
    fails([] {aligned(0,1,0,200);},"zero atom accepted");
    Dirty d;check(d.empty(),"dirty initialization");d.add(70,3);d.add(5,4);d.add(100,2);
    check(!d.empty() && d.begin==5 && d.end==102,"dirty union");
    fails([&] {d.add(std::numeric_limits<size_t>::max(),2);},"dirty overflow accepted");
    d.clear();check(d.empty(),"dirty clear");
    std::cout<<"Sampler and synchronization range checks passed\n";
    if(argc==2 && std::string(argv[1])=="--bench") benchmark();
  } catch(const std::exception &e) {std::cerr<<e.what()<<"\n";return 1;}
}
