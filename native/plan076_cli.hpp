#pragma once
#include "scale056.hpp"
#include "apps.hpp"
// Estimates array storage, excluding process overhead and temporary allocations.
inline int plan076_cli(const std::vector<string> &a) {
  need(a.size()==7 || a.size()==8,"plan076 PROFILE VOCAB CONTEXT fp32|q8|q4 f32|f16 [PREFILL]");
  auto p=scale056::find(a[2]);need(p,"Unknown profile");
  int v=integer(a[3],260,4096),ctx=integer(a[4],16,8192);
  int chunk=a.size()==8?integer(a[7],1,1024):128;
  string w=a[5],kv=a[6];
  need(w=="fp32" || w=="q8" || w=="q4","Weights must be fp32, q8 or q4");
  need(kv=="f32" || kv=="f16","KV must be f32 or f16");
  uint64_t d=p->width,l=p->layers;
  uint64_t base=scale056::base_params(d,l,v),heads=scale056::head_params(d,2,2,2);
  uint64_t qw=13*l*d*d+d*v,sc=11*l*d+v;
  uint64_t packed=w=="q8"?qw:13*l*d*d/2+d*((v+1)/2);
  uint64_t weights=w=="fp32"?4*(base+heads):4*(base+heads-qw+sc)+packed;
  uint64_t cache=2*l*ctx*d*(kv=="f16"?2:4);
  uint64_t scratch=kv=="f16"?2ull*ctx*(d/p->heads)*4:0;
  uint64_t rope=2ull*ctx*(d/p->heads/2)*4;
  printf("{\"profile\":\"%s\",\"params_estimate\":%llu,\"width\":%d,\"layers\":%d,"
         "\"heads\":%d,\"context\":%d,\"weights\":\"%s\",\"kv\":\"%s\","
         "\"weight_bytes\":%llu,\"kv_bytes\":%llu,\"kv_scratch_bytes\":%llu,"
         "\"rope_bytes\":%llu,\"subtotal_bytes\":%llu,\"training_adam_bytes\":%llu,"
         "\"prefill_chunk\":%d,\"note\":\"excludes prefill workspace, allocator, media and process overhead\"}\n",
    p->name,(unsigned long long)(base+heads),p->width,p->layers,p->heads,ctx,w.c_str(),kv.c_str(),
    (unsigned long long)weights,(unsigned long long)cache,(unsigned long long)scratch,
    (unsigned long long)rope,(unsigned long long)(weights+cache+scratch+rope),
    (unsigned long long)(16*(base+heads)),chunk);
  return 0;
}
