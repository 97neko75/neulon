#pragma once
#include "scale056.hpp"

namespace recompute055 {
using namespace neulon;
// Checkpoint one decoder block. Keep its input and output, and rebuild the
// intermediate graph during backward. Parameters remain owned by the model.
inline T block(T x,omni::Layer &layer,int len) {
  std::vector<T> params={layer.q.w,layer.q.b,layer.k.w,layer.k.b,layer.v.w,layer.v.b,
    layer.proj.w,layer.proj.b,layer.gate.w,layer.gate.b,layer.up.w,layer.up.b,
    layer.down.w,layer.down.b};
  auto tmp=layer(x,len);
  auto y=tensor(tmp->n,tmp->d);
  y->x=std::move(tmp->x);
  y->shape=tmp->shape;
  tmp.reset();
  y->inputs={x};
  y->inputs.insert(y->inputs.end(),params.begin(),params.end());
  y->grad=[x,params,&layer,len](const V &g) {
    auto input=tensor(x->n,x->d);input->x=x->x;input->shape=x->shape;
    auto out=layer(input,len);
    // Parameter leaves already hold contributions from other paths.
    LeafSet leaves;
    for(auto p:params) leaves.insert(p.get());
    backward_accumulate(out,g,leaves);
    for(size_t i=0;i<x->g.size();i++) x->g[i]+=input->g[i];
  };
  return y;
}
}
