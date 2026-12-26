#include "layers.hpp"
#include <cstdio>
using namespace neulon;
int main() try {
  float worst=0;
  for(int len:{8,128,512}) for(bool causal:{false,true}) {
    int n=len*2,d=32,h=4;
    auto q=tensor(n,d),k=tensor(n,d),v=tensor(n,d);
    for(size_t i=0;i<q->x.size();i++) {
      q->x[i]=std::sin(float(i)*.017f)*.6f;
      k->x[i]=std::cos(float(i)*.023f)*.6f;
      v->x[i]=std::sin(float(i)*.031f)*.4f;
    }
    V seed(size_t(n)*d);
    for(size_t i=0;i<seed.size();i++) seed[i]=std::cos(float(i)*.043f)*.01f;
    std::vector<int> lengths{len,std::max(1,len-7)};
    auto dense=attention_dense(q,k,v,len,h,lengths,causal);
    backward_seed(dense,seed);
    V y=dense->x,qg=q->g,kg=k->g,vg=v->g;
    dense.reset();
    auto stream=attention_streamed(q,k,v,len,h,lengths,causal);
    backward_seed(stream,seed);
    for(size_t i=0;i<y.size();i++) {
      worst=std::max({worst,std::abs(y[i]-stream->x[i]),std::abs(qg[i]-q->g[i]),
                      std::abs(kg[i]-k->g[i]),std::abs(vg[i]-v->g[i])});
    }
    check(worst<4e-5f);
  }
  printf("streamed attention forward/backward max error %.9g\n",worst);
  return 0;
} catch(const std::exception &e) {fprintf(stderr,"%s\n",e.what());return 1;}
