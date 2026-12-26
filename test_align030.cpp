#include "native/util.hpp"
#include "neulon.hpp"
#include "native/contrastive030.hpp"
#include <cstdio>
using namespace neulon;
int main() try {
  std::vector<T> a,b;
  for(int i=0;i<3;i++) {
    auto x=tensor(1,4),y=tensor(1,4);
    for(int j=0;j<4;j++) {x->x[j]=float((i+2)*(j+3)%7-3)*.3f;y->x[j]=float((i+4)*(j+1)%9-4)*.2f;}
    a.push_back(x);b.push_back(y);
  }
  std::vector<align030::Meta> m={{1,1,7},{1,1,8},{1,3,9}};
  auto objective=[&] {
    std::vector<T> u,v;
    for(auto x:a) u.push_back(align030::unit(x));
    for(auto x:b) v.push_back(align030::unit(x));
    return align030::loss(u,v,m,.3f);
  };
  backward(objective());
  float eps=.001f,maxerr=0;
  for(auto &list:{a,b}) for(auto x:list) for(size_t j=0;j<x->x.size();j++) {
    float orig=x->x[j],g=x->g[j];
    x->x[j]=orig+eps;float hi=objective()->x[0];
    x->x[j]=orig-eps;float lo=objective()->x[0];x->x[j]=orig;
    maxerr=std::max(maxerr,std::abs(g-(hi-lo)/(2*eps)));
  }
  check(maxerr<.002f);
  for(auto &v:m) v.text=1;
  auto z=objective();check(std::abs(z->x[0])<1e-6f);backward(z);
  for(auto x:a) for(float g:x->g) check(std::abs(g)<1e-5f);
  printf("contrastive gradient max error %.8f\n",maxerr);return 0;
} catch(const std::exception &e) {fprintf(stderr,"%s\n",e.what());return 1;}
