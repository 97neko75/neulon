#include "native/util.hpp"
#include "layers.hpp"
#include <climits>
using namespace neulon;
using File=std::unique_ptr<FILE,int(*)(FILE*)>;
File open_file(const char *path,const char *mode) {return File(util::file(path,mode),fclose);}
int number(const char *s) {return std::atoi(s);}
#include "omni.hpp"
#include "native/recompute055.hpp"
#include <cstdio>
int main() try {
  using namespace neulon;
  Model model(19);
  omni::Layer layer(model,16,2);
  auto x=tensor(4,16);
  V seed(x->x.size());
  for(size_t i=0;i<x->x.size();i++) {
    x->x[i]=std::sin(float(i)*.17f);
    seed[i]=std::cos(float(i)*.11f)*.03f;
  }
  // Reuse the same layer twice to exercise gradient accumulation.
  auto reference=add(layer(x,2),layer(x,2));
  backward_seed(reference,seed);
  std::vector<V> expected;
  for(auto p:model.params) expected.push_back(p->g);
  expected.push_back(x->g);
  reference.reset();
  auto actual=add(layer(x,2),recompute055::block(x,layer,2));
  backward_seed(actual,seed);
  float err=0;
  for(size_t i=0;i<model.params.size();i++)
    for(size_t j=0;j<expected[i].size();j++)
      err=std::max(err,std::abs(expected[i][j]-model.params[i]->g[j]));
  for(size_t j=0;j<x->g.size();j++)
    err=std::max(err,std::abs(expected.back()[j]-x->g[j]));
  check(err<3e-5f);
  check(scale056::base_params(320,16,4096)+scale056::head_params(320,2,2,2)==26894663);
  check(scale056::base_params(64,8,4096)+scale056::head_params(64,2,2,2)==1116743);
  printf("recomputed shared-layer gradient max_error=%.9g\n",err);
  return 0;
} catch(const std::exception &e) {fprintf(stderr,"%s\n",e.what());return 1;}
