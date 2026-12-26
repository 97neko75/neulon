#include "native/util.hpp"
#include "neulon.hpp"
#include "native/ctc050.hpp"
#include <cstdio>
using namespace neulon;
int main() try {
  auto x=tensor(6,4);
  for(size_t i=0;i<x->x.size();i++) x->x[i]=float(int(i*7%13)-6)*.13f;
  std::vector<int> labels={1,1,2};
  auto objective=[&] {return ctc050::loss(x,labels);};
  backward(objective());float maxerr=0,eps=.001f;
  for(size_t i=0;i<x->x.size();i++) {
    float a=x->x[i],g=x->g[i];x->x[i]=a+eps;float hi=objective()->x[0];
    x->x[i]=a-eps;float lo=objective()->x[0];x->x[i]=a;
    maxerr=std::max(maxerr,std::abs(g-(hi-lo)/(2*eps)));
  }
  check(maxerr<.0015f);
  auto y=tensor(6,3);int best[]={1,1,0,1,2,2};
  for(int i=0;i<6;i++) y->x[i*3+best[i]]=5;
  int previous=0;std::vector<int> decoded;ctc050::greedy(y,previous,decoded,0,3);
  ctc050::greedy(y,previous,decoded,3,6);
  check(decoded==std::vector<int>({1,1,2}));
  bool rejected=false;try {ctc050::loss(tensor(2,3),{1,1});} catch(...) {rejected=true;}
  check(rejected);printf("CTC gradient max error %.8f\n",maxerr);return 0;
} catch(const std::exception &e) {fprintf(stderr,"%s\n",e.what());return 1;}
