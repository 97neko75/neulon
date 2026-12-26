// Compare a packed chat batch with equivalent independent backward passes.
#include "main.cpp"
#include <cstdio>
int main() try {
  uni20::Session session(64,8);
  session.init(32,2,4);
  auto &params=session.weights->model.params;
  LeafSet leaves;
  for(auto &p:params) leaves.insert(p.get());
  std::vector<batch056::Item> items;
  for(auto pair:std::vector<std::pair<std::string,std::string>>{{"ab","hi"},{"cd","no"},{"ef","up"},{"gh","ok"}})
    items.push_back(batch056::prepare(session,pair.first,pair.second));
  float worst=0;
  for(bool recompute:{false,true}) {
    for(auto &p:params) std::fill(p->g.begin(),p->g.end(),0.f);
    float expected_loss=0;
    for(auto &item:items) {
      auto loss=batch056::loss(session,{item},recompute);
      expected_loss+=loss->x[0]/items.size();
      backward_accumulate(loss,V{1.f/float(items.size())},leaves);
    }
    std::vector<V> expected;
    for(auto &p:params) {expected.push_back(p->g);std::fill(p->g.begin(),p->g.end(),0.f);}
    auto packed=batch056::loss(session,items,recompute);
    check(std::abs(packed->x[0]-expected_loss)<3e-5f);
    backward_seed(packed,V{1.f});
    for(size_t i=0;i<params.size();i++) for(size_t j=0;j<params[i]->g.size();j++)
      worst=std::max(worst,std::abs(params[i]->g[j]-expected[i][j]));
    check(worst<4e-5f);
  }
  printf("packed batch gradient max_error=%.9g\n",worst);
  return 0;
} catch(const std::exception &e) {fprintf(stderr,"%s\n",e.what());return 1;}
