#include "main.cpp"
#include <cstdio>
static uni20::Ids reference(const uni20::Tokenizer &t,const std::string &s) {
  auto ids=t.symbols(s);
  for(;;) {
    int best=INT_MAX,a=0,b=0;
    for(size_t i=1;i<ids.size();i++) {
      auto it=t.ranks.find(uni20::pairkey(ids[i-1],ids[i]));
      if(it!=t.ranks.end() && it->second<best) {best=it->second;a=ids[i-1];b=ids[i];}
    }
    if(best==INT_MAX) return ids;
    uni20::Tokenizer::merge(ids,a,b,best);
  }
}
int main() try {
  gpu::current_mode()=gpu::Mode::Cpu;
  data080::Sha256 sha;
  const unsigned char abc[]={'a','b','c'};sha.add(abc,3);
  check(sha.finish()=="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  uni20::Tokenizer tok(8);
  std::vector<uni20::Ids> corpus;
  for(int i=0;i<50;i++) corpus.push_back(uni20::Tokenizer::bytes("你好 hello hello ababab abc abc 世界"));
  tok.fit(corpus,64,true);
  std::mt19937 rng(112);
  const std::vector<std::string> alphabet={"a","b","c"," ","你","好","世","界","é","🙂"};
  for(int i=0;i<500;i++) {
    std::string s;
    for(int n=int(rng()%70);n>0;n--) s+=alphabet[rng()%alphabet.size()];
    check(tok.encode(s)==reference(tok,s));
  }
  real050::Model50 model;
  model.base=std::make_unique<uni20::Session>(64,8);
  model.base->init(16,2,2);model.make_heads();
  auto &params=model.base->weights->model.params;
  LeafSet leaves;for(auto p:params) leaves.insert(p.get());
  std::vector<lang075::Window> block={
    {{101,102,103,104},{2,3,4},{105,106,107}},
    {{110,111,112,113},{3,4,5},{115,116,117}},
    {{120,121,122,123},{2,5},{125,126}}};
  for(bool recompute:{false,true}) {
    model.recompute=recompute;
    for(auto p:params) std::fill(p->g.begin(),p->g.end(),0.f);
    neulon::T logits;
    std::vector<int> batch_labels;
    auto loss=train080::batch_loss(model,block,{0,1,2},logits,batch_labels);
    float batch=loss->x[0];backward_accumulate(loss,V{1.f},leaves);
    std::vector<V> gradients;for(auto p:params) gradients.push_back(p->g);
    loss.reset();logits.reset();
    for(auto p:params) std::fill(p->g.begin(),p->g.end(),0.f);
    float serial=0;int total=8;
    for(auto &w:block) {
      auto out=model.forward(model.image_prefix(nullptr),w.ids,w.take);
      auto l=cross_entropy(out,w.labels);float weight=float(w.labels.size())/total;
      serial+=l->x[0]*weight;backward_accumulate(l,V{weight},leaves);
    }
    check(std::abs(batch-serial)<1e-5f);
    float worst=0;
    for(size_t i=0;i<params.size();i++) for(size_t j=0;j<params[i]->g.size();j++)
      worst=std::max(worst,std::abs(params[i]->g[j]-gradients[i][j]));
    printf("batch080 recompute=%d max_gradient_error=%g\n",int(recompute),double(worst));
    check(worst<2e-4f);
  }
  puts("SHA-256, BPE parity and batched gradients passed.");return 0;
} catch(const std::exception &e) {fprintf(stderr,"%s\n",e.what());return 1;}
