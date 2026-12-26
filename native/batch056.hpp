#pragma once
// Equal-length chat examples share a single decoder graph and attention call.
namespace batch056 {
using namespace neulon;
struct Item {std::vector<int> ids,labels,take;};
inline Item prepare(uni20::Session &s,const std::string &question,const std::string &answer) {
  Item item;item.ids={0};
  uni20::append_message(item.ids,{"user",question},s.tok);item.ids.push_back(3);
  item.labels=s.tok.encode(answer);item.labels.push_back(1);
  for(int id:item.labels) {
    item.take.push_back(2+int(item.ids.size())-1);
    item.ids.push_back(id);
  }
  item.ids.pop_back();
  return item;
}
inline uint64_t key(const Item &item) {
  return (uint64_t(item.ids.size())<<32)|uint32_t(item.labels.size());
}
inline T loss(uni20::Session &s,const std::vector<Item> &items,bool recompute) {
  check(!items.empty() && items.size()<=8);
  auto &m=s.weights->model;int len=int(items[0].ids.size())+2;
  check(len<=m.c.context);
  auto prefix=av16::stack({embedding(m.kinds,{1}),embedding(m.kinds,{3})});
  std::vector<T> sequences;std::vector<int> take,labels;
  for(size_t i=0;i<items.size();i++) {
    auto &item=items[i];
    check(key(item)==key(items[0]) && item.take.size()==item.labels.size());
    sequences.push_back(av16::stack({prefix,embedding(m.words,item.ids)}));
    for(int p:item.take) take.push_back(int(i)*len+p);
    labels.insert(labels.end(),item.labels.begin(),item.labels.end());
  }
  auto x=av16::stack(sequences);
  for(auto &layer:m.blocks) x=recompute?recompute055::block(x,layer,len):layer(x,len);
  return cross_entropy(m.head(omni::rms(embedding(x,take))),labels);
}
}
