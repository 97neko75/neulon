#pragma once
namespace grow076 {
using namespace real050;
using util::need;
using util::string;
// Append identity-initialized decoder blocks. Existing tensor shapes and
// tokenizer are unchanged. New blocks require further training.
inline void run(const string &source,const string &dest,int layers) {
  need(!util::fs::exists(util::u8(dest)),"Growth output must be a new directory");
  auto old=real050::load(source,true);auto c=old->base->weights->model.c;
  need(layers>c.layers && layers<=26,"Target layers must exceed source and be at most 26");
  c.layers=layers;c.validate();
  budget056::check(scale056::base_params(c.d,c.layers,c.vocab)+
    scale056::head_params(c.d,int(old->images.size()),int(old->audios.size()),int(old->alphabet.size())));
  auto m=std::make_unique<Model50>();
  m->base=std::make_unique<uni20::Session>(old->base->book.side,old->base->book.k);
  m->base->book=old->base->book;m->base->tok=old->base->tok;m->base->flags=old->base->flags;
  m->base->weights=std::make_unique<av16::Session>(c,old->state.seed);
  auto &a=old->base->weights->model;auto &b=m->base->weights->model;
  need(b.params.size()>a.params.size(),"Growth parameter mismatch");
  for(size_t i=0;i<a.params.size();i++) {
    auto src=a.params[i],out=b.params[i];
    need(src->n==out->n && src->d==out->d && src->x.size()==out->x.size(),"Growth tensor mismatch");
    out->x=src->x;
  }
  for(size_t i=a.blocks.size();i<b.blocks.size();i++)
    for(auto l:{b.blocks[i].proj,b.blocks[i].down}) {
      std::fill(l.w->x.begin(),l.w->x.end(),0.f);
      std::fill(l.b->x.begin(),l.b->x.end(),0.f);
    }
  m->images=old->images;m->audios=old->audios;m->alphabet=old->alphabet;m->make_heads();
  need(m->heads->params.size()==old->heads->params.size(),"Growth head mismatch");
  for(size_t i=0;i<m->heads->params.size();i++) {
    need(m->heads->params[i]->x.size()==old->heads->params[i]->x.size(),"Growth head shape mismatch");
    m->heads->params[i]->x=old->heads->params[i]->x;
  }
  m->state=old->state;m->state.completed=0;m->state.steps=0;
  m->state.train_hash=0;m->state.val_hash=0;
  need(util::fs::create_directory(util::u8(dest)),"Cannot create growth directory");
  try {m->save(dest);} catch(...) {
    std::error_code ec;util::fs::remove_all(util::u8(dest),ec);throw;
  }
}
} // namespace grow076
