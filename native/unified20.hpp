#pragma once
// Unified text, image and audio model, NEULM020 / NEULM021 / NEULM030.
#include <unordered_map>
#include <tuple>
#include <queue>
#include <functional>
#include "bpe055.hpp"
#include "budget056.hpp"
#include "checkpoint021.hpp"
#include "trainer_state030.hpp"
namespace uni20 {
using namespace neulon;
using util::need;
using util::string;
using omni::Ids;
using syn17::Book;
using syn17::first_code;
inline uint64_t pairkey(int a,int b) { return (uint64_t(uint32_t(a))<<32)|uint32_t(b); }

struct Tokenizer {
  int base;
  std::vector<string> pieces;
  std::vector<unsigned> alphabet;
  std::unordered_map<unsigned,int> chars;
  std::vector<std::pair<int,int>> merges;
  std::unordered_map<uint64_t,int> ranks;
  explicit Tokenizer(int codes):base(first_code+2*codes) {
    pieces.resize(base+1);
    for(int i=0;i<256;i++) pieces[4+i]=string(1,char(i));
  }
  int system() const { return base; }
  void add_char(unsigned c) {
    need(c>127 && !chars.count(c) && pieces.size()<4096,"Invalid character vocabulary");
    string p=util::symbol(c);
    chars[c]=int(pieces.size());pieces.push_back(std::move(p));alphabet.push_back(c);
  }
  void append(int a,int b) {
    need(a>=4 && b>=4 && a<int(pieces.size()) && b<int(pieces.size()) &&
         !pieces[a].empty() && !pieces[b].empty() &&
         !ranks.count(pairkey(a,b)) && pieces[a].size()+pieces[b].size()<=256 &&
         pieces.size()<4096,"Invalid BPE merge");
    int id=int(pieces.size());ranks[pairkey(a,b)]=id;
    string p=pieces[a]+pieces[b];pieces.push_back(std::move(p));merges.emplace_back(a,b);
  }
  static Ids bytes(const string &s) {
    need(s.size()<=8192,"Text exceeds 8192 bytes");
    for(size_t i=0;i<s.size();) util::next(s,i);
    Ids ids;ids.reserve(s.size());
    for(unsigned char c:s) ids.push_back(4+c);
    return ids;
  }
  Ids symbols(const string &s) const {
    need(s.size()<=8192,"Text exceeds 8192 bytes");
    Ids ids;
    for(size_t i=0;i<s.size();) {
      size_t start=i;unsigned c=util::next(s,i);
      if(c<128) ids.push_back(4+int(c));
      else if(auto it=chars.find(c);it!=chars.end()) ids.push_back(it->second);
      else for(size_t j=start;j<i;j++) ids.push_back(4+(unsigned char)s[j]);
    }
    return ids;
  }
  static void merge(Ids &ids,int a,int b,int id) {
    size_t w=0;
    for(size_t i=0;i<ids.size();i++) {
      if(ids[i]==a && i+1<ids.size() && ids[i+1]==b) {ids[w++]=id; ++i;}
      else ids[w++]=ids[i];
    }
    ids.resize(w);
  }
  static bool raw_byte(int id) {return id>=132 && id<=259;}
  // Merge adjacent pairs by rank, retaining left-to-right order for ties.
  // Tokens added by a merge can only participate in later-ranked merges.
  Ids encode(const string &s) const {
    auto ids=symbols(s);
    if(ids.size()<2 || ranks.empty()) return ids;
    struct Link {int id,prev,next;};
    using Entry=std::pair<int,int>;
    std::priority_queue<Entry,std::vector<Entry>,std::greater<Entry>> heap;
    std::vector<Link> links;links.reserve(ids.size());
    for(int i=0;i<int(ids.size());i++) links.push_back({ids[i],i-1,i+1<int(ids.size())?i+1:-1});
    auto offer=[&](int i) {
      if(i<0 || links[i].id<0 || links[i].next<0) return;
      int j=links[i].next;
      auto it=ranks.find(pairkey(links[i].id,links[j].id));
      if(it!=ranks.end()) heap.emplace(it->second,i);
    };
    for(int i=0;i<int(links.size());i++) offer(i);
    while(!heap.empty()) {
      auto [rank,i]=heap.top();heap.pop();
      if(links[i].id<0 || links[i].next<0) continue;
      int j=links[i].next;
      auto it=ranks.find(pairkey(links[i].id,links[j].id));
      if(it==ranks.end() || it->second!=rank) continue;
      int prev=links[i].prev,next=links[j].next;
      links[i].id=rank;links[i].next=next;
      if(next>=0) links[next].prev=i;
      links[j]={-1,-1,-1};
      offer(prev);offer(i);
    }
    Ids result;result.reserve(ids.size());
    for(int i=0;i>=0;i=links[i].next) result.push_back(links[i].id);
    return result;
  }
  void fit(std::vector<Ids> samples,int limit,bool incremental=false) {
    need(limit>=0 && limit<=3072,"Invalid BPE merge count");
    std::map<unsigned,int> freq;
    std::vector<string> texts;
    for(auto &ids:samples) {
      string text;
      for(int id:ids) text+=char(id-4);
      for(size_t i=0;i<text.size();) {unsigned c=util::next(text,i);if(c>=128) ++freq[c];}
      texts.push_back(std::move(text));
    }
    std::vector<std::pair<unsigned,int>> ordered(freq.begin(),freq.end());
    std::stable_sort(ordered.begin(),ordered.end(),[](auto a,auto b){return a.second>b.second;});
    int capacity=std::min(1536,4096-int(pieces.size())-limit);
    need(capacity>=0,"BPE vocabulary exceeds limit");
    for(int i=0;i<std::min(capacity,int(ordered.size()));i++) add_char(ordered[i].first);
    for(size_t i=0;i<samples.size();i++) samples[i]=symbols(texts[i]);
    if(incremental) {
      bpe055::fit(samples,limit,[&](int a,int b) {
        return !raw_byte(a) && !raw_byte(b) && pieces[a].size()+pieces[b].size()<=256;
      },[&](int a,int b) {
        int id=int(pieces.size());append(a,b);return id;
      });
      return;
    }
    for(int step=0;step<limit;step++) {
      std::unordered_map<uint64_t,int> counts;
      for(auto &ids:samples) for(size_t i=1;i<ids.size();i++) {
        int a=ids[i-1],b=ids[i];
        if(!raw_byte(a) && !raw_byte(b) && pieces[a].size()+pieces[b].size()<=256)
          ++counts[pairkey(a,b)];
      }
      uint64_t best=0;int n=1;
      for(auto [k,v]:counts) if(v>n || (v==n && v>=2 && k<best)) {best=k;n=v;}
      if(n<2) break;
      int a=int(best>>32),b=int(uint32_t(best)),id=int(pieces.size());
      append(a,b);for(auto &ids:samples) merge(ids,a,b,id);
    }
  }
};
// Validate a UTF-8 prefix, reporting the last complete code point boundary.
inline bool prefix(const string &s,size_t &complete) {
  complete=0;
  for(size_t i=0;i<s.size();) {
    unsigned a=(unsigned char)s[i];
    int n=a<128?1:a>=194 && a<=223?2:a>=224 && a<=239?3:a>=240 && a<=244?4:0;
    if(!n || (a<32 && a!=9 && a!=10)) return false;
    for(int j=1;j<n && i+j<s.size();j++) {
      unsigned b=(unsigned char)s[i+j];
      if((b&192)!=128 || (j==1 && ((a==224 && b<160) || (a==237 && b>=160) ||
          (a==240 && b<144) || (a==244 && b>=144)))) return false;
    }
    if(i+n>s.size()) return true;
    i+=n; complete=i;
  }
  return true;
}
struct Message { string role,content; };
inline int role_id(const string &role,const Tokenizer &tok) {
  if(role=="user") return 2;
  if(role=="assistant") return 3;
  if(role=="system") return tok.system();
  throw std::runtime_error("Unknown message role");
}
inline void append_message(Ids &ids,const Message &m,const Tokenizer &tok) {
  need(!m.content.empty(),"Empty message");
  ids.push_back(role_id(m.role,tok));
  auto text=tok.encode(m.content);
  ids.insert(ids.end(),text.begin(),text.end()); ids.push_back(1);
}
inline void validate_messages(const std::vector<Message> &ms,bool training) {
  need(!ms.empty() && ms.size()<=128,"Invalid message count");
  size_t i=ms[0].role=="system"?1:0;
  need(i<ms.size(),"Missing user message");
  for(size_t j=i;j<ms.size();j++)
    need(ms[j].role==((j-i)%2?"assistant":"user"),"Messages must alternate user and assistant");
  need(ms.back().role==(training?"assistant":"user"),"Invalid final role");
}
struct Session {
  Book book;
  Tokenizer tok;
  std::shared_ptr<av16::Session> weights;
  int flags=0;
  bool checksum_verified=false;
  trainstate030::State trainer;
  double best=INFINITY;
  Session(int side,int codes):book(side,codes),tok(codes) {}
  void init(int d,int layers,int heads,uint32_t seed=97) {
    omni::Config c{int(tok.pieces.size()),d,layers,heads,512}; c.validate();
    budget056::check(scale056::base_params(d,layers,c.vocab));
    weights=std::make_unique<av16::Session>(c,seed);
  }
  uint64_t save(const string &path,bool hash_file=false) {
    string tmp=path+".tmp";
    auto f=open_file(tmp.c_str(),"wb+");
    auto put=[&](const void *p,size_t n){need(fwrite(p,1,n,f.get())==n,"Checkpoint write failed");};
    put(trainer.active?"NEULM030":"NEULM021",8); put(&weights->model.c,sizeof(omni::Config));
    int h[]={book.side,book.k,flags,int(tok.merges.size()),int(tok.alphabet.size())}; put(h,sizeof h);
    put(&best,sizeof best);
    for(unsigned c:tok.alphabet) put(&c,4);
    for(auto [a,b]:tok.merges) {put(&a,4);put(&b,4);}
    put(book.img.data(),book.img.size()*4); put(book.aud.data(),book.aud.size()*4);
    weights->state(f.get(),true);
    if(trainer.active) trainstate030::transfer(f.get(),trainer,true);
    uint64_t hash=checkpoint021::seal(f.get(),trainer.active?"NLCRC030":checkpoint021::marker,hash_file);
    need(fclose(f.release())==0,"Checkpoint close failed");
#ifdef _WIN32
    need(MoveFileExW(util::wide(tmp).c_str(),util::wide(path).c_str(),
                     MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH)!=0,"Checkpoint rename failed");
#else
    need(std::rename(tmp.c_str(),path.c_str())==0,"Checkpoint rename failed");
#endif
    return hash;
  }
  static std::unique_ptr<Session> load(const string &path,const uint64_t *expected_hash=nullptr,
                                      bool inference_only=false) {
    auto f=open_file(path.c_str(),"rb"); char magic[8]; omni::Config c{};
    uint64_t hash=0;
    int sealed=checkpoint021::inspect(f.get(),expected_hash?&hash:nullptr);
    if(expected_hash) need(hash==*expected_hash,"050 base and head mismatch");
    auto get=[&](void *p,size_t n){need(fread(p,1,n,f.get())==n,"Truncated unified checkpoint");};
    get(magic,8);
    bool modern=!memcmp(magic,"NEULM021",8), training=!memcmp(magic,"NEULM030",8);
    need(modern || training || !memcmp(magic,"NEULM020",8),"Expected NEULM020, 021 or 030 checkpoint");
    need(sealed==(training?30:modern?21:0),"Missing or unexpected checkpoint checksum");
    get(&c,sizeof c); c.validate(); int h[5]; get(h,sizeof h);
    need(h[2]>=0 && h[2]<=7 && h[3]>=0 && h[3]<=3072 && h[4]>=0 && h[4]<=1536,
         "Invalid checkpoint metadata");
    auto s=std::make_unique<Session>(h[0],h[1]); s->flags=h[2];
    get(&s->best,sizeof s->best); need(!std::isnan(s->best) && s->best>=0,"Invalid validation score");
    for(int i=0;i<h[4];i++) {unsigned ch;get(&ch,4);s->tok.add_char(ch);}
    for(int i=0;i<h[3];i++) {int a,b; get(&a,4);get(&b,4);s->tok.append(a,b);}
    need(int(s->tok.pieces.size())==c.vocab,"Tokenizer vocabulary mismatch");
    for(V *v:{&s->book.img,&s->book.aud}) {
      get(v->data(),v->size()*4);
      for(float x:*v) need(std::isfinite(x) && std::abs(x)<=100,"Invalid codebook");
    }
    {
      // Each trainable value is saved as weight, Adam first and second moment.
      // Reject truncated files before constructing large tensor allocations.
      const uint64_t d=c.d, v=c.vocab, l=c.layers;
      const uint64_t count=13*(l+2)*d*d+(11*l+697)*d+2*v*d+v;
      const auto pos=std::ftell(f.get());
      need(pos>=0 && std::fseek(f.get(),0,SEEK_END)==0,"Checkpoint seek failed");
      const auto end=std::ftell(f.get());
      need(end>=pos && uint64_t(end-pos)>=count*12+8+(sealed?12:0),
           "Truncated checkpoint tensor payload");
      need(std::fseek(f.get(),pos,SEEK_SET)==0,"Checkpoint seek failed");
    }
    budget056::check(scale056::base_params(c.d,c.layers,c.vocab),inference_only?8:16);
    s->weights=std::make_unique<av16::Session>(c,97,inference_only);
    s->weights->state(f.get(),false,false);
    if(training) trainstate030::transfer(f.get(),s->trainer,false);
    checkpoint021::finish(f.get(),sealed);
    s->checksum_verified=sealed!=0;
    return s;
  }
};
struct Options { int max_tokens=64,top_k=24; float temperature=0,top_p=.9f,penalty=1.08f; uint32_t seed=97; };
inline void check_options(const Options &o) {
  need(o.max_tokens>=1 && o.max_tokens<=512 && o.top_k>=1 && o.top_k<=4096 &&
       o.temperature>=0 && o.temperature<=5 && o.top_p>0 && o.top_p<=1 &&
       o.penalty>=1 && o.penalty<=3,"Invalid generation options");
}
inline int choose(const V &scores,std::vector<int> ids,const Options &o,std::mt19937 &rng) {
  need(!ids.empty(),"No valid output token");
  for(int id:ids) need(std::isfinite(scores[id]),"Nonfinite logits");
  std::stable_sort(ids.begin(),ids.end(),[&](int a,int b){return scores[a]>scores[b];});
  if(o.temperature==0) return ids[0];
  ids.resize(std::min(ids.size(),size_t(o.top_k)));
  std::vector<double> w; double sum=0;
  for(int id:ids) {double p=std::exp(double(scores[id]-scores[ids[0]])/o.temperature); w.push_back(p);sum+=p;}
  double acc=0; size_t n=0;
  do {acc+=w[n++];} while(n<w.size() && acc<sum*o.top_p);
  return ids[std::discrete_distribution<int>(w.begin(),w.begin()+n)(rng)];
}
using Callback=int (*)(const char *,void *);
inline int complete(Session &s,const std::vector<Message> &messages,const string &image,
                    const string &audio,const Options &o,string &result,Callback cb,void *user) {
  check_options(o); need(s.flags&1,"Model has no trained text target"); validate_messages(messages,false);
  auto media=av16::media(image,audio);
  std::vector<Ids> chunks;
  for(auto &m:messages) {Ids x;append_message(x,m,s.tok);chunks.push_back(std::move(x));}
  chunks.back().push_back(3);
  int cap=s.weights->model.c.context-media.prefix();
  int first=messages[0].role=="system"?1:0, start=first;
  auto length=[&] {int n=1; for(int i=0;i<int(chunks.size());i++)
      if(i==0 && first || i>=start) n+=int(chunks[i].size()); return n;};
  while(start+1<int(chunks.size()) && length()+o.max_tokens>cap) start+=2;
  need(length()<cap,"Current message and media exceed context");
  Ids ids{0};
  if(first) ids.insert(ids.end(),chunks[0].begin(),chunks[0].end());
  for(int i=start;i<int(chunks.size());i++) ids.insert(ids.end(),chunks[i].begin(),chunks[i].end());
  int limit=std::min(o.max_tokens,cap-int(ids.size()));
  av16::Stream stream(s.weights->model); stream.reset(s.weights->model.prefix(media));
  T logits; for(int id:ids) logits=stream.token(id);
  std::mt19937 rng(o.seed); Ids generated; string carry; result.clear();
  for(int step=0;step<limit;step++) {
    V scores=logits->x;
    std::set<int> recent(generated.end()-std::min(size_t(32),generated.size()),generated.end());
    for(int id:recent) scores[id]=scores[id]>0?scores[id]/o.penalty:scores[id]*o.penalty;
    std::vector<int> choices;
    if(carry.empty()) choices.push_back(1);
    for(int id=4;id<int(s.tok.pieces.size());id++) if(!s.tok.pieces[id].empty()) {
      size_t n=0; if(prefix(carry+s.tok.pieces[id],n)) choices.push_back(id);
    }
    int id=choose(scores,std::move(choices),o,rng);
    if(id==1) return 0;
    generated.push_back(id);
    string bytes=carry+s.tok.pieces[id]; size_t n=0;
    need(prefix(bytes,n),"Invalid UTF-8 token");
    string emit=bytes.substr(0,n); carry=bytes.substr(n);
    result+=emit;
    if(cb && !emit.empty() && cb(emit.c_str(),user)) return 2;
    if(step+1<limit) logits=stream.token(id);
  }
  return 1;
}
inline int render(Session &s,int kind,const string &prompt,const string &image,const string &audio,
                  const string &out,const Options &o,const std::function<bool()> &cancel={}) {
  check_options(o); need(kind==0 || kind==1,"Invalid media kind");
  need(s.flags & (kind?4:2),"Model has no trained target for this modality");
  auto ext=util::u8(out).extension().string();
  for(char &c:ext) if(c>='A' && c<='Z') c+=32;
  need(ext==(kind?".wav":".png") && !util::fs::exists(util::u8(out)),"Expected new PNG or WAV output");
  auto media=av16::media(image,audio);
  Ids ids{0}; append_message(ids,{"user",prompt},s.tok); ids.push_back(3);
  ids.push_back(kind?syn17::audio_tag:syn17::image_tag);
  int count=kind?std::min(o.max_tokens,av16::max_audio_tokens):(s.book.side/8)*(s.book.side/8);
  need(media.prefix()+int(ids.size())+count<=s.weights->model.c.context,"Media request exceeds context");
  av16::Stream stream(s.weights->model);stream.reset(s.weights->model.prefix(media));
  T logits;for(int id:ids) logits=stream.token(id);
  int lo=first_code+(kind?s.book.k:0); Ids codes; std::mt19937 rng(o.seed);
  for(int i=0;i<count;i++) {
    if(cancel && cancel()) throw std::runtime_error("Request cancelled");
    std::vector<int> choices(s.book.k); std::iota(choices.begin(),choices.end(),lo);
    if(kind && i>0) choices.push_back(1);
    int id=choose(logits->x,std::move(choices),o,rng);
    if(id==1) break;
    codes.push_back(id-lo);if(i+1<count) logits=stream.token(id);
  }
  syn17::output(s.book,out,kind!=0,codes);return int(codes.size());
}
} // namespace uni20
