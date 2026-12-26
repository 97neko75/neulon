#pragma once
// NEULM050 FP32 decoder. Weights, KV and intermediate activations stay in one
// Vulkan storage buffer across tokens. The media prefix is encoded on CPU.
namespace vk064 {
using namespace neulon;
inline bool requested() {
  const char *s=std::getenv("NEULON_VK_RESIDENT");
  if(s && *s && std::strcmp(s,"0") && std::strcmp(s,"1"))
    throw std::runtime_error("NEULON_VK_RESIDENT must be 0 or 1");
  const char *mode=std::getenv("NEULON_INFER");
  return gpu::requested() && (!s || std::strcmp(s,"0")) &&
    (!mode || !*mode || !std::strcmp(mode,"auto") || !std::strcmp(mode,"fast"));
}
#ifdef NEULON_VK
class Stream {
  struct Linear {uint32_t w,b;int n,d;};
  struct Layer {Linear q,k,v,proj,gate,up,down;uint32_t keys,values;};
  gpu::Device device_;
  av16::Decoder &model_;
  int d_,heads_,capacity_,pos_=0;
  uint32_t x_,norm_,q_,mix_,proj_,gate_,up_,down_,logits_,inputs_,zero_;
  size_t words_=0,weight_bytes_=0,kv_bytes_=0;
  std::vector<Layer> layers_;
  Linear head_;
  struct Upload {uint32_t offset;const float *data;size_t count;};
  std::vector<Upload> uploads_;
  static constexpr int chunk=8;
  uint32_t alloc(size_t n) {
    size_t start=(words_+15)&~size_t(15);
    gpu::require(start<=UINT32_MAX && n<=UINT32_MAX-start,"Resident arena offset overflow");
    words_=start+n;return uint32_t(start);
  }
  Linear linear(const Model::Linear &l) {
    size_t n=l.w->x.size(),b=l.b->x.size();
    gpu::require(n==size_t(l.w->n)*l.w->d && b==size_t(l.w->d),"Invalid FP32 projection");
    Linear p{alloc(n),alloc(b),l.w->n,l.w->d};
    uploads_.push_back({p.w,l.w->x.data(),n});uploads_.push_back({p.b,l.b->x.data(),b});
    weight_bytes_+=(n+b)*4;return p;
  }
  void upload(uint32_t offset,const float *p,size_t n) {
    std::memcpy(device_.mapped+offset,p,n*4);device_.uploaded+=n*4;
  }
  void op(uint32_t code,size_t n,std::initializer_list<uint32_t> b,std::initializer_list<uint32_t> p={}) {
    device_.record_batch(code,n,b,p);
  }
  void add_bias(uint32_t target,const Linear &l) {
    op(1,l.d,{target,l.b,target},{uint32_t(l.d)});
  }
  void project(uint32_t input,const Linear &l,uint32_t out) {
    op(0,l.d,{input,l.w,out},{1,uint32_t(l.n),uint32_t(l.d),0,0,0});
    add_bias(out,l);
  }
  void step_record(uint32_t input,int pos) {
    op(1,d_,{input,zero_,x_},{uint32_t(d_)});
    for(auto &l:layers_) {
      uint32_t k=l.keys+uint32_t(size_t(pos)*d_),v=l.values+uint32_t(size_t(pos)*d_);
      op(9,1,{x_,norm_},{uint32_t(d_)});
      project(norm_,l.q,q_);project(norm_,l.k,k);project(norm_,l.v,v);
      op(13,d_/2,{q_,q_},{uint32_t(d_),uint32_t(heads_),1,uint32_t(pos)});
      op(13,d_/2,{k,k},{uint32_t(d_),uint32_t(heads_),1,uint32_t(pos)});
      op(39,heads_,{q_,l.keys,l.values,mix_},{uint32_t(d_),uint32_t(heads_),uint32_t(pos+1)});
      project(mix_,l.proj,proj_);
      op(1,d_,{x_,proj_,x_},{uint32_t(d_)});
      op(9,1,{x_,norm_},{uint32_t(d_)});
      project(norm_,l.gate,gate_);project(norm_,l.up,up_);
      op(6,3*d_,{gate_,up_,gate_});
      project(gate_,l.down,down_);
      op(1,d_,{x_,down_,x_},{uint32_t(d_)});
    }
  }
  void head_record() {
    op(9,1,{x_,norm_},{uint32_t(d_)});project(norm_,head_,logits_);
  }
  T read_logits() {
    auto out=tensor(1,model_.c.vocab);
    std::memcpy(out->x.data(),device_.mapped+logits_,out->x.size()*4);
    device_.downloaded+=out->x.size()*4;return out;
  }
  const float *token_input(int id) {
    check(id>=0 && id<model_.c.vocab);
    return model_.words->x.data()+size_t(id)*d_;
  }
public:
  Stream(av16::Decoder &m,int capacity):model_(m),d_(m.c.d),heads_(m.c.heads),capacity_(capacity) {
    check(capacity>0 && capacity<=infer050::context_limit(m.c.context) && (d_/heads_)%2==0);
    device_.init(gpu::current_mode()==gpu::Mode::Vulkan);
    for(auto &l:m.blocks) {
      Layer p{linear(l.q),linear(l.k),linear(l.v),linear(l.proj),
              linear(l.gate),linear(l.up),linear(l.down),0,0};
      size_t n=size_t(capacity)*d_;
      p.keys=alloc(n);p.values=alloc(n);kv_bytes_+=2*n*4;layers_.push_back(p);
    }
    head_=linear(m.head);
    x_=alloc(d_);norm_=alloc(d_);q_=alloc(d_);mix_=alloc(d_);proj_=alloc(d_);
    gate_=alloc(3*d_);up_=alloc(3*d_);down_=alloc(d_);
    logits_=alloc(m.c.vocab);inputs_=alloc(size_t(chunk)*d_);zero_=alloc(d_);
    gpu::require(words_<=device_.budget/4,"Resident weights and KV exceed NEULON_VK_MEMORY_MB");
    device_.reserve(words_*4);
    for(auto &u:uploads_) upload(u.offset,u.data,u.count);
    uploads_.clear();
    std::fill_n(device_.mapped+zero_,d_,uint32_t(0));
  }
  int position() const {return pos_;}
  int capacity() const {return capacity_;}
  size_t kv_bytes() const {return kv_bytes_;}
  void rewind(int n) {check(n>=0 && n<=pos_);pos_=n;}
  void advance(int id) {
    check(pos_<capacity_);upload(inputs_,token_input(id),d_);
    device_.begin_batch();step_record(inputs_,pos_);device_.end_batch();++pos_;
  }
  T logits() {
    check(pos_>0);device_.begin_batch();head_record();device_.end_batch();return read_logits();
  }
  T token(int id) {
    check(pos_<capacity_);upload(inputs_,token_input(id),d_);
    device_.begin_batch();step_record(inputs_,pos_);head_record();device_.end_batch();++pos_;
    return read_logits();
  }
  T prefill(T prefix,const omni::Ids &ids) {
    check(prefix && prefix->d==d_ && !ids.empty() && prefix->n+int(ids.size())<=capacity_);
    pos_=0;int n=prefix->n+int(ids.size());
    for(int first=0;first<n;first+=chunk) {
      int count=std::min(chunk,n-first);
      for(int j=0;j<count;j++) {
        int i=first+j;
        const float *p=i<prefix->n?prefix->x.data()+size_t(i)*d_:token_input(ids[i-prefix->n]);
        upload(inputs_+uint32_t(j*d_),p,d_);
      }
      device_.begin_batch();
      for(int j=0;j<count;j++) step_record(inputs_+uint32_t(j*d_),first+j);
      if(first+count==n) head_record();
      device_.end_batch();pos_+=count;
    }
    return read_logits();
  }
  std::string stats() const {
    return "{\"backend\":\"vulkan-resident\",\"device\":"+gpu::quote(device_.props.deviceName)+
      ",\"weight_bytes\":"+std::to_string(weight_bytes_)+",\"kv_bytes\":"+std::to_string(kv_bytes_)+
      ",\"arena_bytes\":"+std::to_string(device_.allocation)+",\"dispatches\":"+std::to_string(device_.dispatches)+
      ",\"uploaded_bytes\":"+std::to_string(device_.uploaded)+",\"downloaded_bytes\":"+std::to_string(device_.downloaded)+"}";
  }
};
#else
class Stream {
public:
  Stream(av16::Decoder &,int) {throw std::runtime_error("This build has no Vulkan backend");}
  int position() const {return 0;} int capacity() const {return 0;}
  size_t kv_bytes() const {return 0;}
  void rewind(int) {} void advance(int) {}
  T logits() {return {};} T token(int) {return {};}
  T prefill(T,const omni::Ids &) {return {};}
  std::string stats() const {return "{}";}
};
#endif
} // namespace vk064
