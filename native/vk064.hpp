#pragma once
// NEULM050 FP32 decoder. Weights, KV and intermediate activations stay in one
// Vulkan storage buffer across tokens. The media prefix is encoded on CPU.
namespace vk064 {
using namespace neulon;
struct Counters {
  uint64_t dispatches=0,uploaded=0,downloaded=0;
  double submit_wait_ms=0,host_copy_ms=0;
  uint64_t submissions=0,flushed=0,invalidated=0,pipeline_binds=0,descriptor_binds=0;
};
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
  size_t words_=0,weight_bytes_=0,kv_bytes_=0,host_alignment_=16;
  double host_copy_ms_=0;
  bool profiling_=false,fused_=false,grouped_barriers_=true;
  uint64_t fused_projections_=0,legacy_projections_=0;
  std::vector<Layer> layers_;
  Linear head_;
  struct Upload {uint32_t offset;const float *data;size_t count;};
  std::vector<Upload> uploads_;
  int chunk_=1;
  static int requested_chunk() {
    auto s=std::getenv("NEULON_VK_PREFILL_CHUNK");
    if(!s || !*s) return 32;
    char *end=nullptr;long n=std::strtol(s,&end,10);
    gpu::require(end!=s && !*end && n>=1 && n<=64,"NEULON_VK_PREFILL_CHUNK must be 1..64");
    return int(n);
  }
  uint32_t alloc(size_t n) {
    size_t start=(words_+15)&~size_t(15);
    gpu::require(start<=UINT32_MAX && n<=UINT32_MAX-start,"Resident arena offset overflow");
    words_=start+n;return uint32_t(start);
  }
  // Keep host-accessed regions in separate non-coherent atoms from GPU-written
  // storage. A flush/invalidate may cover the entire atom.
  size_t host_align(size_t n) const {
    size_t rem=n%host_alignment_;
    gpu::require(!rem || host_alignment_-rem<=UINT32_MAX-n,"Resident arena offset overflow");
    return rem?n+(host_alignment_-rem):n;
  }
  uint32_t host_alloc(size_t n) {
    size_t start=host_align(words_);
    gpu::require(start<=UINT32_MAX && n<=UINT32_MAX-start,"Resident arena offset overflow");
    words_=host_align(start+n);return uint32_t(start);
  }
  Linear linear(const Model::Linear &l) {
    size_t n=l.w->x.size(),b=l.b->x.size();
    gpu::require(n==size_t(l.w->n)*l.w->d && b==size_t(l.w->d),"Invalid FP32 projection");
    Linear p{alloc(n),alloc(b),l.w->n,l.w->d};
    uploads_.push_back({p.w,l.w->x.data(),n});uploads_.push_back({p.b,l.b->x.data(),b});
    weight_bytes_+=(n+b)*4;return p;
  }
  void upload(uint32_t offset,const float *p,size_t n) {
    auto start=profiling_?std::chrono::steady_clock::now():std::chrono::steady_clock::time_point{};
    std::memcpy(device_.mapped+offset,p,n*4);device_.uploaded+=n*4;
    device_.host_written(size_t(offset)*4,n*4);
    if(profiling_) host_copy_ms_+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
  }
  void op(uint32_t code,size_t n,std::initializer_list<uint32_t> b,
          std::initializer_list<uint32_t> p={},bool independent=false) {
    device_.record_batch(code,n,b,p,!independent || !grouped_barriers_);
  }
  void add_bias(uint32_t target,const Linear &l,bool independent=false) {
    op(1,l.d,{target,l.b,target},{uint32_t(l.d)},independent);
  }
  void project(uint32_t input,const Linear &l,uint32_t out,bool independent=false) {
    if(fused_) {
      op(41,l.d,{input,l.w,l.b,out},{uint32_t(l.n),0},independent);++fused_projections_;
    } else {
      // The product must be visible to its bias operation.
      op(0,l.d,{input,l.w,out},{1,uint32_t(l.n),uint32_t(l.d),0,0,0});
      add_bias(out,l,independent);++legacy_projections_;
    }
  }
  void project_residual(uint32_t input,const Linear &l,uint32_t scratch,uint32_t residual) {
    if(fused_) {
      op(41,l.d,{input,l.w,l.b,residual,residual},{uint32_t(l.n),1});++fused_projections_;
    } else {
      project(input,l,scratch);
      op(1,l.d,{residual,scratch,residual},{uint32_t(l.d)});
    }
  }
  void step_record(uint32_t input,int pos) {
    op(1,d_,{input,zero_,x_},{uint32_t(d_)});
    for(auto &l:layers_) {
      uint32_t k=l.keys+uint32_t(size_t(pos)*d_),v=l.values+uint32_t(size_t(pos)*d_);
      op(9,1,{x_,norm_},{uint32_t(d_)});
      // Q, K and V write disjoint regions and only read the same input.
      // The last dispatch supplies the visibility barrier for the group.
      project(norm_,l.q,q_,true);project(norm_,l.k,k,true);project(norm_,l.v,v);
      op(13,d_/2,{q_,q_},{uint32_t(d_),uint32_t(heads_),1,uint32_t(pos)},true);
      op(13,d_/2,{k,k},{uint32_t(d_),uint32_t(heads_),1,uint32_t(pos)});
      op(39,heads_,{q_,l.keys,l.values,mix_},{uint32_t(d_),uint32_t(heads_),uint32_t(pos+1)});
      project_residual(mix_,l.proj,proj_,x_);
      op(9,1,{x_,norm_},{uint32_t(d_)});
      project(norm_,l.gate,gate_,true);project(norm_,l.up,up_);
      op(6,3*d_,{gate_,up_,gate_});
      project_residual(gate_,l.down,down_,x_);
    }
  }
  void head_record() {
    op(9,1,{x_,norm_},{uint32_t(d_)});project(norm_,head_,logits_);
  }
  T read_logits() {
    auto out=tensor(1,model_.c.vocab);
    auto start=profiling_?std::chrono::steady_clock::now():std::chrono::steady_clock::time_point{};
    device_.host_read(size_t(logits_)*4,out->x.size()*4);
    std::memcpy(out->x.data(),device_.mapped+logits_,out->x.size()*4);
    device_.downloaded+=out->x.size()*4;
    if(profiling_) host_copy_ms_+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    return out;
  }
  const float *token_input(int id) {
    check(id>=0 && id<model_.c.vocab);
    return model_.words->x.data()+size_t(id)*d_;
  }
public:
  Stream(av16::Decoder &m,int capacity):model_(m),d_(m.c.d),heads_(m.c.heads),capacity_(capacity) {
    check(capacity>0 && capacity<=infer050::context_limit(m.c.context) && (d_/heads_)%2==0);
    device_.init(gpu::current_mode()==gpu::Mode::Vulkan);
    auto sync=std::getenv("NEULON_VK_SYNC");
    gpu::require(!sync || !*sync || !std::strcmp(sync,"range") || !std::strcmp(sync,"whole"),
                 "NEULON_VK_SYNC must be range or whole");
    device_.range_sync=!sync || std::strcmp(sync,"whole")!=0;
    auto mv=std::getenv("NEULON_VK_MATVEC");
    gpu::require(!mv || !*mv || !std::strcmp(mv,"auto") || !std::strcmp(mv,"fused") ||
                 !std::strcmp(mv,"legacy"),"NEULON_VK_MATVEC must be auto, fused or legacy");
    if(!mv || !*mv || std::strcmp(mv,"legacy")) {
      try {device_.enable_matvec();fused_=true;}
      catch(const std::exception &) {if(mv && !std::strcmp(mv,"fused")) throw;}
    }
    auto barriers=std::getenv("NEULON_VK_BARRIERS");
    gpu::require(!barriers || !*barriers || !std::strcmp(barriers,"auto") ||
                 !std::strcmp(barriers,"grouped") || !std::strcmp(barriers,"legacy"),
                 "NEULON_VK_BARRIERS must be auto, grouped or legacy");
    grouped_barriers_=!barriers || !*barriers || std::strcmp(barriers,"legacy")!=0;
    int requested=requested_chunk();
    if(!device_.coherent)
      host_alignment_=std::max(size_t(16),(size_t(device_.props.limits.nonCoherentAtomSize)+3)/4);
    for(auto &l:m.blocks) {
      Layer p{linear(l.q),linear(l.k),linear(l.v),linear(l.proj),
              linear(l.gate),linear(l.up),linear(l.down),0,0};
      size_t n=size_t(capacity)*d_;
      p.keys=alloc(n);p.values=alloc(n);kv_bytes_+=2*n*4;layers_.push_back(p);
    }
    head_=linear(m.head);
    x_=alloc(d_);norm_=alloc(d_);q_=alloc(d_);mix_=alloc(d_);proj_=alloc(d_);
    gate_=alloc(3*d_);up_=alloc(3*d_);down_=alloc(d_);
    logits_=host_alloc(m.c.vocab);zero_=host_alloc(d_);
    size_t aligned=host_align(words_),budget_words=device_.budget/4;
    budget_words-=budget_words%host_alignment_;
    gpu::require(aligned<=budget_words && size_t(d_)<=budget_words-aligned,
                 "Resident weights and KV exceed NEULON_VK_MEMORY_MB");
    chunk_=int(std::min(size_t(requested),(budget_words-aligned)/size_t(d_)));
    inputs_=host_alloc(size_t(chunk_)*d_);
    gpu::require(words_<=budget_words,"Resident weights and KV exceed NEULON_VK_MEMORY_MB");
    device_.reserve(words_*4);
    for(auto &u:uploads_) upload(u.offset,u.data,u.count);
    uploads_.clear();
    std::fill_n(device_.mapped+zero_,d_,uint32_t(0));
    device_.host_written(size_t(zero_)*4,size_t(d_)*4);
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
    for(int first=0;first<n;first+=chunk_) {
      int count=std::min(chunk_,n-first);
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
  void set_profiling(bool enabled) {profiling_=enabled;}
  Counters counters() const {
    return {device_.dispatches,device_.uploaded,device_.downloaded,device_.milliseconds,host_copy_ms_,
            device_.batch_submissions,device_.flushed_bytes,device_.invalidated_bytes,
            device_.pipeline_binds,device_.descriptor_binds};
  }
  std::string stats() const {
    return "{\"backend\":\"vulkan-resident\",\"device\":"+gpu::quote(device_.props.deviceName)+
      ",\"weight_bytes\":"+std::to_string(weight_bytes_)+",\"kv_bytes\":"+std::to_string(kv_bytes_)+
      ",\"arena_bytes\":"+std::to_string(device_.allocation)+",\"dispatches\":"+std::to_string(device_.dispatches)+
      ",\"uploaded_bytes\":"+std::to_string(device_.uploaded)+",\"downloaded_bytes\":"+std::to_string(device_.downloaded)+
      ",\"barriers\":"+gpu::quote(grouped_barriers_?"grouped":"legacy")+
      ",\"resident_barriers\":"+std::to_string(device_.resident_barriers)+
      ",\"deferred_barriers\":"+std::to_string(device_.deferred_barriers)+
      ",\"matvec\":"+gpu::quote(fused_?"fused":"legacy")+
      ",\"fused_projections\":"+std::to_string(fused_projections_)+
      ",\"legacy_projections\":"+std::to_string(legacy_projections_)+
      ",\"prefill_chunk\":"+std::to_string(chunk_)+",\"submissions\":"+std::to_string(device_.batch_submissions)+
      ",\"flushed_bytes\":"+std::to_string(device_.flushed_bytes)+",\"invalidated_bytes\":"+std::to_string(device_.invalidated_bytes)+
      ",\"pipeline_binds\":"+std::to_string(device_.pipeline_binds)+",\"descriptor_binds\":"+std::to_string(device_.descriptor_binds)+"}";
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
  void set_profiling(bool) {}
  Counters counters() const {return {};}
  std::string stats() const {return "{}";}
};
#endif
} // namespace vk064
