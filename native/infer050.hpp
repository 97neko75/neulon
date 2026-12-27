#pragma once
// CPU-only, forward-only decoder for NEULM050. Training and Vulkan keep using
// the original tensor graph. Weight layout is identical to Model::Linear.
#include <array>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include "attention068.hpp"
#include "memory076.hpp"

namespace infer050 {
using namespace neulon;

inline bool enabled() {
  const char *mode=std::getenv("NEULON_INFER");
  if(mode && std::strcmp(mode,"reference")==0) return false;
  if(mode && std::strcmp(mode,"auto")!=0 && std::strcmp(mode,"fast")!=0 &&
     std::strcmp(mode,"packed")!=0 && std::strcmp(mode,"int8")!=0 && std::strcmp(mode,"int8-compact")!=0)
    throw std::runtime_error("NEULON_INFER must be auto, fast, packed, int8, int8-compact or reference");
  if(gpu::current_mode()==gpu::Mode::Vulkan) return false;
  if(mode && (std::strcmp(mode,"fast")==0 || std::strcmp(mode,"packed")==0 || std::strcmp(mode,"int8")==0 || std::strcmp(mode,"int8-compact")==0)) return true;
  return gpu::current_mode()!=gpu::Mode::Vulkan && !gpu::requested();
}
// Context extension is opt-in. RoPE is evaluated at absolute positions.
inline int context_limit(int trained) {
  const char *s=std::getenv("NEULON_CONTEXT");
  if(!s || !*s) return trained;
  char *end=nullptr;long n=std::strtol(s,&end,10);
  check(end!=s && !*end && n>=16 && n<=8192);
  return int(n);
}
inline int prefill_chunk_size() {
  const char *s=std::getenv("NEULON_PREFILL_CHUNK");
  if(!s || !*s) return memory076::low()?16:128;
  char *end=nullptr;long n=std::strtol(s,&end,10);
  check(end!=s && !*end && n>=1 && n<=1024);
  return int(n);
}
inline bool wants_packed() {
  const char *mode=std::getenv("NEULON_INFER");
  return mode && std::strcmp(mode,"packed")==0;
}

inline bool wants_int8() {
  const char *mode=std::getenv("NEULON_INFER");
  return mode && std::strcmp(mode,"int8")==0;
}
inline bool wants_compact() {
  const char *mode=std::getenv("NEULON_INFER");
  return mode && std::strcmp(mode,"int8-compact")==0;
}

// Persistent workers split output columns. Each column is accumulated in the
// original input order, avoiding a reduction across workers.
class Pool {
  int count_=1;
  std::vector<std::thread> workers_;
  std::mutex mutex_;
  std::condition_variable start_,done_;
  std::function<void(int)> task_;
  uint64_t generation_=0;
  int remaining_=0,active_=1;
  bool stop_=false;
  void worker(int id) {
    uint64_t seen=0;
    std::unique_lock lock(mutex_);
    for(;;) {
      start_.wait(lock,[&]{return stop_ || generation_!=seen;});
      if(stop_) return;
      seen=generation_;
      if(id>=active_) continue;
      lock.unlock();task_(id);lock.lock();
      if(--remaining_==0) done_.notify_one();
    }
  }
public:
  Pool() {
    int n=std::clamp(neulon::cpu::threads,1,memory076::low() && !std::getenv("NEULON_THREADS")?2:8);
    try {
      workers_.reserve(n-1);
      for(int i=1;i<n;i++) workers_.emplace_back([this,i]{worker(i);});
      count_=n;
    } catch(const std::system_error &) {
      {std::lock_guard lock(mutex_);stop_=true;}
      start_.notify_all();
      for(auto &t:workers_) t.join();
      workers_.clear();stop_=false;
    }
  }
  Pool(const Pool &)=delete;
  Pool &operator=(const Pool &)=delete;
  ~Pool() {
    {std::lock_guard lock(mutex_);stop_=true;}
    start_.notify_all();
    for(auto &t:workers_) t.join();
  }
  int size() const {return count_;}
  // Each participating worker owns one slot. The caller executes slot zero.
  template<class F> void run_workers(int n,F &&fn) {
    check(n>=1 && n<=count_);
    if(n==1) {fn(0);return;}
    auto part=[&](int id) {fn(id);};
    {
      std::lock_guard lock(mutex_);
      task_=part;active_=n;remaining_=n-1;++generation_;
    }
    start_.notify_all();
    part(0);
    std::unique_lock lock(mutex_);
    done_.wait(lock,[&]{return remaining_==0;});
    task_={};
  }
  template<class F> void run(int width,int inner,F &&fn) {
    int blocks=(width+31)/32;
    int n=(int64_t(width)*inner>=200000)?std::min(count_,blocks):1;
    if(n<=1) {fn(0,width);return;}
    run_workers(n,[&](int id) {
      int first=(blocks*id/n)*32;
      int last=std::min(width,(blocks*(id+1)/n)*32);
      fn(first,last);
    });
  }
};

struct Projection {
  const float *weight,*bias;
  float *out;
};
inline Projection view(const Model::Linear &l,V &out) {
  return {l.w->x.data(),l.b->x.data(),out.data()};
}

// Optional transposed FP32 weights for bandwidth-parallel single-token decode.
// The source weights remain intact for prefill, reference inference and saving.
struct PackedLinear {
  int input,output;
  V weight;
  const float *bias;
  explicit PackedLinear(const Model::Linear &l)
      :input(l.w->n),output(l.w->d),weight(l.w->x.size()),bias(l.b->x.data()) {
    constexpr int tile=32;
    for(int i=0;i<input;i+=tile) for(int j=0;j<output;j+=tile)
      for(int a=i;a<std::min(input,i+tile);a++)
        for(int b=j;b<std::min(output,j+tile);b++)
          weight[size_t(b)*input+a]=l.w->x[size_t(a)*output+b];
  }
};
struct PackedLayer {
  PackedLinear q,k,v,proj,gate,up,down;
  explicit PackedLayer(const omni::Layer &l)
      :q(l.q),k(l.k),v(l.v),proj(l.proj),gate(l.gate),up(l.up),down(l.down) {}
};
struct Packed {
  std::vector<PackedLayer> layers;
  PackedLinear head;
  explicit Packed(av16::Decoder &m):head(m.head) {
    layers.reserve(m.blocks.size());
    for(auto &l:m.blocks) layers.emplace_back(l);
  }
};
#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("avx2,fma"))) inline float packed_dot(const float *a,const float *b,int n) {
  __m256 s0=_mm256_setzero_ps(),s1=s0,s2=s0,s3=s0;
  int i=0;
  for(;i+32<=n;i+=32) {
    s0=_mm256_fmadd_ps(_mm256_loadu_ps(a+i),_mm256_loadu_ps(b+i),s0);
    s1=_mm256_fmadd_ps(_mm256_loadu_ps(a+i+8),_mm256_loadu_ps(b+i+8),s1);
    s2=_mm256_fmadd_ps(_mm256_loadu_ps(a+i+16),_mm256_loadu_ps(b+i+16),s2);
    s3=_mm256_fmadd_ps(_mm256_loadu_ps(a+i+24),_mm256_loadu_ps(b+i+24),s3);
  }
  s0=_mm256_add_ps(_mm256_add_ps(s0,s1),_mm256_add_ps(s2,s3));
  for(;i+8<=n;i+=8) s0=_mm256_fmadd_ps(_mm256_loadu_ps(a+i),_mm256_loadu_ps(b+i),s0);
  float lanes[8];_mm256_storeu_ps(lanes,s0);
  float sum=0;for(float v:lanes) sum+=v;
  for(;i<n;i++) sum+=a[i]*b[i];
  return sum;
}
#endif
// Reuse each activation load across the Q/K/V or gate/up projections.
// Four accumulators per projection keep the dependency chains independent.
#if defined(__x86_64__) && defined(__GNUC__)
template<int N> __attribute__((target("avx2,fma")))
inline void packed_dots(const float *x,const std::array<const PackedLinear *,N> &p,
                        int j,float *result) {
  const int n=p[0]->input;
  __m256 acc[N][4];
  const float *w[N];
  for(int c=0;c<N;c++) {
    for(int u=0;u<4;u++) acc[c][u]=_mm256_setzero_ps();
    w[c]=p[c]->weight.data()+size_t(j)*n;
  }
  int i=0;
  for(;i+32<=n;i+=32) {
    for(int u=0;u<4;u++) {
      auto v=_mm256_loadu_ps(x+i+8*u);
      for(int c=0;c<N;c++)
        acc[c][u]=_mm256_fmadd_ps(v,_mm256_loadu_ps(w[c]+i+8*u),acc[c][u]);
    }
  }
  for(int c=0;c<N;c++) {
    auto v=_mm256_add_ps(_mm256_add_ps(acc[c][0],acc[c][1]),_mm256_add_ps(acc[c][2],acc[c][3]));
    int t=i;
    for(;t+8<=n;t+=8)
      v=_mm256_fmadd_ps(_mm256_loadu_ps(x+t),_mm256_loadu_ps(w[c]+t),v);
    float lanes[8];_mm256_storeu_ps(lanes,v);
    float sum=0;for(float lane:lanes) sum+=lane;
    for(;t<n;t++) sum+=x[t]*w[c][t];
    result[c]=sum;
  }
}
#endif
template<int N> inline void packed_project(Pool &pool,const V &x,
                    const std::array<const PackedLinear *,N> &p,const std::array<V *,N> &out) {
  int d=p[0]->output,k=p[0]->input;
  // Single-thread decode avoids a pool rendezvous for every projection.
  for(int j=0;j<d;j++) {
    float sums[N]={};
#if defined(__x86_64__) && defined(__GNUC__)
    if(neulon::cpu::simd) {
      if constexpr(N==1) sums[0]=packed_dot(x.data(),p[0]->weight.data()+size_t(j)*k,k);
      else packed_dots<N>(x.data(),p,j,sums);
    } else
#endif
    {
      for(int c=0;c<N;c++) {
        const float *w=p[c]->weight.data()+size_t(j)*k;
        for(int i=0;i<k;i++) sums[c]+=x[i]*w[i];
      }
    }
    for(int c=0;c<N;c++) (*out[c])[j]=sums[c]+p[c]->bias[j];
  }
}

#if defined(__x86_64__) && defined(__GNUC__)
template<int N> __attribute__((target("avx2,fma")))
inline void project_avx(const float *x,int k,int d,const std::array<Projection,N> &p,
                        int first,int last) {
  // Single-token decoding is memory-bandwidth limited. Avoid a worker
  // rendezvous for every projection and traverse contiguous weight rows.
  for(int c=0;c<N;c++) std::fill(p[c].out+first,p[c].out+last,0.f);
  for(int i=0;i<k;i++) {
    auto v=_mm256_set1_ps(x[i]);
    for(int c=0;c<N;c++) {
      const float *w=p[c].weight+size_t(i)*d+first;
      float *out=p[c].out+first;int width=last-first,j=0;
      for(;j+32<=width;j+=32) {
        _mm256_storeu_ps(out+j,_mm256_fmadd_ps(v,_mm256_loadu_ps(w+j),_mm256_loadu_ps(out+j)));
        _mm256_storeu_ps(out+j+8,_mm256_fmadd_ps(v,_mm256_loadu_ps(w+j+8),_mm256_loadu_ps(out+j+8)));
        _mm256_storeu_ps(out+j+16,_mm256_fmadd_ps(v,_mm256_loadu_ps(w+j+16),_mm256_loadu_ps(out+j+16)));
        _mm256_storeu_ps(out+j+24,_mm256_fmadd_ps(v,_mm256_loadu_ps(w+j+24),_mm256_loadu_ps(out+j+24)));
      }
      for(;j+8<=width;j+=8)
        _mm256_storeu_ps(out+j,_mm256_fmadd_ps(v,_mm256_loadu_ps(w+j),_mm256_loadu_ps(out+j)));
      for(;j<width;j++) out[j]+=x[i]*w[j];
    }
  }
  for(int c=0;c<N;c++) {
    int j=first;
    for(;j+8<=last;j+=8)
      _mm256_storeu_ps(p[c].out+j,
        _mm256_add_ps(_mm256_loadu_ps(p[c].out+j),_mm256_loadu_ps(p[c].bias+j)));
    for(;j<last;j++) p[c].out[j]+=p[c].bias[j];
  }
}
#endif

template<int N> inline void project(Pool &pool,const V &x,int d,
                                    const std::array<Projection,N> &p) {
  const int k=int(x.size());
  auto compute=[&](int first,int last) {
#if defined(__x86_64__) && defined(__GNUC__)
    if(neulon::cpu::simd) {
      project_avx<N>(x.data(),k,d,p,first,last);return;
    }
#endif
    for(int c=0;c<N;c++) {
      std::fill(p[c].out+first,p[c].out+last,0.f);
      for(int i=0;i<k;i++) {
        const float *w=p[c].weight+size_t(i)*d;
        for(int j=first;j<last;j++) p[c].out[j]+=x[i]*w[j];
      }
      for(int j=first;j<last;j++) p[c].out[j]+=p[c].bias[j];
    }
  };
  compute(0,d);
}

#if defined(__x86_64__) && defined(__GNUC__)
template<int R,int N> __attribute__((target("avx2,fma")))
inline void batch_avx(const float *x,int row,int k,int d,const std::array<Projection,N> &p) {
  for(int c=0;c<N;c++) {
    int j=0;
    for(;j+16<=d;j+=16) {
      __m256 acc[R][2];
      for(int r=0;r<R;r++) {acc[r][0]=_mm256_setzero_ps();acc[r][1]=_mm256_setzero_ps();}
      for(int i=0;i<k;i++) {
        const float *w=p[c].weight+size_t(i)*d+j;
        auto w0=_mm256_loadu_ps(w),w1=_mm256_loadu_ps(w+8);
        for(int r=0;r<R;r++) {
          auto v=_mm256_set1_ps(x[size_t(row+r)*k+i]);
          acc[r][0]=_mm256_fmadd_ps(v,w0,acc[r][0]);
          acc[r][1]=_mm256_fmadd_ps(v,w1,acc[r][1]);
        }
      }
      auto b0=_mm256_loadu_ps(p[c].bias+j),b1=_mm256_loadu_ps(p[c].bias+j+8);
      for(int r=0;r<R;r++) {
        float *out=p[c].out+size_t(row+r)*d+j;
        _mm256_storeu_ps(out,_mm256_add_ps(acc[r][0],b0));
        _mm256_storeu_ps(out+8,_mm256_add_ps(acc[r][1],b1));
      }
    }
    for(int r=0;r<R;r++) for(int col=j;col<d;col++) {
      float sum=0;
      for(int i=0;i<k;i++) sum+=x[size_t(row+r)*k+i]*p[c].weight[size_t(i)*d+col];
      p[c].out[size_t(row+r)*d+col]=sum+p[c].bias[col];
    }
  }
}
#endif

// Reuse each weight vector for four prompt positions. No training graph is
// constructed. Workers own disjoint rows of the result.
template<int N> inline void batch_project(Pool &pool,const V &x,int rows,int k,int d,
                                          const std::array<Projection,N> &p) {
  pool.run(rows*32,k*d,[&](int first,int last) {
    int r=first/32,end=last/32;
#if defined(__x86_64__) && defined(__GNUC__)
    if(neulon::cpu::simd) {
      for(;r+6<=end;r+=6) batch_avx<6,N>(x.data(),r,k,d,p);
      if(end-r>=4) {batch_avx<4,N>(x.data(),r,k,d,p);r+=4;}
      if(end-r>=3) {batch_avx<3,N>(x.data(),r,k,d,p);r+=3;}
      if(end-r>=2) {batch_avx<2,N>(x.data(),r,k,d,p);r+=2;}
      if(end-r==1) batch_avx<1,N>(x.data(),r,k,d,p);
      return;
    }
#endif
    for(;r<end;r++) for(int c=0;c<N;c++) {
      float *out=p[c].out+size_t(r)*d;
      std::fill_n(out,d,0.f);
      for(int i=0;i<k;i++) {
        float a=x[size_t(r)*k+i];const float *w=p[c].weight+size_t(i)*d;
        for(int j=0;j<d;j++) out[j]+=a*w[j];
      }
      for(int j=0;j<d;j++) out[j]+=p[c].bias[j];
    }
  });
}

} // namespace infer050
#include "quant062.hpp"
namespace infer050 {

inline void rms(const V &x,V &out) {
  float sum=0;
  for(float v:x) sum+=v*v;
  float inv=1.f/std::sqrt(sum/float(x.size())+1e-5f);
  for(size_t i=0;i<x.size();i++) out[i]=x[i]*inv;
}

class Stream {
  av16::Decoder &m_;
  const Packed *packed_;
  const Quant *quant_;
  int d_,h_,heads_,capacity_,max_capacity_,pos_=0;
  bool fused_attention_=false;
  enum class PrefillAttention {Auto,Parallel,Serial};
  PrefillAttention prefill_attention_=PrefillAttention::Auto;
  uint64_t parallel_rows_=0,serial_rows_=0;
  Pool pool_;
  bool half_=false;
  std::unique_ptr<float[]> keys_,values_;
  std::unique_ptr<uint16_t[]> hkeys_,hvalues_;
  V hk_scratch_,hv_scratch_;
  V x_,norm_,q_,k_,v_,mix_,proj_,gate_,up_,down_,scores_,cos_,sin_;
  float *cache(std::unique_ptr<float[]> &p,int layer,int pos) {
    return p.get()+(size_t(layer)*capacity_+pos)*d_;
  }
  uint16_t *hcache(std::unique_ptr<uint16_t[]> &p,int layer,int pos) {
    return p.get()+(size_t(layer)*capacity_+pos)*d_;
  }
  void store_kv(int layer,int pos,const float *k,const float *v) {
    if(half_) {
      auto a=hcache(hkeys_,layer,pos),b=hcache(hvalues_,layer,pos);
      for(int j=0;j<d_;j++) {a[j]=memory076::half(k[j]);b[j]=memory076::half(v[j]);}
    } else {
      std::copy_n(k,d_,cache(keys_,layer,pos));
      std::copy_n(v,d_,cache(values_,layer,pos));
    }
  }
  void rotate_at(float *x,int pos) {
    const int pairs=h_/2;
    const float *c=cos_.data()+pos*pairs,*s=sin_.data()+pos*pairs;
    for(int head=0;head<heads_;head++) for(int j=0;j<pairs;j++) {
      int i=head*h_+2*j;
      float a=x[i],b=x[i+1];
      x[i]=c[j]*a-s[j]*b;x[i+1]=s[j]*a+c[j]*b;
    }
  }
  void attention_cached(int layer,int pos,const float *q,float *out_all,float *scores) {
    float scale=1.f/std::sqrt(float(h_));
    if(half_) {
      auto k=hcache(hkeys_,layer,0),v=hcache(hvalues_,layer,0);
      for(int head=0;head<heads_;head++) {
        int off=head*h_;
        for(int t=0;t<=pos;t++) {
          memory076::unpack(k+size_t(t)*d_+off,hk_scratch_.data()+size_t(t)*h_,h_,neulon::cpu::simd);
          memory076::unpack(v+size_t(t)*d_+off,hv_scratch_.data()+size_t(t)*h_,h_,neulon::cpu::simd);
        }
#if defined(__x86_64__) && defined(__GNUC__)
        if(fused_attention_) {
          attention068::dispatch(h_,q+off,hk_scratch_.data(),hv_scratch_.data(),h_,
                                 pos+1,scores,out_all+off);
          continue;
        }
#endif
        float mx=-INFINITY,sum=0;
        for(int t=0;t<=pos;t++) {
          scores[t]=neulon::cpu::dot(q+off,hk_scratch_.data()+size_t(t)*h_,h_)*scale;
          mx=std::max(mx,scores[t]);
        }
        for(int t=0;t<=pos;t++) sum+=(scores[t]=std::exp(scores[t]-mx));
        std::fill_n(out_all+off,h_,0.f);
        for(int t=0;t<=pos;t++)
          neulon::cpu::axpy(out_all+off,hv_scratch_.data()+size_t(t)*h_,scores[t]/sum,h_);
      }
      return;
    }
    const float *k=cache(keys_,layer,0),*v=cache(values_,layer,0);
    for(int head=0;head<heads_;head++) {
      int offset=head*h_;float mx=-INFINITY,total=0;
#if defined(__x86_64__) && defined(__GNUC__)
      if(fused_attention_) {
        attention068::dispatch(h_,q+offset,k+offset,v+offset,d_,pos+1,scores,out_all+offset);
        continue;
      }
#endif
      for(int t=0;t<=pos;t++) {
        float z;
#if defined(__x86_64__) && defined(__GNUC__)
        if(neulon::cpu::simd && h_>=32)
          z=packed_dot(q+offset,k+size_t(t)*d_+offset,h_)*scale;
        else
#endif
          z=neulon::cpu::dot(q+offset,k+size_t(t)*d_+offset,h_)*scale;
        scores[t]=z;mx=std::max(mx,z);
      }
      for(int t=0;t<=pos;t++) total+=(scores[t]=std::exp(scores[t]-mx));
      float *out=out_all+offset;
      std::fill(out,out+h_,0.f);
      for(int t=0;t<=pos;t++)
        neulon::cpu::axpy(out,v+size_t(t)*d_+offset,scores[t]/total,h_);
    }
  }
  void attention_at(int layer,int pos,const float *q,const float *key,
                    const float *value,float *out_all) {
    store_kv(layer,pos,key,value);
    attention_cached(layer,pos,q,out_all,scores_.data());
  }
  void step(const float *input) {
    check(pos_<capacity_);
    std::copy_n(input,d_,x_.data());
    for(int layer=0;layer<int(m_.blocks.size());layer++) {
      auto &l=m_.blocks[layer];
      rms(x_,norm_);
      if(quant_) {
        auto &p=quant_->layers[layer];
        qproject<3>(pool_,norm_,1,{&p.q,&p.k,&p.v},{q_.data(),k_.data(),v_.data()});
      } else if(packed_) {
        auto &p=packed_->layers[layer];
        packed_project<3>(pool_,norm_,{&p.q,&p.k,&p.v},{&q_,&k_,&v_});
      } else project<3>(pool_,norm_,d_,{view(l.q,q_),view(l.k,k_),view(l.v,v_)});
      rotate_at(q_.data(),pos_);rotate_at(k_.data(),pos_);
      attention_at(layer,pos_,q_.data(),k_.data(),v_.data(),mix_.data());
      if(quant_) qproject<1>(pool_,mix_,1,{&quant_->layers[layer].proj},{proj_.data()});
      else if(packed_) packed_project<1>(pool_,mix_,{&packed_->layers[layer].proj},{&proj_});
      else project<1>(pool_,mix_,d_,{view(l.proj,proj_)});
      for(int i=0;i<d_;i++) x_[i]+=proj_[i];
      rms(x_,norm_);
      if(quant_) {
        auto &p=quant_->layers[layer];
        qproject<2>(pool_,norm_,1,{&p.gate,&p.up},{gate_.data(),up_.data()});
      } else if(packed_) {
        auto &p=packed_->layers[layer];
        packed_project<2>(pool_,norm_,{&p.gate,&p.up},{&gate_,&up_});
      } else project<2>(pool_,norm_,3*d_,{view(l.gate,gate_),view(l.up,up_)});
      for(int i=0;i<3*d_;i++) {
        float a=gate_[i],sig=1.f/(1.f+std::exp(-a));
        gate_[i]=a*sig*up_[i];
      }
      if(quant_) qproject<1>(pool_,gate_,1,{&quant_->layers[layer].down},{down_.data()});
      else if(packed_) packed_project<1>(pool_,gate_,{&packed_->layers[layer].down},{&down_});
      else project<1>(pool_,gate_,d_,{view(l.down,down_)});
      for(int i=0;i<d_;i++) x_[i]+=down_[i];
    }
    ++pos_;
  }
public:
  int position() const {return pos_;}
  int capacity() const {return capacity_;}
  std::string prefill_stats() const {
    return "{\"parallel_rows\":"+std::to_string(parallel_rows_)+
      ",\"serial_rows\":"+std::to_string(serial_rows_)+
      ",\"workers\":"+std::to_string(pool_.size())+"}";
  }
  size_t kv_bytes() const {
    return size_t(2)*m_.blocks.size()*capacity_*d_*(half_?sizeof(uint16_t):sizeof(float))
      +(hk_scratch_.size()+hv_scratch_.size())*sizeof(float);
  }
  static uint64_t kv_estimate(const av16::Decoder &m,int capacity) {
    bool half=memory076::half_kv();
    return uint64_t(2)*m.blocks.size()*uint64_t(capacity)*m.c.d*(half?2:4)
      +(half?uint64_t(2)*capacity*(m.c.d/m.c.heads)*sizeof(float):0);
  }
  // Rewind only changes the visible length. Later steps overwrite old entries.
  void rewind(int n) {check(n>=0 && n<=pos_);pos_=n;}
  void reserve_capacity(int cap) {
    check(cap>=capacity_ && cap<=max_capacity_);
    if(cap==capacity_) return;
    int old_capacity=capacity_;
    size_t elements=size_t(m_.blocks.size())*cap*d_;
    if(half_) {
      std::unique_ptr<uint16_t[]> k(new uint16_t[elements]),v(new uint16_t[elements]);
      for(size_t l=0;l<m_.blocks.size();l++) {
        std::copy_n(hkeys_.get()+l*capacity_*d_,size_t(pos_)*d_,k.get()+l*cap*d_);
        std::copy_n(hvalues_.get()+l*capacity_*d_,size_t(pos_)*d_,v.get()+l*cap*d_);
      }
      hkeys_=std::move(k);hvalues_=std::move(v);
      hk_scratch_.resize(size_t(cap)*h_);hv_scratch_.resize(size_t(cap)*h_);
    } else {
      std::unique_ptr<float[]> k(new float[elements]),v(new float[elements]);
      for(size_t l=0;l<m_.blocks.size();l++) {
        std::copy_n(keys_.get()+l*capacity_*d_,size_t(pos_)*d_,k.get()+l*cap*d_);
        std::copy_n(values_.get()+l*capacity_*d_,size_t(pos_)*d_,v.get()+l*cap*d_);
      }
      keys_=std::move(k);values_=std::move(v);
    }
    capacity_=cap;
    scores_.resize(cap);cos_.resize(size_t(cap)*h_/2);sin_.resize(cos_.size());
    for(int pos=old_capacity;pos<cap;pos++) for(int j=0;j<h_;j+=2) {
      float angle=pos*std::pow(10000.f,-float(j)/h_);
      cos_[pos*(h_/2)+j/2]=std::cos(angle);sin_[pos*(h_/2)+j/2]=std::sin(angle);
    }
  }
  Stream(av16::Decoder &m,int capacity,const Packed *packed=nullptr,const Quant *quant=nullptr)
      :m_(m),packed_(packed),quant_(quant),d_(m.c.d),h_(m.c.d/m.c.heads),heads_(m.c.heads),
       capacity_(capacity),max_capacity_(context_limit(m.c.context)),x_(d_),norm_(d_),q_(d_),k_(d_),v_(d_),mix_(d_),
       proj_(d_),gate_(3*d_),up_(3*d_),down_(d_) {
    check(capacity>0 && capacity<=max_capacity_ && h_%2==0);
    fused_attention_=attention068::requested(neulon::cpu::simd,h_);
    const char *pa=std::getenv("NEULON_PREFILL_ATTN");
    if(pa && *pa && std::strcmp(pa,"auto")) {
      if(!std::strcmp(pa,"parallel")) prefill_attention_=PrefillAttention::Parallel;
      else if(!std::strcmp(pa,"serial")) prefill_attention_=PrefillAttention::Serial;
      else throw std::runtime_error("NEULON_PREFILL_ATTN must be auto, parallel or serial");
    }
    size_t elements=size_t(m.blocks.size())*capacity*d_;
    half_=memory076::half_kv();
    if(half_) {
      hkeys_.reset(new uint16_t[elements]);hvalues_.reset(new uint16_t[elements]);
      hk_scratch_.resize(size_t(capacity)*h_);hv_scratch_.resize(size_t(capacity)*h_);
    } else {keys_.reset(new float[elements]);values_.reset(new float[elements]);}
    scores_.resize(capacity);cos_.resize(size_t(capacity)*h_/2);sin_.resize(cos_.size());
    for(int pos=0;pos<capacity;pos++) for(int j=0;j<h_;j+=2) {
      float freq=std::pow(10000.f,-float(j)/h_),angle=pos*freq;
      cos_[pos*(h_/2)+j/2]=std::cos(angle);sin_[pos*(h_/2)+j/2]=std::sin(angle);
    }
  }
  void reset(T prefix) {
    check(prefix && prefix->d==d_ && prefix->n<=capacity_);pos_=0;
    for(int i=0;i<prefix->n;i++) step(prefix->x.data()+size_t(i)*d_);
  }
  void advance(int id) {
    check(id>=0 && id<m_.c.vocab);
    step(m_.words->x.data()+size_t(id)*d_);
  }
  struct PrefillWorkspace {
    V x,norm,q,k,v,mix,proj,gate,up,down;
    std::vector<V> attention_scores;
    void resize(size_t count) {
      for(auto *p:{&x,&norm,&q,&k,&v,&mix,&proj,&down}) p->resize(count);
      gate.resize(3*count);up.resize(3*count);
    }
  };
  void prefill_chunk(T prefix,const omni::Ids &ids,int first,int n,PrefillWorkspace &w) {
    w.resize(size_t(n)*d_);
    auto &x=w.x,&norm=w.norm,&q=w.q,&k=w.k,&v=w.v,&mix=w.mix,
         &proj=w.proj,&gate=w.gate,&up=w.up,&down=w.down;
    for(int r=0;r<n;r++) {
      int at=first+r;
      const float *src;
      if(at<prefix->n) src=prefix->x.data()+size_t(at)*d_;
      else {
        int id=ids[at-prefix->n];check(id>=0 && id<m_.c.vocab);
        src=m_.words->x.data()+size_t(id)*d_;
      }
      std::copy_n(src,d_,x.data()+size_t(r)*d_);
    }
    auto batch_rms=[&] {
      for(int r=0;r<n;r++) {
        const float *in=x.data()+size_t(r)*d_;float *out=norm.data()+size_t(r)*d_;
        float sum=0;for(int j=0;j<d_;j++) sum+=in[j]*in[j];
        float inv=1.f/std::sqrt(sum/d_+1e-5f);
        for(int j=0;j<d_;j++) out[j]=in[j]*inv;
      }
    };
    auto pv=[](const Model::Linear &l,V &out) {return view(l,out);};
    for(int layer=0;layer<int(m_.blocks.size());layer++) {
      auto &l=m_.blocks[layer];batch_rms();
      if(quant_) {
        auto &p=quant_->layers[layer];
        qproject<3>(pool_,norm,n,{&p.q,&p.k,&p.v},{q.data(),k.data(),v.data()});
      } else batch_project<3>(pool_,norm,n,d_,d_,{pv(l.q,q),pv(l.k,k),pv(l.v,v)});
      // Populate every KV slot before launching workers. Each query only
      // reads positions up to its own, preserving the causal mask.
      for(int r=0;r<n;r++) {
        rotate_at(q.data()+size_t(r)*d_,first+r);
        rotate_at(k.data()+size_t(r)*d_,first+r);
        store_kv(layer,first+r,k.data()+size_t(r)*d_,v.data()+size_t(r)*d_);
      }
      int workers=std::min(n,pool_.size());
      uint64_t work=uint64_t(n)*uint64_t(first+n)*uint64_t(d_);
      bool parallel=!half_ && workers>1 && prefill_attention_!=PrefillAttention::Serial &&
        (prefill_attention_==PrefillAttention::Parallel || work>=200000);
      if(parallel) {
        w.attention_scores.resize(workers);
        for(auto &score:w.attention_scores) score.resize(first+n);
        pool_.run_workers(workers,[&](int id) {
          int begin=n*id/workers,end=n*(id+1)/workers;
          float *score=w.attention_scores[id].data();
          for(int r=begin;r<end;r++)
            attention_cached(layer,first+r,q.data()+size_t(r)*d_,mix.data()+size_t(r)*d_,score);
        });
        parallel_rows_+=n;
      } else {
        for(int r=0;r<n;r++)
          attention_cached(layer,first+r,q.data()+size_t(r)*d_,mix.data()+size_t(r)*d_,scores_.data());
        serial_rows_+=n;
      }
      if(quant_) qproject<1>(pool_,mix,n,{&quant_->layers[layer].proj},{proj.data()});
      else batch_project<1>(pool_,mix,n,d_,d_,{pv(l.proj,proj)});
      for(size_t j=0;j<x.size();j++) x[j]+=proj[j];
      batch_rms();
      if(quant_) {
        auto &p=quant_->layers[layer];
        qproject<2>(pool_,norm,n,{&p.gate,&p.up},{gate.data(),up.data()});
      } else batch_project<2>(pool_,norm,n,d_,3*d_,{pv(l.gate,gate),pv(l.up,up)});
      for(size_t j=0;j<gate.size();j++) {
        float a=gate[j],sig=1.f/(1.f+std::exp(-a));gate[j]=a*sig*up[j];
      }
      if(quant_) qproject<1>(pool_,gate,n,{&quant_->layers[layer].down},{down.data()});
      else batch_project<1>(pool_,gate,n,3*d_,d_,{pv(l.down,down)});
      for(size_t j=0;j<x.size();j++) x[j]+=down[j];
    }
    std::copy_n(x.data()+size_t(n-1)*d_,d_,x_.data());pos_=first+n;
  }
  T prefill(T prefix,const omni::Ids &ids) {
    check(prefix && prefix->d==d_ && !ids.empty() && prefix->n+int(ids.size())<=capacity_);
    int n=prefix->n+int(ids.size()),chunk=prefill_chunk_size();pos_=0;
    PrefillWorkspace workspace;
    for(int first=0;first<n;first+=chunk)
      prefill_chunk(prefix,ids,first,std::min(chunk,n-first),workspace);
    return logits();
  }
  T logits() {
    check(pos_>0);
    rms(x_,norm_);
    auto out=tensor(1,m_.c.vocab);
    // The output tensor is only a return adapter. The decoder has no graph.
    if(quant_) {
      qproject<1>(pool_,norm_,1,{&quant_->head},{out->x.data()});
    } else if(packed_) {
      // Project directly into the return tensor without copying the logits.
      {
        int first=0,last=m_.c.vocab;
        auto &p=packed_->head;
        for(int j=first;j<last;j++) {
          const float *w=p.weight.data()+size_t(j)*d_;float sum=0;
#if defined(__x86_64__) && defined(__GNUC__)
          if(neulon::cpu::simd) sum=packed_dot(norm_.data(),w,d_);
          else
#endif
            for(int i=0;i<d_;i++) sum+=norm_[i]*w[i];
          out->x[j]=sum+p.bias[j];
        }
      }
    } else project<1>(pool_,norm_,m_.c.vocab,
                      {Projection{m_.head.w->x.data(),m_.head.b->x.data(),out->x.data()}});
    return out;
  }
  T token(int id) {advance(id);return logits();}
};
} // namespace infer050
