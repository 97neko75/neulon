#pragma once
// Weight-only symmetric INT8 decoder projections. Activations, accumulation,
// normalization, attention, embeddings and media encoders remain FP32.
namespace infer050 {
struct QuantLinear {
  int input,output;
  std::vector<int8_t> weight; // input-major, same layout as Model::Linear
  V scale;
  const float *bias;
  explicit QuantLinear(const Model::Linear &l)
      :input(l.w->n),output(l.w->d),weight(l.w->x.size()),scale(output),
       bias(l.b->x.data()) {
    V peak(output,0.f);
    for(int i=0;i<input;i++) for(int j=0;j<output;j++) {
      float v=l.w->x[size_t(i)*output+j];
      check(std::isfinite(v));peak[j]=std::max(peak[j],std::abs(v));
    }
    for(int j=0;j<output;j++) {
      float s=peak[j]/127.f;
      if(s==0) s=peak[j]?peak[j]:1.f;
      scale[j]=s;
    }
    for(int i=0;i<input;i++) for(int j=0;j<output;j++) {
      size_t at=size_t(i)*output+j;
      double q=std::round(double(l.w->x[at])/double(scale[j]));
      weight[at]=int8_t(std::clamp(q,-127.,127.));
    }
  }
  size_t bytes() const {return weight.size()+scale.size()*sizeof(float);}
};
struct QuantLayer {
  QuantLinear q,k,v,proj,gate,up,down;
  explicit QuantLayer(const omni::Layer &l)
      :q(l.q),k(l.k),v(l.v),proj(l.proj),gate(l.gate),up(l.up),down(l.down) {}
  size_t bytes() const {
    return q.bytes()+k.bytes()+v.bytes()+proj.bytes()+gate.bytes()+up.bytes()+down.bytes();
  }
};
struct Quant {
  std::vector<QuantLayer> layers;
  QuantLinear head;
  explicit Quant(av16::Decoder &m):head(m.head) {
    layers.reserve(m.blocks.size());
    for(auto &l:m.blocks) layers.emplace_back(l);
  }
  size_t bytes() const {
    size_t n=head.bytes();for(auto &l:layers) n+=l.bytes();return n;
  }
  static size_t estimate(const av16::Decoder &m) {
    auto size=[](const Model::Linear &l) {return l.w->x.size()+l.b->x.size()*sizeof(float);};
    size_t n=size(m.head);
    for(auto &l:m.blocks)
      n+=size(l.q)+size(l.k)+size(l.v)+size(l.proj)+size(l.gate)+size(l.up)+size(l.down);
    return n;
  }
  // Only call after constructing Quant on a private inference-only model.
  // The biases are shared with Quant and must remain resident.
  static void release_fp32(av16::Decoder &m) {
    auto release=[](const Model::Linear &l) {V().swap(l.w->x);};
    release(m.head);
    for(auto &l:m.blocks) {
      release(l.q);release(l.k);release(l.v);release(l.proj);
      release(l.gate);release(l.up);release(l.down);
    }
  }
};
#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("avx2,fma"))) inline __m256 qload8(const int8_t *p) {
  auto bytes=_mm_loadl_epi64(reinterpret_cast<const __m128i *>(p));
  return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
}
template<int R> __attribute__((target("avx2,fma")))
inline void qbatch_avx(const float *x,int row,const QuantLinear &p,float *out) {
  int j=0,k=p.input,d=p.output;
  for(;j+16<=d;j+=16) {
    __m256 a[R],b[R];
    for(int r=0;r<R;r++) a[r]=b[r]=_mm256_setzero_ps();
    for(int i=0;i<k;i++) {
      const int8_t *w=p.weight.data()+size_t(i)*d+j;
      auto w0=qload8(w),w1=qload8(w+8);
      for(int r=0;r<R;r++) {
        auto v=_mm256_set1_ps(x[size_t(row+r)*k+i]);
        a[r]=_mm256_fmadd_ps(v,w0,a[r]);
        b[r]=_mm256_fmadd_ps(v,w1,b[r]);
      }
    }
    auto s0=_mm256_loadu_ps(p.scale.data()+j),s1=_mm256_loadu_ps(p.scale.data()+j+8);
    auto b0=_mm256_loadu_ps(p.bias+j),b1=_mm256_loadu_ps(p.bias+j+8);
    for(int r=0;r<R;r++) {
      float *y=out+size_t(row+r)*d+j;
      _mm256_storeu_ps(y,_mm256_fmadd_ps(a[r],s0,b0));
      _mm256_storeu_ps(y+8,_mm256_fmadd_ps(b[r],s1,b1));
    }
  }
  for(int r=0;r<R;r++) for(int col=j;col<d;col++) {
    float sum=0;
    for(int i=0;i<k;i++) sum+=x[size_t(row+r)*k+i]*float(p.weight[size_t(i)*d+col]);
    out[size_t(row+r)*d+col]=sum*p.scale[col]+p.bias[col];
  }
}
#endif
inline void qbatch_scalar(const float *x,int row,int end,const QuantLinear &p,float *out) {
  int k=p.input,d=p.output;
  for(int r=row;r<end;r++) {
    float *y=out+size_t(r)*d;std::fill_n(y,d,0.f);
    for(int i=0;i<k;i++) {
      float v=x[size_t(r)*k+i];const int8_t *w=p.weight.data()+size_t(i)*d;
      for(int j=0;j<d;j++) y[j]+=v*float(w[j]);
    }
    for(int j=0;j<d;j++) y[j]=y[j]*p.scale[j]+p.bias[j];
  }
}
template<int N> inline void qproject(Pool &pool,const V &x,int rows,
                    const std::array<const QuantLinear *,N> &p,
                    const std::array<float *,N> &out) {
  check(rows>0);
  int k=p[0]->input,d=p[0]->output;
  pool.run(rows*32,k*d,[&](int first,int last) {
    int row=first/32,end=last/32;
    for(int c=0;c<N;c++) {
#if defined(__x86_64__) && defined(__GNUC__)
      if(neulon::cpu::simd) {
        int r=row;
        for(;r+4<=end;r+=4) qbatch_avx<4>(x.data(),r,*p[c],out[c]);
        if(end-r==3) qbatch_avx<3>(x.data(),r,*p[c],out[c]);
        if(end-r==2) qbatch_avx<2>(x.data(),r,*p[c],out[c]);
        if(end-r==1) qbatch_avx<1>(x.data(),r,*p[c],out[c]);
        continue;
      }
#endif
      qbatch_scalar(x.data(),row,end,*p[c],out[c]);
    }
  });
}
} // namespace infer050
