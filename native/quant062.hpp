#pragma once
// Weight-only symmetric INT8 decoder projections. Activations, accumulation,
// normalization, attention, embeddings and media encoders remain FP32.
namespace infer050 {
struct QuantLinear {
  int input,output,bits=8;
  std::vector<int8_t> weight;
  std::vector<uint8_t> nibble;
  V scale;
  const float *bias;
  // Allocate the compressed representation without reading any FP32 weights.
  QuantLinear(const Model::Linear &l,int b)
      :input(l.w->n),output(l.w->d),bits(b),scale(output),bias(l.b->x.data()) {
    check(b==4 || b==8);
    if(b==8) weight.resize(size_t(input)*output);
    else nibble.resize(size_t(input)*((output+1)/2));
  }
  explicit QuantLinear(const Model::Linear &l):QuantLinear(l,8) {encode(l);}
  void encode(const Model::Linear &l) {
    check(l.w->x.size()==size_t(input)*output);
    V peak(output,0.f);
    for(int i=0;i<input;i++) for(int j=0;j<output;j++) {
      float v=l.w->x[size_t(i)*output+j];
      check(std::isfinite(v));peak[j]=std::max(peak[j],std::abs(v));
    }
    int maxq=bits==8?127:7;
    for(int j=0;j<output;j++) {
      float s=peak[j]/float(maxq);
      scale[j]=s?s:(peak[j]?peak[j]:1.f);
    }
    for(int i=0;i<input;i++) for(int j=0;j<output;j++) {
      double q=std::round(double(l.w->x[size_t(i)*output+j])/double(scale[j]));
      int v=int(std::clamp(q,-double(maxq),double(maxq)));
      if(bits==8) weight[size_t(i)*output+j]=int8_t(v);
      else {
        size_t at=size_t(i)*((output+1)/2)+j/2;
        unsigned shift=(j&1)*4;
        nibble[at]=uint8_t((nibble[at]&~(15u<<shift))|((v+8)<<shift));
      }
    }
  }
  int value(int i,int j) const {
    if(bits==8) return int(weight[size_t(i)*output+j]);
    return int((nibble[size_t(i)*((output+1)/2)+j/2]>>((j&1)*4))&15)-8;
  }
  size_t bytes() const {return weight.size()+nibble.size()+scale.size()*sizeof(float);}
};
struct QuantLayer {
  QuantLinear q,k,v,proj,gate,up,down;
  explicit QuantLayer(const omni::Layer &l,int bits=8,bool encode_weights=true)
      :q(l.q,bits),k(l.k,bits),v(l.v,bits),proj(l.proj,bits),gate(l.gate,bits),
       up(l.up,bits),down(l.down,bits) {
    if(encode_weights) {q.encode(l.q);k.encode(l.k);v.encode(l.v);proj.encode(l.proj);
      gate.encode(l.gate);up.encode(l.up);down.encode(l.down);}
  }
  size_t bytes() const {
    return q.bytes()+k.bytes()+v.bytes()+proj.bytes()+gate.bytes()+up.bytes()+down.bytes();
  }
};
struct Quant {
  std::vector<QuantLayer> layers;
  QuantLinear head;
  explicit Quant(av16::Decoder &m,int bits=8,bool encode_weights=true):head(m.head,bits) {
    if(encode_weights) head.encode(m.head);
    layers.reserve(m.blocks.size());
    for(auto &l:m.blocks) layers.emplace_back(l,bits,encode_weights);
  }
  size_t bytes() const {
    size_t n=head.bytes();for(auto &l:layers) n+=l.bytes();return n;
  }
  // Only call on a private inference model after the quantized copy exists.
  static size_t estimate(const av16::Decoder &m) {
    auto bytes=[](const Model::Linear &l) {return size_t(l.w->n)*l.w->d+size_t(l.b->d)*sizeof(float);};
    size_t n=bytes(m.head);
    for(auto &l:m.blocks) n+=bytes(l.q)+bytes(l.k)+bytes(l.v)+bytes(l.proj)+bytes(l.gate)+bytes(l.up)+bytes(l.down);
    return n;
  }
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
// Q4 uses two signed, offset nibbles per byte, with one scale per output.
#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("avx2,fma"))) inline __m256 qload4(const uint8_t *p) {
  uint32_t w;std::memcpy(&w,p,4);
  auto v=_mm_cvtsi32_si128(int(w)),mask=_mm_set1_epi8(15);
  auto lo=_mm_and_si128(v,mask),hi=_mm_and_si128(_mm_srli_epi16(v,4),mask);
  auto inter=_mm_unpacklo_epi8(lo,hi);
  return _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(inter),_mm256_set1_epi32(8)));
}
template<int R> __attribute__((target("avx2,fma")))
inline void q4batch_avx(const float *x,int row,const QuantLinear &p,float *out) {
  int j=0,k=p.input,d=p.output,stride=(d+1)/2;
  for(;j+8<=d;j+=8) {
    __m256 acc[R];for(int r=0;r<R;r++) acc[r]=_mm256_setzero_ps();
    for(int i=0;i<k;i++) {
      auto w=qload4(p.nibble.data()+size_t(i)*stride+j/2);
      for(int r=0;r<R;r++) acc[r]=_mm256_fmadd_ps(_mm256_set1_ps(x[size_t(row+r)*k+i]),w,acc[r]);
    }
    auto sc=_mm256_loadu_ps(p.scale.data()+j),b=_mm256_loadu_ps(p.bias+j);
    for(int r=0;r<R;r++) _mm256_storeu_ps(out+size_t(row+r)*d+j,_mm256_fmadd_ps(acc[r],sc,b));
  }
  for(int r=0;r<R;r++) for(int col=j;col<d;col++) {
    float sum=0;for(int i=0;i<k;i++) sum+=x[size_t(row+r)*k+i]*p.value(i,col);
    out[size_t(row+r)*d+col]=sum*p.scale[col]+p.bias[col];
  }
}
#endif
inline void q4batch_scalar(const float *x,int row,int end,const QuantLinear &p,float *out) {
  for(int r=row;r<end;r++) for(int j=0;j<p.output;j++) {
    float sum=0;for(int i=0;i<p.input;i++) sum+=x[size_t(r)*p.input+i]*p.value(i,j);
    out[size_t(r)*p.output+j]=sum*p.scale[j]+p.bias[j];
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
      if(p[c]->bits==4) {
#if defined(__x86_64__) && defined(__GNUC__)
        if(neulon::cpu::simd) {
          int r=row;
          for(;r+4<=end;r+=4) q4batch_avx<4>(x.data(),r,*p[c],out[c]);
          if(end-r==3) q4batch_avx<3>(x.data(),r,*p[c],out[c]);
          if(end-r==2) q4batch_avx<2>(x.data(),r,*p[c],out[c]);
          if(end-r==1) q4batch_avx<1>(x.data(),r,*p[c],out[c]);
          continue;
        }
#endif
        q4batch_scalar(x.data(),row,end,*p[c],out[c]);continue;
      }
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
