#pragma once
#include "neulon.hpp"
namespace neulon {
inline int volume(const Shape &shape) {
  check(!shape.empty());
  int n = 1;
  for (int d : shape) {
    check(d > 0 && n <= 100000000 / d);
    n *= d;
  }
  return n;
}
inline T tensor(Shape shape) {
  int n = volume(shape);
  auto y = tensor(n / shape.back(), shape.back());
  y->shape = shape;
  return y;
}
inline T reshape(T a, Shape shape) {
  check(volume(shape) == int(a->x.size()));
  auto y = tensor(shape);
  y->x = a->x;
  y->inputs = {a};
  y->grad = [a](const V &g) {
    for (size_t i = 0; i < g.size(); i++)
      a->g[i] += g[i];
  };
  return y;
}
// Right-aligned NumPy-style broadcasting. Repeated indices accumulate
// gradients.
inline T broadcast(T a, T b, bool product = false) {
  auto A = a->shape, B = b->shape;
  auto rank = std::max(A.size(), B.size());
  A.insert(A.begin(), rank - A.size(), 1);
  B.insert(B.begin(), rank - B.size(), 1);
  Shape dims(rank);
  for (size_t j = 0; j < rank; j++) {
    check(A[j] == B[j] || A[j] == 1 || B[j] == 1);
    dims[j] = std::max(A[j], B[j]);
  }
  auto y = tensor(dims);
  y->inputs = {a, b};
  auto each = [=](auto f) {
    for (int i = 0; i < volume(dims); i++) {
      int p = 0, q = 0, r = i, u = 1, v = 1;
      for (int j = int(rank) - 1; j >= 0; j--) {
        int c = r % dims[j];
        r /= dims[j];
        if (A[j] > 1)
          p += c * u;
        if (B[j] > 1)
          q += c * v;
        u *= A[j];
        v *= B[j];
      }
      f(i, p, q);
    }
  };
  std::vector<uint32_t> layout;
  for(size_t j=0;j<rank;j++) {layout.push_back(dims[j]);layout.push_back(A[j]);layout.push_back(B[j]);}
  if(!gpu::run(26,y->x.size(),{gpu::input(a->x),gpu::input(b->x),gpu::output(y->x),gpu::input(layout)},
               {uint32_t(rank),uint32_t(product)}))
  each([&](int i, int p, int q) {
    y->x[i] = product ? a->x[p] * b->x[q] : a->x[p] + b->x[q];
  });
  y->grad = [=](const V &g) {
    bool da=gpu::run(27,a->g.size(),{gpu::input(g),gpu::input(b->x),gpu::inout(a->g),gpu::input(layout)},
      {uint32_t(rank),uint32_t(product),uint32_t(g.size())});
    // For the B gradient the shader needs A in b[1].
    bool db=gpu::run(28,b->g.size(),{gpu::input(g),gpu::input(a->x),gpu::inout(b->g),gpu::input(layout)},
      {uint32_t(rank),uint32_t(product),uint32_t(g.size())});
    if(da && db) return;
    each([&](int i, int p, int q) {
      if(!da) a->g[p] += g[i] * (product ? b->x[q] : 1);
      if(!db) b->g[q] += g[i] * (product ? a->x[p] : 1);
    });
  };
  return y;
}
// NCHW input and OIHW weights, valid cross-correlation.
inline T conv2d(T a, T w, int stride = 1) {
  check(a->shape.size() == 4 && w->shape.size() == 4 && stride > 0);
  auto s = a->shape, t = w->shape;
  int N = s[0], C = s[1], H = s[2], W = s[3], O = t[0], R = t[2], S = t[3];
  check(C == t[1] && R <= H && S <= W);
  int h = (H - R) / stride + 1, d = (W - S) / stride + 1;
  auto y = tensor({N, O, h, d});
  y->inputs = {a, w};
  auto each = [=](auto f) {
    for (int n = 0; n < N; n++)
      for (int o = 0; o < O; o++)
        for (int i = 0; i < h; i++)
          for (int j = 0; j < d; j++)
            for (int c = 0; c < C; c++)
              for (int r = 0; r < R; r++)
                for (int k = 0; k < S; k++)
                  f(((n * O + o) * h + i) * d + j,
                    ((n * C + c) * H + i * stride + r) * W + j * stride + k,
                    ((o * C + c) * R + r) * S + k);
  };
  auto conv_gpu=[=](uint32_t op,size_t count,std::initializer_list<gpu::Buffer> bufs) {
    return gpu::run(op,count,bufs,{uint32_t(N),uint32_t(C),uint32_t(H),uint32_t(W),
      uint32_t(O),uint32_t(R),uint32_t(S),uint32_t(stride)});
  };
  if(!conv_gpu(21,y->x.size(),{gpu::input(a->x),gpu::input(w->x),gpu::output(y->x)}))
    each([&](int i, int p, int q) { y->x[i] += a->x[p] * w->x[q]; });
  y->grad = [=](const V &g) {
    bool da=conv_gpu(22,a->g.size(),{gpu::input(g),gpu::input(w->x),gpu::inout(a->g)});
    bool dw=conv_gpu(23,w->g.size(),{gpu::input(g),gpu::input(a->x),gpu::inout(w->g)});
    if(da && dw) return;
    each([&](int i, int p, int q) {
      if(!da) a->g[p] += g[i] * w->x[q];
      if(!dw) w->g[q] += g[i] * a->x[p];
    });
  };
  return y;
}
inline T pool2d(T a, bool maximum = false) {
  auto s = a->shape;
  check(s.size() == 4);
  int H = s[2], W = s[3];
  auto y = tensor({s[0], s[1], H / 2, W / 2});
  y->inputs = {a};
  bool device=gpu::run(24,y->x.size(),{gpu::input(a->x),gpu::output(y->x)},
                       {uint32_t(H),uint32_t(W),uint32_t(maximum)});
  auto each=[=](auto f) {
    int i=0;
    for(int n=0;n<s[0]*s[1];n++) for(int r=0;r+1<H;r+=2) for(int c=0;c+1<W;c+=2) {
      int p=(n*H+r)*W+c,best=p;
      for(int q:{p,p+1,p+W,p+W+1}) if(a->x[q]>a->x[best]) best=q;
      f(i++,p,best);
    }
  };
  if(!device) each([&](int i,int p,int best) {
    if(maximum) y->x[i]=a->x[best];
    else for(int q:{p,p+1,p+W,p+W+1}) y->x[i]+=a->x[q]*.25f;
  });
  y->grad=[=](const V &g) {
    if(gpu::run(25,g.size(),{gpu::input(a->x),gpu::input(g),gpu::inout(a->g)},
                {uint32_t(H),uint32_t(W),uint32_t(maximum)})) return;
    each([&](int i,int p,int best) {
      if(maximum) a->g[best]+=g[i];
      else for(int q:{p,p+1,p+W,p+W+1}) a->g[q]+=.25f*g[i];
    });
  };
  return y;
}
inline T embedding(T table, std::vector<int> ids) {
  for(int id:ids) check(id>=0 && id<table->n);
  auto y = tensor(int(ids.size()), table->d);
  y->inputs = {table};
  auto each = [ids, table](auto f) {
    int i = 0;
    for (int id : ids) {
      check(id >= 0 && id < table->n);
      for (int j = 0; j < table->d; j++)
        f(i++, id * table->d + j);
    }
  };
  if(!gpu::run(15,y->x.size(),{gpu::input(table->x),gpu::input(ids),gpu::output(y->x)},{uint32_t(table->d)}))
    each([&](int i, int p) { y->x[i] = table->x[p]; });
  y->grad = [=](const V &g) {
    if(gpu::requested()) {
      std::vector<uint32_t> offsets(size_t(table->n)+1),positions(ids.size());
      for(int id:ids) ++offsets[size_t(id)+1];
      for(size_t j=1;j<offsets.size();j++) offsets[j]+=offsets[j-1];
      auto cursor=offsets;
      for(size_t j=0;j<ids.size();j++) positions[cursor[ids[j]]++]=uint32_t(j);
      if(gpu::run(16,table->g.size(),{gpu::input(offsets),gpu::input(positions),gpu::input(g),gpu::inout(table->g)},
                  {uint32_t(table->d)})) return;
    }
    each([&](int i, int p) { table->g[p] += g[i]; });
  };
  return y;
}
inline T norm(T a) {
  int d = a->d;
  auto y = tensor(a->n, d);
  y->inputs = {a};
  auto inverse=[a,d](int p) {
    float m=0,s=0;
    for(int j=0;j<d;j++) m+=a->x[p+j]/d;
    for(int j=0;j<d;j++) {float v=a->x[p+j]-m;s+=v*v/d;}
    return 1/std::sqrt(s+1e-5f);
  };
  bool device=gpu::run(11,a->n,{gpu::input(a->x),gpu::output(y->x)},{uint32_t(d)});
  if(!device) for(int i=0;i<a->n;i++) {
    int p=i*d;float m=0;for(int j=0;j<d;j++) m+=a->x[p+j]/d;
    float inv=inverse(p);
    for(int j=0;j<d;j++) y->x[p+j]=(a->x[p+j]-m)*inv;
  }
  y->grad=[a,d,inverse,z=y->x](const V &g) {
    if(gpu::run(12,a->n,{gpu::input(a->x),gpu::input(g),gpu::inout(a->g)},{uint32_t(d)})) return;
    for(int i=0;i<a->n;i++) {
      int p=i*d;float inv=inverse(p),m=0,s=0;
      for(int j=0;j<d;j++) {m+=g[p+j]/d;s+=g[p+j]*z[p+j]/d;}
      for(int j=0;j<d;j++) a->g[p+j]+=inv*(g[p+j]-m-s*z[p+j]);
    }
  };
  return y;
}
// Rows are packed sequences. Only non-padding keys participate in softmax.
inline T attention_dense(T q, T k, T v, int length, int heads,
                   std::vector<int> lengths, bool causal = false) {
  int n = q->n, d = q->d;
  check(length > 0 && heads > 0 && n % length == 0 && d % heads == 0 &&
        int(lengths.size()) == n / length);
  for (auto x : {k, v})
    check(x->n == n && x->d == d);
  for (int l : lengths)
    check(l > 0 && l <= length);
  int h = d / heads;
  float scale = 1 / std::sqrt(float(h));
  auto y = tensor(n, d);
  y->inputs = {q, k, v};
  V prob(volume({n, heads, length}));
  auto each = [=](auto f) {
    for (int i = 0; i < n; i++)
      for (int b = 0; b < heads; b++) {
        int L = lengths[i / length];
        if (causal)
          L = std::min(L, i % length + 1);
        f((i * heads + b) * length, i * d + b * h,
          (i / length) * length * d + b * h, L);
      }
  };
  bool gpu_forward=gpu::run(17,size_t(n)*heads,{gpu::input(q->x),gpu::input(k->x),
    gpu::input(v->x),gpu::input(lengths),gpu::output(y->x),gpu::inout(prob)},
    {uint32_t(n),uint32_t(d),uint32_t(length),uint32_t(heads),uint32_t(causal)});
  if(!gpu_forward) each([&](int p, int a, int base, int L) {
    float mx = -INFINITY, s = 0;
    for (int j = 0; j < L; j++) {
      float z = 0;
      for (int r = 0; r < h; r++)
        z += q->x[a + r] * k->x[base + j * d + r];
      prob[p + j] = scale * z;
      mx = std::max(mx, prob[p + j]);
    }
    for (int j = 0; j < L; j++)
      s += (prob[p + j] = std::exp(prob[p + j] - mx));
    for (int j = 0; j < L; j++) {
      prob[p + j] /= s;
      for (int r = 0; r < h; r++)
        y->x[a + r] += prob[p + j] * v->x[base + j * d + r];
    }
  });
  y->grad = [=, z = y->x](const V &g) {
    auto args=[&](uint32_t op,V &out) {
      return gpu::run(op,size_t(n)*heads,{gpu::input(q->x),gpu::input(k->x),gpu::input(v->x),
        gpu::input(z),gpu::input(g),gpu::input(prob),gpu::input(lengths),gpu::inout(out)},
        {uint32_t(n),uint32_t(d),uint32_t(length),uint32_t(heads),uint32_t(causal)});
    };
    bool dq=args(18,q->g),dk=args(19,k->g),dv=args(20,v->g);
    if(dq && dk && dv) return;
    each([&](int p, int a, int base, int L) {
      for (int j = 0; j < L; j++) {
        int t = base + j * d;
        float ds = 0;
        for (int r = 0; r < h; r++) {
          ds += g[a + r] * (v->x[t + r] - z[a + r]);
          if(!dv) v->g[t + r] += prob[p + j] * g[a + r];
        }
        ds *= prob[p + j] * scale;
        for (int r = 0; r < h; r++) {
          if(!dq) q->g[a + r] += ds * k->x[t + r];
          if(!dk) k->g[t + r] += ds * q->x[a + r];
        }
      }
    });
  };
  return y;
}
// CPU attention stores two scalars per query/head and reconstructs scores
// during backward. No quadratic probability tensor is retained.
inline T attention_streamed(T q,T k,T v,int length,int heads,
                            const std::vector<int> &lengths,bool causal=false) {
  int n=q->n,d=q->d;
  check(length>0 && heads>0 && n%length==0 && d%heads==0 &&
        k->n==n && v->n==n && k->d==d && v->d==d &&
        int(lengths.size())==n/length);
  for(int l:lengths) check(l>0 && l<=length);
  int h=d/heads;float scale=1/std::sqrt(float(h));
  auto y=tensor(n,d);y->inputs={q,k,v};
  V maxima(size_t(n)*heads),inverse(size_t(n)*heads);
  auto count=[=](int i) {int l=lengths[i/length];return causal?std::min(l,i%length+1):l;};
  long long work=1LL*n*length*d;
  cpu::rows(n*heads,work,[&](int lo,int hi) {
    V scores(length);
    for(int z=lo;z<hi;z++) {
      int i=z/heads,b=z%heads,base=(i/length)*length*d+b*h;
      int a=i*d+b*h,L=count(i);float mx=-INFINITY,sum=0;
      for(int j=0;j<L;j++) {
        scores[j]=scale*cpu::dot(q->x.data()+a,k->x.data()+base+j*d,h);
        mx=std::max(mx,scores[j]);
      }
      for(int j=0;j<L;j++) sum+=(scores[j]=std::exp(scores[j]-mx));
      maxima[z]=mx;inverse[z]=1/sum;
      for(int j=0;j<L;j++)
        cpu::axpy(y->x.data()+a,v->x.data()+base+j*d,scores[j]*inverse[z],h);
    }
  });
  y->grad=[=,zout=y->x](const V &g) {
    // Each (sequence, head) owns disjoint gradient coordinates.
    cpu::rows((n/length)*heads,work,[&](int lo,int hi) {
      for(int z=lo;z<hi;z++) {
        int seq=z/heads,b=z%heads,base=seq*length*d+b*h;
        for(int t=0;t<length;t++) {
          int i=seq*length+t,a=i*d+b*h,row=i*heads+b,L=count(i);
          float gy=cpu::dot(g.data()+a,zout.data()+a,h);
          for(int j=0;j<L;j++) {
            int p=base+j*d;
            float prob=std::exp(scale*cpu::dot(q->x.data()+a,k->x.data()+p,h)-maxima[row])*inverse[row];
            float ds=prob*(cpu::dot(g.data()+a,v->x.data()+p,h)-gy)*scale;
            cpu::axpy(q->g.data()+a,k->x.data()+p,ds,h);
            cpu::axpy(k->g.data()+p,q->x.data()+a,ds,h);
            cpu::axpy(v->g.data()+p,g.data()+a,prob,h);
          }
        }
      }
    });
  };
  return y;
}
inline T attention(T q,T k,T v,int length,int heads,
                   std::vector<int> lengths,bool causal=false) {
  if(length>=64 && gpu::current_mode()!=gpu::Mode::Vulkan &&
     (gpu::current_mode()==gpu::Mode::Cpu || !gpu::requested()))
    return attention_streamed(q,k,v,length,heads,lengths,causal);
  return attention_dense(q,k,v,length,heads,std::move(lengths),causal);
}
struct Block {
  Model::Linear q, k, v, proj, up, down;
  int heads;
  Block(Model &m, int d, int heads)
      : q(m.linear(d, d)), k(m.linear(d, d)), v(m.linear(d, d)),
        proj(m.linear(d, d)), up(m.linear(d, d * 2)), down(m.linear(d * 2, d)),
        heads(heads) {}
  T operator()(T x, int len, const std::vector<int> &lengths,
               bool causal = false) const {
    auto a = norm(x);
    auto residual =
        add(x, proj(attention(q(a), k(a), v(a), len, heads, lengths, causal)));
    return add(residual, down(activate(up(norm(residual)))));
  }
};
} // namespace neulon
