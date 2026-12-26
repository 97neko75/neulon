#pragma once
#include <chrono>
#include <sstream>
namespace gpucheck {
using namespace neulon;
struct Sample {std::string name;V values;};
inline std::vector<Sample> snapshot() {
  std::mt19937 rng(404);
  auto random=[&](Shape shape) {
    auto t=tensor(shape);
    for(float &v:t->x) v=std::uniform_real_distribution<float>(-.7f,.7f)(rng);
    return t;
  };
  std::vector<Sample> results;
  auto save=[&](std::string name,T y,std::vector<T> inputs,bool scalar=false) {
    Sample s{name,y->x};
    T loss=y;
    if(!scalar) {
      V coeff(y->x.size());
      for(size_t i=0;i<coeff.size();i++) coeff[i]=float(int(i%7)-3)*.13f;
      loss=tensor(1,1);loss->inputs={y};
      for(size_t i=0;i<coeff.size();i++) loss->x[0]+=coeff[i]*y->x[i];
      loss->grad=[y,coeff](const V &g){for(size_t i=0;i<coeff.size();i++) y->g[i]+=g[0]*coeff[i];};
    }
    backward(loss);
    for(auto x:inputs) s.values.insert(s.values.end(),x->g.begin(),x->g.end());
    results.push_back(std::move(s));
  };
  {
    auto a=random({7,13}),b=random({13,11}),bias=random({1,11});
    save("matmul+broadcast-add",add(matmul(a,b),bias),{a,b,bias});
  }
  {
    auto a=random({3,8}),b=random({3,8});
    save("rms+rope+swiglu",omni::swiglu(omni::rotate(omni::rms(a),3,2,4),b),{a,b});
  }
  {
    auto a=random({4,8});
    save("layernorm+activation",activate(norm(a)),{a});
  }
  for(bool causal:{false,true}) {
    auto q=random({8,8}),k=random({8,8}),v=random({8,8});
    save(causal?"causal-attention":"masked-attention",attention(q,k,v,4,2,{4,3},causal),{q,k,v});
  }
  {
    omni::KV cache;Sample s{"kv-cache",{}};
    for(int j=0;j<5;j++) {
      auto q=random({1,8}),k=random({1,8}),v=random({1,8});
      auto y=cache.step(q,k,v,2);s.values.insert(s.values.end(),y->x.begin(),y->x.end());
    }
    results.push_back(std::move(s));
  }
  {
    auto a=random({2,2,5,6}),w=random({3,2,2,3});
    save("conv2d-stride",conv2d(a,w,2),{a,w});
  }
  for(bool maximum:{false,true}) {
    auto a=random({2,2,6,8});
    save(maximum?"maxpool":"avgpool",pool2d(a,maximum),{a});
  }
  for(bool product:{false,true}) {
    auto a=random({2,1,3}),b=random({1,4,3});
    save(product?"broadcast-multiply":"broadcast-add",broadcast(a,b,product),{a,b});
  }
  {
    auto a=random({7,5});
    save("embedding",embedding(a,{3,1,3,6,1}),{a});
  }
  {
    auto a=random({4,9});
    save("cross-entropy",cross_entropy(a,{2,3,0,8}),{a},true);
  }
  {
    auto a=random({5,8});
    save("mean+unit",align030::unit(align030::mean_rows(a,1,3)),{a});
  }
  {
    std::vector<T> a,b,inputs;
    for(int i=0;i<4;i++) {a.push_back(random({1,8}));b.push_back(random({1,8}));}
    inputs=a;inputs.insert(inputs.end(),b.begin(),b.end());
    std::vector<align030::Meta> meta={{1,1,1},{1,1,2},{1,3,3},{1,4,4}};
    save("contrastive",align030::loss(a,b,meta,.07f),inputs,true);
  }
  {
    Model m;auto l=m.linear(7,5);Adam opt(m);
    auto a=random({3,7});
    for(int i=0;i<2;i++) {auto loss=cross_entropy(l(a),{1,2,3});backward(loss);opt.step(.001f,.01f);}
    Sample s{"adamw",l.w->x};
    for(auto &v:opt.m) s.values.insert(s.values.end(),v.begin(),v.end());
    for(auto &v:opt.v) s.values.insert(s.values.end(),v.begin(),v.end());
    results.push_back(std::move(s));
  }
  return results;
}
inline std::string check() {
  auto old=gpu::current_mode();
  struct Restore {gpu::Mode m;~Restore(){gpu::current_mode()=m;}} restore{old};
  gpu::set_mode("cpu");auto cpu=snapshot();
  gpu::set_mode("vulkan");gpu::stats(true);auto vk=snapshot();
  double maxerr=0;std::string worst;
  for(size_t j=0;j<cpu.size();j++) {
    if(cpu[j].values.size()!=vk[j].values.size()) throw std::runtime_error("GPU check shape mismatch");
    for(size_t i=0;i<cpu[j].values.size();i++) {
      double a=cpu[j].values[i],b=vk[j].values[i],err=std::abs(a-b);
      if(!std::isfinite(err) || err>0.0005+0.0005*std::abs(a))
        throw std::runtime_error("GPU parity failed in "+cpu[j].name+" at "+std::to_string(i)+
          " CPU="+std::to_string(a)+" Vulkan="+std::to_string(b));
      if(err>maxerr) {maxerr=err;worst=cpu[j].name;}
    }
  }
  std::ostringstream s;s<<"{\"passed\":true,\"cases\":"<<cpu.size()<<",\"max_absolute_error\":"<<maxerr
    <<",\"worst_case\":"<<gpu::quote(worst)<<",\"stats\":"<<gpu::stats()<<"}";
  return s.str();
}
inline std::string bench(int size,int iterations) {
  if(size<16 || size>1024 || iterations<1 || iterations>30)
    throw std::runtime_error("Benchmark size must be 16..1024 and iterations 1..30");
  auto old=gpu::current_mode();
  struct Restore {gpu::Mode m;~Restore(){gpu::current_mode()=m;}} restore{old};
  std::mt19937 rng(91);std::uniform_real_distribution<float> dist(-1,1);
  V a(size_t(size)*size),b(a.size()),c(a.size()),reference(a.size());
  for(auto p:{&a,&b}) for(float &x:*p) x=dist(rng);
  auto measure=[&](gpu::Mode mode,V &out) {
    gpu::current_mode()=mode;
    auto multiply=[&] {
      std::fill(out.begin(),out.end(),0.f);
      cpu::gemm(a.data(),b.data(),out.data(),size,size,size);
    };
    multiply(); // warm-up
    auto start=std::chrono::steady_clock::now();
    for(int i=0;i<iterations;i++) multiply();
    return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()/iterations;
  };
  double cpu_ms=measure(gpu::Mode::Cpu,reference);
  gpu::stats(true);double vk_ms=measure(gpu::Mode::Vulkan,c);
  double maxerr=0;for(size_t i=0;i<c.size();i++) maxerr=std::max(maxerr,double(std::abs(c[i]-reference[i])));
  std::ostringstream s;s<<"{\"size\":"<<size<<",\"iterations\":"<<iterations
    <<",\"cpu_ms\":"<<cpu_ms<<",\"vulkan_ms\":"<<vk_ms<<",\"speedup\":"<<cpu_ms/vk_ms
    <<",\"max_absolute_error\":"<<maxerr<<",\"stats\":"<<gpu::stats()<<"}";
  return s.str();
}
}
