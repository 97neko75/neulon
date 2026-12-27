#pragma once
#include "apps.hpp"
#include <climits>
using RealHandle=std::unique_ptr<nl50,decltype(&nl50_close)>;
inline RealHandle load_real50(const string &path) {
  RealHandle m(nl50_open(path.c_str()),nl50_close);
  if(!m) throw std::runtime_error(nl_error());
  return m;
}
inline int real50_train_cli(const std::vector<string> &a) {
  need(a.size()>=4,"Expected command, manifest and model directory");
  nl50_options o;nl50_default_options(&o);
  string init,validation,profile="micro";
  bool fresh=a[1]=="train50" || a[1]=="init50";
  for(size_t i=4;i<a.size();i++) {
    auto key=a[i],val=take(a,i);
    if(key=="--validation" && a[1]!="eval50") validation=val;
    else if(key=="--limit-epochs" && (a[1]=="train50" || a[1]=="resume50")) o.limit_epochs=integer(val,1,100000);
    else if(fresh && key=="--init") init=val;
    else if(fresh && key=="--profile") profile=val;
    else if(fresh && key=="--epochs") o.epochs=integer(val,1,100000);
    else if(fresh && key=="--seed") o.seed=integer(val,0,INT_MAX);
    else if(fresh && key=="--accum") o.accumulation=integer(val,1,256);
    else if(fresh && key=="--tile-side") o.tile_side=integer(val,64,128);
    else if(fresh && key=="--tiles") o.max_tiles=integer(val,1,16);
    else if(fresh && key=="--lr") o.lr=real(val);
    else throw std::runtime_error("Invalid option "+key);
  }
  o.init=init.empty()?nullptr:init.c_str();o.validation=validation.empty()?nullptr:validation.c_str();
  o.profile=profile.c_str();
  if(nl50_train(a[1].c_str(),a[2].c_str(),a[3].c_str(),&o)) throw std::runtime_error(nl_error());
  return 0;
}
inline int real50_cli(const std::vector<string> &a) {
  need(a.size()>=3,"Expected model directory");
  auto m=load_real50(a[2]);
  if(a[1]=="info50") {need(a.size()==3,"info50 MODEL");puts(nl50_info(m.get()));return 0;}
  if(a[1]=="render50") {
    need(a.size()==6 || a.size()==8,"render50 MODEL image|audio PROMPT OUTPUT [--max-tokens N]");
    need(a[3]=="image" || a[3]=="audio","Expected image or audio");
    int n=64;if(a.size()==8) {need(a[6]=="--max-tokens","Expected --max-tokens");n=integer(a[7],1,512);}
    if(nl50_render(m.get(),a[3]=="audio",a[4].c_str(),a[5].c_str(),n)) throw std::runtime_error(nl_error());
    return 0;
  }
  need(a.size()>=4,"predict50 MODEL TASK [INPUT] [QUESTION] [--max-tokens N]");
  auto task=a[3];string input,question;int n=64;size_t i=4;
  if(task=="chat") {need(i<a.size(),"chat needs a question");question=a[i++];}
  else {
    need(i<a.size(),"Task needs an input path");input=a[i++];
    if(task=="vqa") {need(i<a.size(),"vqa needs a question");question=a[i++];}
  }
  if(i<a.size()) {need(i+2==a.size() && a[i]=="--max-tokens","Expected --max-tokens N");n=integer(a[i+1],1,512);}
  auto result=nl50_predict(m.get(),task.c_str(),input.c_str(),question.c_str(),n);
  if(!result) throw std::runtime_error(nl_error());puts(result);return 0;
}
inline int chat056_cli(const std::vector<string> &a) {
  need(a.size()>=4,"chat50 MODEL MESSAGES.json [--max-tokens N] | bench50 MODEL PROMPT [options]");
  int tokens=64,warmup=1,iterations=3;
  for(size_t i=4;i<a.size();i++) {
    string key=a[i],val=take(a,i);
    if(key=="--max-tokens") tokens=integer(val,1,512);
    else if(a[1]=="bench50" && key=="--warmup") warmup=integer(val,0,10);
    else if(a[1]=="bench50" && key=="--iterations") iterations=integer(val,1,30);
    else throw std::runtime_error("Unknown option "+key);
  }
  auto m=load_real50(a[2]);const char *result=nullptr;
  if(a[1]=="bench50") result=nl50_bench(m.get(),a[3].c_str(),tokens,warmup,iterations);
  else {
    auto input=read(a[3],1048576);auto j=Parser{input}.parse('[');
    need(j.type=='[' && !j.list.empty() && j.list.size()<=128,"Expected a message array");
    std::vector<string> roles,contents;
    for(auto &v:j.list) {
      need(v.type=='{' && v.obj.size()==2,"Invalid message");
      roles.push_back(v.at("role").str());contents.push_back(v.at("content").str());
    }
    std::vector<nl20_message> messages;
    for(size_t i=0;i<roles.size();i++) messages.push_back({roles[i].c_str(),contents[i].c_str()});
    result=nl50_complete(m.get(),messages.data(),int(messages.size()),tokens);
  }
  if(!result) throw std::runtime_error(nl_error());puts(result);return 0;
}

inline int perf066_cli(const std::vector<string> &a) {
  need(a.size()>=4,"perf50 MODEL PROMPT [--max-tokens N] [--warmup N] [--iterations N] [--policy FILE]");
  int tokens=32,warmup=1,iterations=3;string policy;
  for(size_t i=4;i<a.size();i++) {
    string key=a[i],val=take(a,i);
    if(key=="--max-tokens") tokens=integer(val,1,512);
    else if(key=="--warmup") warmup=integer(val,0,5);
    else if(key=="--iterations") iterations=integer(val,1,9);
    else if(key=="--policy") policy=val;
    else throw std::runtime_error("Unknown option "+key);
  }
  auto start=std::chrono::steady_clock::now();auto m=load_real50(a[2]);
  double load_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
  auto result=nl50_profile(m.get(),a[3].c_str(),tokens,warmup,iterations,policy.c_str());
  if(!result) throw std::runtime_error(nl_error());
  printf("{\"model_load_ms\":%.6f,\"profile\":%s}\n",load_ms,result);
  return 0;
}

inline int infer_stats066_cli(const std::vector<string> &a) {
  need(a.size()==4 || (a.size()==6 && a[4]=="--max-tokens"),
       "infer-stats50 MODEL PROMPT [--max-tokens N]");
  int limit=a.size()==6?integer(a[5],1,512):32;
  auto m=load_real50(a[2]);nl20_message msg{"user",a[3].c_str()};
  auto result=nl50_complete(m.get(),&msg,1,limit);
  if(!result) throw std::runtime_error(nl_error());
  string result_copy=result;
  auto parsed=Parser{result_copy};
  auto value=parsed.parse('{');
  auto stats=nl50_cache_stats(m.get());if(!stats) throw std::runtime_error(nl_error());
  printf("{\"text\":%s,\"cache\":%s}\n",util::quote(value.at("text").str()).c_str(),stats);
  return 0;
}
