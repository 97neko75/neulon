#pragma once
#include "apps.hpp"
#include <climits>
inline int print075(const char *chunk,void *) {
  if(fputs(chunk,stdout)<0 || fflush(stdout)) return 1;
  return 0;
}
inline int chat075_cli(const std::vector<string> &a) {
  need(a.size()>=4,"chat075 MODEL MESSAGES.json|- [--temp N --top-k N --top-p N --penalty N --seed N --max-tokens N --stream 0|1]");
  nl070_chat_options opt;nl070_chat_defaults(&opt);bool stream=false;
  for(size_t i=4;i<a.size();i++) {
    auto key=a[i],val=take(a,i);
    if(key=="--temp") opt.temperature=real(val);
    else if(key=="--top-k") opt.top_k=integer(val,1,4096);
    else if(key=="--top-p") opt.top_p=real(val);
    else if(key=="--penalty") opt.repetition_penalty=real(val);
    else if(key=="--seed") opt.seed=integer(val,0,INT_MAX);
    else if(key=="--max-tokens") opt.max_tokens=integer(val,1,512);
    else if(key=="--stream") stream=integer(val,0,1)!=0;
    else throw std::runtime_error("Unknown option "+key);
  }
  need(!stream || a[3]!="-","Streaming requires a single message file");
  std::unique_ptr<nl50,decltype(&nl50_close)> m(nl50_open(a[2].c_str()),nl50_close);
  if(!m) throw std::runtime_error(nl_error());
  auto run=[&](const string &input) {
    auto j=Parser{input}.parse('[');
    need(j.type=='[' && !j.list.empty() && j.list.size()<=128,"Expected message array");
    std::vector<string> roles,contents;
    for(auto &v:j.list) {
      need(v.type=='{' && v.obj.size()==2,"Expected role and content");
      roles.push_back(v.at("role").str());contents.push_back(v.at("content").str());
    }
    std::vector<nl20_message> ms;
    for(size_t i=0;i<roles.size();i++) ms.push_back({roles[i].c_str(),contents[i].c_str()});
    auto result=nl070_chat(m.get(),ms.data(),int(ms.size()),&opt,stream?print075:nullptr,nullptr,nullptr);
    if(!result) throw std::runtime_error(nl_error());
    if(stream) puts("");else puts(result);
    fflush(stdout);
  };
  if(a[3]!="-") run(read(a[3],4*1024*1024));
  else {
    string line;int ch;
    while(true) {
      line.clear();
      while((ch=getchar())!=EOF && ch!='\n') {
        need(line.size()<4*1024*1024,"Input line too long");line+=char(ch);
      }
      if(line.find_first_not_of(" \r\t")==string::npos) {if(ch==EOF) break;continue;}
      run(line);if(ch==EOF) break;
    }
  }
  return 0;
}
