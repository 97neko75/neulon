#pragma once
#include "contrastive030.hpp"
// Shared text and media embeddings with a symmetric, multi-positive contrastive loss.
namespace align030 {
using namespace neulon;
using util::need;
using util::string;
using uni20::Session;
inline uint64_t hash_bytes(uint64_t h,const void *p,size_t n) {
  auto b=static_cast<const unsigned char *>(p);
  for(size_t i=0;i<n;i++) {h^=b[i];h*=1099511628211ull;}
  return h;
}
constexpr uint64_t hash_start=14695981039346656037ull;
inline uint64_t hash_file(const string &path) {
  auto f=open_file(path.c_str(),"rb");unsigned char buf[65536];size_t n;
  uint64_t h=hash_start;
  while((n=fread(buf,1,sizeof buf,f.get()))!=0) h=hash_bytes(h,buf,n);
  need(!ferror(f.get()),"Dataset file read failed");return h;
}
inline T text(Session &s,const omni::Ids &ids) {
  need(ids.size()>=2 && ids.size()<=size_t(s.weights->model.c.context),"Text exceeds context");
  auto &m=s.weights->model;
  auto x=embedding(m.words,ids);
  for(auto &layer:m.blocks) x=layer(x,x->n);
  return unit(mean_rows(omni::rms(x),x->n-1,1));
}
inline omni::Ids tokens(Session &s,const string &str) {
  need(!str.empty(),"Empty embedding text");
  auto ids=s.tok.encode(str);
  ids.insert(ids.begin(),0);ids.push_back(1);
  need(ids.size()<=size_t(s.weights->model.c.context),"Text exceeds context");
  return ids;
}
inline T media(Session &s,const av16::Media &m,int kind) {
  need((kind==1 && m.images()>0 && !m.audios()) ||
       (kind==2 && m.audios()>0 && !m.images()),"Expected one media modality");
  auto x=s.weights->model.prefix(m);
  return unit(mean_rows(omni::rms(x),kind==1?1:2,kind==1?m.images():m.audios()));
}
inline T embed(Session &s,int kind,const string &input) {
  if(kind==0) return text(s,tokens(s,input));
  need(kind==1 || kind==2,"Invalid embedding kind");
  return media(s,av16::media(kind==1?input:"",kind==2?input:""),kind);
}
struct Pairs {
  av16::Pack pack;
  std::vector<Meta> meta;
  uint64_t signature=hash_start;
  void prepare(const string &path,Session &s) {
    auto f=open_file(path.c_str(),"rb");
    auto dir=util::path(util::u8(path).parent_path());
    string line;size_t row=0;std::map<string,uint64_t> hashes;
    for(;;) {
      line.clear();int ch;
      while((ch=fgetc(f.get()))!=EOF && ch!='\n') {
        need(line.size()<4*1024*1024,"Pair line exceeds 4 MiB");line+=char(ch);
      }
      if(line.empty() && ch==EOF) break;
      ++row;
      try {
        if(row==1 && line.starts_with("\xef\xbb\xbf")) line.erase(0,3);
        if(line.find_first_not_of(" \r\t")==string::npos) continue;
        auto j=util::Parser{line}.parse();
        need(j.obj.size()==2 && j.obj.count("text") &&
             (j.obj.count("image")!=j.obj.count("audio")),"Expected text and one media path");
        int kind=j.obj.count("image")?1:2;
        string file=j.get(kind==1?"image":"audio");
        need(!file.empty(),"Empty media path");
        file=util::join(dir,file);
        av16::Sample x;
        x.ids=tokens(s,j.get("text"));
        x.media=av16::media(kind==1?file:"",kind==2?file:"");
        need(x.media.prefix()+int(x.ids.size())<=s.weights->model.c.context,"Pair exceeds context");
        x.take={0};x.labels={0};
        uint64_t t=hash_bytes(hash_start,x.ids.data(),x.ids.size()*sizeof(int));
        if(!hashes.count(file)) hashes[file]=hash_file(file);
        uint64_t m=hashes.at(file);
        m=hash_bytes(m,&kind,sizeof kind);
        meta.push_back({kind,t,m});
        signature=hash_bytes(signature,&kind,sizeof kind);
        signature=hash_bytes(signature,&t,sizeof t);
        signature=hash_bytes(signature,&m,sizeof m);
        pack.write(x);
      } catch(const std::exception &e) {
        throw std::runtime_error(path+" line "+std::to_string(row)+": "+e.what());
      }
    }
    need(!ferror(f.get()) && !meta.empty() && !fflush(pack.file.get()),"Empty or unreadable pair dataset");
  }
  std::pair<T,T> read(Session &s,size_t i) {
    auto x=pack.read(i,s.weights->model.c);
    return {text(s,x.ids),media(s,x.media,meta[i].kind)};
  }
};
}
