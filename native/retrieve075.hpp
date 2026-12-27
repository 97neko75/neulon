#pragma once
#include "apps.hpp"
#include <map>
#include <sstream>
#include <unordered_map>

namespace retrieve075 {
struct Query {
  string key, numbers;
  std::map<string,int> grams;
};
inline Query tokenize(const string &text) {
  need(text.size()<=8192,"Search text is too long");
  Query q;std::vector<string> chars;bool digit=false,gap=false,previous_word=false;
  for(size_t i=0;i<text.size();) {
    unsigned c=util::next(text,i);
    if(c>='A' && c<='Z') c+=32;
    if(c>='0' && c<='9') {if(!digit) q.numbers+=' ';q.numbers+=char(c);digit=true;}
    else digit=false;
    bool keep=(c>='a' && c<='z') || (c>='0' && c<='9') ||
      c=='+' || c=='-' || c=='*' || c=='/' || c=='=' ||
      (c>=128 && !(c>=0x2000 && c<=0x206f) && !(c>=0x3000 && c<=0x303f) &&
       !(c>=0xff00 && c<=0xff65));
    if(!keep) {gap=true;continue;}
    bool word=(c>='a' && c<='z') || (c>='0' && c<='9');
    if(gap && previous_word && word) {q.key+=" ";chars.push_back(" ");}
    gap=false;previous_word=word;
    string s=util::symbol(c);q.key+=s;chars.push_back(std::move(s));
  }
  if(!q.numbers.empty()) {
    q.numbers+=":";
    for(char c:q.key) if(c=='+' || c=='-' || c=='*' || c=='/' || c=='=') q.numbers+=c;
  }
  for(size_t i=0;i<chars.size();i++) {
    string g;
    for(size_t n=1;n<=3 && i+n<=chars.size();n++) {
      g+=chars[i+n-1];
      if(n>=2 || chars.size()==1) ++q.grams[g];
    }
  }
  return q;
}
struct Hit {
  bool found=false,exact=false;
  double score=0;
  string source,question,answer;
};
struct Entry {string source,question,answer;Query q;};
inline std::vector<Entry> load(const string &path) {
  struct CloseFile {void operator()(FILE *f) const {if(f) fclose(f);}};
  std::unique_ptr<FILE,CloseFile> f(util::file(path.c_str(),"rb"));
  need(bool(f),"Cannot open search index");
  std::vector<Entry> entries;string line;
  for(;;) {
    line.clear();int ch;
    while((ch=fgetc(f.get()))!=EOF && ch!='\n') {
      need(line.size()<4*1024*1024,"Search index line too long");line+=char(ch);
    }
    if(line.empty() && ch==EOF) break;
    if(line.starts_with("\xef\xbb\xbf")) line.erase(0,3);
    if(line.find_first_not_of(" \r\t")==string::npos) continue;
    auto j=Parser{line}.parse();
    string source=j.at("source").str(),question,answer;
    if(j.obj.count("messages")) {
      auto &m=j.at("messages");
      if(m.type!='[' || m.list.size()!=2 || m.list[0].at("role").str()!="user" ||
         m.list[1].at("role").str()!="assistant") continue;
      question=m.list[0].at("content").str();answer=m.list[1].at("content").str();
    } else {question=j.at("question").str();answer=j.at("text").str();}
    if(question.empty() || answer.empty() || question.size()>8192 || answer.size()>8192) continue;
    Query q=tokenize(question);
    if(!q.key.empty()) entries.push_back({source,question,answer,std::move(q)});
    need(entries.size()<=100000,"Search index exceeds 100000 entries");
  }
  need(!ferror(f.get()) && !entries.empty(),"Empty or unreadable search index");
  return entries;
}
inline Hit search(const std::vector<Entry> &entries,const string &text) {
  auto q=tokenize(text);if(q.key.empty()) return {};
  std::map<string,int> df;
  for(auto &e:entries) for(auto &[g,_]:e.q.grams) ++df[g];
  auto weight=[&](const string &g) {
    auto it=df.find(g);int n=it==df.end()?0:it->second;
    return 1.+std::log((entries.size()+1.)/(n+1.));
  };
  auto norm=[&](const Query &v) {
    double sum=0;for(auto &[g,n]:v.grams) {double w=n*weight(g);sum+=w*w;}return std::sqrt(sum);
  };
  double qnorm=norm(q);if(!qnorm) return {};
  Hit best;double second=0;bool ambiguous=false;
  for(auto &e:entries) {
    if(q.numbers!=e.q.numbers) continue;
    if(!q.key.empty() && !e.q.key.empty() &&
       (q.key.starts_with("我") || q.key.starts_with("你")) &&
       (e.q.key.starts_with("我") || e.q.key.starts_with("你")) &&
       q.key.substr(0,3)!=e.q.key.substr(0,3)) continue;
    double dot=0;
    for(auto &[g,n]:q.grams) if(auto it=e.q.grams.find(g);it!=e.q.grams.end()) {
      double w=weight(g);dot+=n*it->second*w*w;
    }
    double score=q.key==e.q.key?1.:dot/(qnorm*norm(e.q));
    if(score>best.score+1e-9) {
      if(best.found && best.answer!=e.answer) second=std::max(second,best.score);
      best={true,q.key==e.q.key,score,e.source,e.question,e.answer};ambiguous=false;
    } else if(best.found && best.answer!=e.answer) {
      second=std::max(second,score);
      if(std::abs(score-best.score)<1e-9) ambiguous=true;
    }
  }
  if(!best.found || ambiguous || (!best.exact && (best.score<.72 || best.score-second<.10))) return {};
  return best;
}
inline string json(const Hit &h) {
  if(!h.found) return "{\"found\":false}";
  std::ostringstream s;s<<"{\"found\":true,\"exact\":"<<(h.exact?"true":"false")
    <<",\"score\":"<<h.score<<",\"source\":"<<util::quote(h.source)
    <<",\"question\":"<<util::quote(h.question)<<",\"answer\":"<<util::quote(h.answer)<<"}";
  return s.str();
}
} // namespace retrieve075
