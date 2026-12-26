#pragma once
inline int kind030(const string &s) {
  if(s=="text") return 0;
  if(s=="image") return 1;
  if(s=="audio") return 2;
  throw std::runtime_error("Expected text, image or audio");
}
inline std::vector<float> embed030(nl20 *model,int kind,const string &input) {
  int n=nl30_embed(model,kind,nullptr,nullptr,0);
  if(n<0) throw std::runtime_error(nl_error());
  std::vector<float> v(n);
  if(nl30_embed(model,kind,input.c_str(),v.data(),n)<0) throw std::runtime_error(nl_error());
  return v;
}
inline int search030_cli(const std::vector<string> &a) {
  bool search=a[1]=="search30";
  need(search?a.size()>=7:a.size()==5,
       "embed30 MODEL KIND INPUT | search30 MODEL QUERY_KIND QUERY CANDIDATE_KIND CANDIDATES...");
  auto m=load20(a[2]);
  auto q=embed030(m.get(),kind030(a[3]),a[4]);
  if(!search) {
    printf("[");for(size_t i=0;i<q.size();i++) printf("%s%.9g",i?",":"",q[i]);
    puts("]");return 0;
  }
  need(a.size()<=1030,"Too many candidates");
  int kind=kind030(a[5]);std::vector<std::pair<double,size_t>> scores;
  for(size_t i=6;i<a.size();i++) {
    auto v=embed030(m.get(),kind,a[i]);double score=0;
    for(size_t j=0;j<q.size();j++) score+=double(q[j])*v[j];
    scores.emplace_back(score,i);
  }
  std::stable_sort(scores.begin(),scores.end(),[](auto x,auto y){return x.first>y.first;});
  for(auto [score,i]:scores) printf("%.6f\t%s\n",score,a[i].c_str());
  return 0;
}
