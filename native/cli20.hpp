#pragma once
using UnifiedHandle=std::unique_ptr<nl20,decltype(&nl20_close)>;
inline UnifiedHandle load20(const string &dir) {
  UnifiedHandle s(nl20_open(dir.c_str()),nl20_close);
  if(!s) throw std::runtime_error(nl_error());return s;
}
inline int print20(const char *chunk,void *) {
  fputs(chunk,stdout);fflush(stdout);return 0;
}
inline int cli20(const std::vector<string> &a) {
  string cmd=a[1];
  need(a.size()>=3,"Expected a model directory");
  auto s=load20(a[2]);
  if(cmd=="info20") {puts(nl20_info(s.get()));return 0;}
  if(cmd=="convert20") {
    need(a.size()==4,"Usage: convert20 MODEL_DIR NEW_DIR");
    if(nl20_export(s.get(),a[3].c_str())<0) throw std::runtime_error(nl_error());
    printf("Wrote unified checkpoint to %s\n",a[3].c_str());return 0;
  }
  if(cmd=="verify20") {
    need(a.size()==3,"Usage: verify20 MODEL_DIR");
    puts(nl20_info(s.get()));
    if(!nl20_integrity(s.get()))
      puts("Legacy checkpoint loaded. CRC32 is unavailable until the next save.");
    else
      puts("Checkpoint CRC32 verified.");
    return 0;
  }
  bool chat=cmd=="chat20", ask=cmd=="ask20", render=cmd=="render20";
  need(chat || ask || render,"Unknown NEULM020 command");
  need(chat || (ask && a.size()>=4) || (render && a.size()>=5),"Missing prompt or media kind");
  int kind=0;
  if(render) {
    need(a[3]=="image" || a[3]=="audio","Expected image or audio");
    kind=a[3]=="audio";
  }
  string image,audio,out;
  nl20_options opt{64,24,0,.9f,1.08f,97};
  for(size_t i=chat?3:ask?4:5;i<a.size();i++) {
    string key=a[i],v=take(a,i);
    if(key=="--image") image=v;
    else if(key=="--audio") audio=v;
    else if(key=="--output" && render) out=v;
    else if(key=="--max-tokens") opt.max_tokens=integer(v,1,512);
    else if(key=="--top-k") opt.top_k=integer(v,1,4096);
    else if(key=="--temp") opt.temperature=real(v);
    else if(key=="--top-p") opt.top_p=real(v);
    else if(key=="--penalty") opt.penalty=real(v);
    else if(key=="--seed") opt.seed=uint32_t(integer(v,0,INT_MAX));
    else throw std::runtime_error("Unknown option "+key);
  }
  if(render) {
    need(!out.empty(),"Provide --output");
    int n=nl20_render(s.get(),kind,a[4].c_str(),image.c_str(),audio.c_str(),out.c_str(),&opt);
    if(n<0) throw std::runtime_error(nl_error());
    printf("wrote %s (%d codes)\n",out.c_str(),n);return 0;
  }
  for(;;) {
    string prompt;
    if(ask) prompt=a[3];
    else {
      printf("you > ");fflush(stdout);
#ifdef _WIN32
      DWORD mode,n=0;HANDLE in=GetStdHandle(STD_INPUT_HANDLE);
      if(GetConsoleMode(in,&mode)) {
        wchar_t line[8192];
        if(!ReadConsoleW(in,line,8191,&n,nullptr) || !n) break;
        prompt=utf(std::wstring(line,n));
      } else
#endif
      {
        char line[16384];if(!fgets(line,sizeof(line),stdin)) break;prompt=line;
      }
      while(!prompt.empty() && (prompt.back()=='\r' || prompt.back()=='\n')) prompt.pop_back();
      if(prompt.empty()) continue;
      if(prompt=="/exit") break;
      if(prompt=="/reset") {nl20_reset(s.get());continue;}
      if(prompt=="/clear") {image.clear();audio.clear();continue;}
      if(prompt.starts_with("/image ")) {image=prompt.substr(7);continue;}
      if(prompt.starts_with("/audio ")) {audio=prompt.substr(7);continue;}
    }
    if(chat) {printf("neulon > ");fflush(stdout);}
    int rc=nl20_chat(s.get(),prompt.c_str(),image.c_str(),audio.c_str(),&opt,print20,nullptr);
    puts("");
    if(rc<0) {
      fprintf(stderr,"%s\n",nl_error());if(ask) return 1;
    } else if(rc!=0) fprintf(stderr,"[truncated or cancelled, history unchanged]\n");
    if(ask) break;
  }
  return 0;
}
