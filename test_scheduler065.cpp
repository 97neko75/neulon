#include "sdk/neulon.h"
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
using Handle=std::unique_ptr<nl50,decltype(&nl50_close)>;
static int stop(void *) {return 1;}
int main(int argc,char **argv) try {
  if(argc!=2) throw std::runtime_error("Expected model directory");
  Handle root(nl50_open(argv[1]),nl50_close);
  if(!root) throw std::runtime_error(nl_error());
  Handle a(nl50_fork(root.get()),nl50_close),b(nl50_fork(root.get()),nl50_close);
  if(!a || !b) throw std::runtime_error(nl_error());
  root.reset();
  if(nl50_set_kv_budget(a.get(),1024*1024)) throw std::runtime_error(nl_error());
  nl20_message msg[]={{"user","hello"}};
  if(nl50_complete_ex(a.get(),msg,1,4,stop,nullptr) || !strstr(nl_error(),"cancelled"))
    throw std::runtime_error("Cancellation failed");
  auto p=nl50_complete(a.get(),msg,1,2);
  if(!p) throw std::runtime_error(nl_error());
  std::string expected=p;
  p=nl50_complete(b.get(),msg,1,2);
  if(!p || expected!=p) throw std::runtime_error("Fork output mismatch");
  if(nl50_cache_clear(a.get()) || !strstr(nl50_cache_stats(a.get()),"\"kv_bytes\":0"))
    throw std::runtime_error("Fork cache clear failed");
  if(strstr(nl50_cache_stats(b.get()),"\"kv_bytes\":0")) throw std::runtime_error("Fork caches shared");
  puts("Shared weights, independent caches and cancellation passed");return 0;
} catch(const std::exception &e) {fprintf(stderr,"%s\n",e.what());return 1;}
