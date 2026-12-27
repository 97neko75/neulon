#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif
#include "sdk/neulon.h"
#include <stdio.h>
#include <stdlib.h>
int main(int argc,char **argv) {
  if(argc!=2) {fprintf(stderr,"Usage: cache-bytes-test MODEL\n");return 2;}
#ifdef _WIN32
  _putenv_s("NEULON_KV_REUSE","1");
  _putenv_s("NEULON_BACKEND","cpu");
#else
  setenv("NEULON_KV_REUSE","1",1);setenv("NEULON_BACKEND","cpu",1);
#endif
  if(nl_backend_set("cpu")) return 1;
  nl50 *a=nl50_open(argv[1]),*b=NULL;
  if(!a) {fprintf(stderr,"%s\n",nl_error());return 1;}
  nl20_message msg={"user","hello"};
  if(nl50_cache_bytes(a)!=0 || !nl50_complete(a,&msg,1,3) || !nl50_cache_bytes(a)) goto failed;
  b=nl50_fork(a);
  if(!b || nl50_cache_bytes(b)!=0 || nl50_cache_clear(a) || nl50_cache_bytes(a)!=0) goto failed;
  nl50_close(b);nl50_close(a);puts("KV byte accounting passed");return 0;
failed:
  fprintf(stderr,"KV byte accounting failed: %s\n",nl_error());
  if(b) nl50_close(b);
  nl50_close(a);return 1;
}
