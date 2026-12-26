#include "neulon.h"
#include <stdio.h>
int main(int argc,char **argv) {
  nl30_options opts;
  nl30_default_options(&opts);
  if(argc!=2) {fprintf(stderr,"usage: embed-example MODEL_DIR\n");return 1;}
  nl20 *model=nl20_open(argv[1]);
  if(!model) {fprintf(stderr,"%s\n",nl_error());return 1;}
  int n=nl30_embed(model,0,NULL,NULL,0);
  float vector[256];
  if(n<1 || n>256 || nl30_embed(model,0,"你好",vector,256)<0) {
    fprintf(stderr,"%s\n",nl_error());nl20_close(model);return 1;
  }
  printf("dimensions=%d first=%.6f\n",n,vector[0]);
  nl20_close(model);
  return 0;
}
