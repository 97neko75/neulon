#include "neulon.h"
#include <stdio.h>
#include <string.h>
int main(int argc, char **argv) {
    float a[] = {1,2,3,4}, b[] = {1,0,0,1}, c[4];
    if (nl_matmul(a,b,c,2,2,2) || memcmp(a,c,sizeof a)) return 2;
    nl_model *m=nl_open(argc>1?argv[1]:"joint-1m");
    if (!m) {fprintf(stderr,"%s\n",nl_error()); return 1;}
    puts(nl_info(m));
    const char *answer=nl_generate(m,"hello",NULL,NULL,NULL);
    int ok=answer!=NULL;
    puts(ok?answer:nl_error());
    nl_close(m);
    return ok?0:1;
}
