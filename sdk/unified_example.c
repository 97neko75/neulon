#include "neulon.h"
#include <stdio.h>
static int stream(const char *chunk, void *user) {
    (void)user;
    fputs(chunk, stdout);
    fflush(stdout);
    return 0;
}
int main(int argc, char **argv) {
    nl20 *m = nl20_open(argc > 1 ? argv[1] : "demo20/model/best");
    if (!m) { fprintf(stderr, "%s\n", nl_error()); return 1; }
    puts(nl20_info(m));
    nl20_message messages[] = {{"user", "你好"}};
    nl20_options opt = {64, 24, 0.0f, 0.9f, 1.08f, 97};
    int rc = nl20_complete(m, messages, 1, NULL, NULL, &opt, stream, NULL);
    puts("");
    if (rc < 0) fprintf(stderr, "%s\n", nl_error());
    nl20_close(m);
    return rc < 0;
}
