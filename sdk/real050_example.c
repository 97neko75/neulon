#include "neulon.h"
#include <stdio.h>

int main(int argc, char **argv) {
    if (argc != 2 && argc != 5) {
        fprintf(stderr, "Usage: real050_example MODEL [TASK INPUT QUESTION]\n");
        return 2;
    }
    nl50 *model = nl50_open(argv[1]);
    if (!model) {
        fprintf(stderr, "%s\n", nl_error());
        return 1;
    }
    const char *result = argc == 5
        ? nl50_predict(model, argv[2], argv[3], argv[4], 32)
        : nl50_info(model);
    if (!result) fprintf(stderr, "%s\n", nl_error());
    else puts(result);
    nl50_close(model);
    return result ? 0 : 1;
}
