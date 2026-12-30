#include "neulon.h"
#include <stdio.h>
int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "Usage: train080-example DATA.jsonl NEW_MODEL_DIR\n");
        return 2;
    }
    nl080_train_options opt;
    nl080_train_defaults(&opt);
    opt.batch = 2;
    opt.accumulation = 2;
    opt.checkpoint_steps = 10;
    if (nl080_train("sft", argv[1], argv[2], &opt)) {
        fprintf(stderr, "%s\n", nl_error());
        return 1;
    }
    return 0;
}
