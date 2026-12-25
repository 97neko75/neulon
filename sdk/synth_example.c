#include "neulon.h"
#include <stdio.h>

int main(int argc, char **argv) {
    nl_synth *model = nl_synth_open(argc > 1 ? argv[1] : "demo17/model");
    if (!model) {
        fprintf(stderr, "%s\n", nl_error());
        return 1;
    }
    puts(nl_synth_info(model));
    if (argc > 2) {
        nl_synth_options options = {64, 24, 0.0f, 97};
        int codes = nl_synth_render(model, 0, "生成红色横条", NULL, NULL,
                                    argv[2], &options);
        if (codes < 0) {
            fprintf(stderr, "%s\n", nl_error());
            nl_synth_close(model);
            return 1;
        }
        printf("Wrote %d image codes\n", codes);
    }
    nl_synth_close(model);
    return 0;
}
