#include "neulon.h"
#include <stdio.h>

static int write_chunk(const char *text, void *user) {
  FILE *out = (FILE *)user;
  return fputs(text, out) < 0 || fflush(out) != 0;
}

int main(int argc, char **argv) {
  if (argc != 2) {
    fprintf(stderr, "Usage: chat075_example MODEL_DIR\n");
    return 2;
  }
  nl50 *model = nl50_open(argv[1]);
  if (!model) {
    fprintf(stderr, "%s\n", nl_error());
    return 1;
  }
  nl070_chat_options options;
  nl070_chat_defaults(&options);
  options.max_tokens = 24;
  nl20_message messages[] = {{"user", "Hello!"}};
  const char *result = nl070_chat(model, messages, 1, &options,
                                  write_chunk, NULL, stdout);
  if (!result) fprintf(stderr, "%s\n", nl_error());
  else putchar('\n');
  nl50_close(model);
  nl_backend_release();
  return result ? 0 : 1;
}
