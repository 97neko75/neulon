#include "apps.hpp"
int main(int argc, char **argv) try {
  auto a = args(argc, argv);
  if (a.size() == 1 || a[1] == "--help") {
    puts("neulon-train train|resume|eval CORPUS MODEL_DIR [--profile "
         "av16-micro|av16-small|av16-1m|av16-3m|micro|small|1m|3m] [--epochs N] [--batch N] [--accum N] [--lr "
         "RATE]\nCORPUS accepts UTF-8 .txt, .tsv or .jsonl");
    return 0;
  }
  need(a.size() >= 4, "Expected command, data file and model directory");
  int epochs = 10, batch = 4, accum = 1;
  float lr = .002f;
  string profile = "av16-micro";
  for (size_t i = 4; i < a.size(); i++) {
    auto key = a[i], val = take(a, i);
    if (key == "--epochs")
      epochs = integer(val, 1, 9999999);
    else if (key == "--batch")
      batch = integer(val, 1, 64);
    else if (key == "--accum")
      accum = integer(val, 1, 256);
    else if (key == "--lr")
      lr = real(val);
    else if (key == "--profile" && a[1] == "train")
      profile = val;
    else
      throw std::runtime_error("Invalid option " + key);
  }
  if (nl_train(a[1].c_str(), a[2].c_str(), a[3].c_str(), profile.c_str(),
               epochs, batch, accum, lr))
    throw std::runtime_error(nl_error());
  return 0;
} catch (const std::exception &e) {
  fprintf(stderr, "neulon-train: %s\n", e.what());
  return 1;
}
