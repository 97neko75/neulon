// PNG, JPEG and BMP decoding. See third_party/stb/LICENSE.
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_BMP
#define STBI_NO_STDIO
#define STBI_MAX_DIMENSIONS 8192
#include "../third_party/stb/stb_image.h"
#include "util.hpp"

namespace av16 {
void decode_image(const unsigned char *bytes, int size, int &w, int &h,
                  std::vector<unsigned char> &rgba) {
  int channels = 0;
  util::need(stbi_info_from_memory(bytes, size, &w, &h, &channels) &&
                 w > 0 && h > 0 && 1LL * w * h <= 32000000,
             "Invalid or oversized PNG/JPEG/BMP image");
  stbi_uc *p = stbi_load_from_memory(bytes, size, &w, &h, &channels, 4);
  util::need(p != nullptr, "Image decoding failed");
  try {
    rgba.assign(p, p + size_t(w) * h * 4);
  } catch (...) {
    stbi_image_free(p);
    throw;
  }
  stbi_image_free(p);
}
} // namespace av16
