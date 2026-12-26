#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

// A trailer keeps the NEULM020 tensor layout unchanged. CRC32 detects accidental
// corruption; it is not an authentication or tamper-protection mechanism.
namespace checkpoint021 {
inline constexpr char marker[] = "NLCRC021";
inline constexpr size_t trailer_size = 12;
inline constexpr auto table = [] {
  std::array<uint32_t, 256> t{};
  for (uint32_t i = 0; i < t.size(); ++i) {
    uint32_t v = i;
    for (int j = 0; j < 8; ++j)
      v = (v >> 1) ^ ((v & 1) ? 0xedb88320u : 0u);
    t[i] = v;
  }
  return t;
}();
inline uint32_t checksum(FILE *f, long length) {
  util::need(length >= 0 && !std::fseek(f, 0, SEEK_SET), "Checkpoint seek failed");
  uint32_t crc = 0xffffffffu;
  unsigned char buf[65536];
  while (length > 0) {
    size_t n = std::min<size_t>(sizeof buf, size_t(length));
    util::need(std::fread(buf, 1, n, f) == n, "Checkpoint read failed");
    for (size_t i = 0; i < n; ++i)
      crc = table[(crc ^ buf[i]) & 255] ^ (crc >> 8);
    length -= long(n);
  }
  return crc ^ 0xffffffffu;
}
inline std::array<unsigned char, trailer_size> trailer(uint32_t crc, const char *tag=marker) {
  std::array<unsigned char, trailer_size> out{};
  std::copy_n(tag, 8, out.begin());
  for (int i = 0; i < 4; ++i) out[8+i] = static_cast<unsigned char>(crc >> (8*i));
  return out;
}
inline void seal(FILE *f, const char *tag=marker) {
  util::need(!std::fflush(f) && !std::fseek(f, 0, SEEK_END), "Checkpoint flush failed");
  long size = std::ftell(f);
  auto tail = trailer(checksum(f, size), tag);
  util::need(!std::fseek(f, 0, SEEK_END) &&
             std::fwrite(tail.data(), 1, tail.size(), f) == tail.size() &&
             !std::fflush(f), "Checkpoint checksum write failed");
}
// Verify before allocating model tensors. A missing marker is treated as a
// legacy candidate and must still pass the exact end-of-payload check.
inline int inspect(FILE *f) {
  util::need(!std::fseek(f, 0, SEEK_END), "Checkpoint seek failed");
  long size = std::ftell(f);
  util::need(size >= 0, "Checkpoint size failed");
  int found = 0;
  if (size >= long(trailer_size)) {
    std::array<unsigned char, trailer_size> tail{};
    util::need(!std::fseek(f, size-long(trailer_size), SEEK_SET) &&
               std::fread(tail.data(), 1, tail.size(), f) == tail.size(),
               "Checkpoint trailer read failed");
    found = !std::memcmp(tail.data(), marker, 8) ? 21 :
            !std::memcmp(tail.data(), "NLCRC030", 8) ? 30 : 0;
    if (found) {
      auto expected = trailer(checksum(f, size-long(trailer_size)), found==30?"NLCRC030":marker);
      util::need(tail == expected, "Checkpoint CRC32 mismatch");
    }
  }
  util::need(!std::fseek(f, 0, SEEK_SET), "Checkpoint seek failed");
  return found;
}
inline void finish(FILE *f, int sealed) {
  if (sealed) {
    char tail[trailer_size];
    util::need(std::fread(tail, 1, sizeof tail, f) == sizeof tail &&
               !std::memcmp(tail, sealed==30?"NLCRC030":marker, 8), "Invalid checkpoint trailer");
  }
  util::need(std::fgetc(f) == EOF && !std::ferror(f), "Unexpected checkpoint data");
}
}
