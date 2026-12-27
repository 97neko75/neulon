#pragma once
#include <cstddef>
#include <limits>
#include <stdexcept>

// Vulkan non-coherent ranges must start on an atom boundary and end on one,
// or at the end of the allocation.
namespace neulon::gpu::sync067 {
struct Range {
  size_t begin=0,end=0;
  size_t size() const {return end-begin;}
};
inline Range aligned(size_t offset,size_t bytes,size_t atom,size_t allocation) {
  if(!bytes || !atom || offset>=allocation || bytes>allocation-offset)
    throw std::runtime_error("Invalid mapped memory range");
  size_t begin=offset-offset%atom,end=offset+bytes,rem=end%atom;
  if(rem) end=atom-rem<=allocation-end?end+(atom-rem):allocation;
  return {begin,end};
}
struct Dirty {
  size_t begin=std::numeric_limits<size_t>::max(),end=0;
  bool empty() const {return end==0;}
  void add(size_t offset,size_t bytes) {
    if(!bytes) return;
    if(bytes>std::numeric_limits<size_t>::max()-offset)
      throw std::runtime_error("Mapped range overflow");
    if(offset<begin) begin=offset;
    if(offset+bytes>end) end=offset+bytes;
  }
  void clear() {begin=std::numeric_limits<size_t>::max();end=0;}
};
} // namespace neulon::gpu::sync067
