#include "native/memory076.hpp"
#include <cmath>
#include <cstdio>
#include <limits>
int main() {
  int tested=0;
  for(unsigned i=0;i<65536;i++) {
    if((i&0x7c00)==0x7c00) continue;
    auto h=uint16_t(i);auto f=memory076::single(h);
    if(memory076::half(f)!=h) {std::fprintf(stderr,"round trip %u\n",i);return 1;}
    ++tested;
  }
  uint16_t inputs[19];float scalar[19],vector[19];
  for(unsigned base=0;base<65536;base+=19) {
    int n=0;for(unsigned i=base;i<65536 && n<19;i++)
      if((i&0x7c00)!=0x7c00) inputs[n++]=uint16_t(i);
    memory076::unpack(inputs,scalar,n,false);
    memory076::unpack(inputs,vector,n,true);
    for(int j=0;j<n;j++) if(std::bit_cast<uint32_t>(scalar[j])!=std::bit_cast<uint32_t>(vector[j])) return 1;
  }
  if(memory076::half(1.f)!=0x3c00 || memory076::half(-2.f)!=0xc000 ||
     memory076::single(1)!=std::ldexp(1.f,-24) ||
     memory076::half(std::ldexp(1.f,-25))!=0) return 1;
  for(float f:{std::numeric_limits<float>::infinity(),std::numeric_limits<float>::quiet_NaN(),65536.f}) {
    bool rejected=false;try {memory076::half(f);} catch(const std::runtime_error &) {rejected=true;}
    if(!rejected) return 1;
  }
  std::printf("FP16 conversion: %d finite values passed\n",tested);return 0;
}
