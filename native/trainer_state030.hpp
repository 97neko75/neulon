#pragma once
#include <bit>
#include <cstdint>
#include <array>

// Serialized explicitly after the shared tensor payload in NEULM030.
namespace trainstate030 {
struct State {
  bool active=false;
  uint32_t epochs=0, batch=0, accumulation=0, warmup=0, patience=0, seed=0;
  uint32_t completed=0, stale=0, steps=0, total_steps=0;
  float lr=0, decay=0, alignment=0, temperature=0, clip=0;
  uint64_t data=0, validation=0, pairs=0, pair_validation=0;
  void validate() const {
    util::need(active && epochs>=1 && epochs<=100000 && batch>=2 && batch<=16 &&
      accumulation>=1 && accumulation<=64 && completed<=epochs && stale<=completed &&
      total_steps>0 && warmup<total_steps && steps<=total_steps && std::isfinite(lr) && lr>0 && lr<=.1f &&
      std::isfinite(decay) && decay>=0 && decay<=1 &&
      std::isfinite(alignment) && alignment>=0 && alignment<=10 &&
      std::isfinite(temperature) && temperature>=.01f && temperature<=2 &&
      std::isfinite(clip) && clip>0 && clip<=100, "Invalid 030 trainer state");
  }
};
inline void transfer(FILE *f, State &s, bool writing) {
  auto word=[&](uint32_t &v) {
    unsigned char b[4];
    if(writing) for(int i=0;i<4;i++) b[i]=static_cast<unsigned char>(v>>(8*i));
    util::need((writing?fwrite(b,1,4,f):fread(b,1,4,f))==4,"Trainer state I/O failed");
    if(!writing) {v=0;for(int i=0;i<4;i++) v|=uint32_t(b[i])<<(8*i);}
  };
  uint32_t version=1; word(version);
  util::need(version==1,"Unknown 030 trainer state version");
  for(uint32_t *v:{&s.epochs,&s.batch,&s.accumulation,&s.warmup,&s.patience,&s.seed,
                   &s.completed,&s.stale,&s.steps,&s.total_steps}) word(*v);
  for(float *v:{&s.lr,&s.decay,&s.alignment,&s.temperature,&s.clip}) {
    uint32_t bits=writing?std::bit_cast<uint32_t>(*v):0;word(bits);
    if(!writing) *v=std::bit_cast<float>(bits);
  }
  for(uint64_t *v:{&s.data,&s.validation,&s.pairs,&s.pair_validation}) {
    uint32_t lo=uint32_t(*v), hi=uint32_t(*v>>32); word(lo);word(hi);
    if(!writing) *v=uint64_t(lo)|(uint64_t(hi)<<32);
  }
  if(!writing) s.active=true;
  s.validate();
}
}
