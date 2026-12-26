#pragma once
#include "scale056.hpp"

inline int scale056_cli(const std::vector<string> &a) {
  string name="all";size_t i=2;
  if(i<a.size() && !a[i].starts_with("--")) name=a[i++];
  int vocab=4096,images=2,audios=2,chars=2;
  while(i<a.size()) {
    string key=a[i++];need(i<a.size(),"Missing scale-info option value");
    string val=a[i++];
    if(key=="--vocab") vocab=integer(val,279,4096);
    else if(key=="--image-classes") images=integer(val,0,4096);
    else if(key=="--audio-classes") audios=integer(val,0,4096);
    else if(key=="--ctc-chars") chars=integer(val,0,2048);
    else throw std::runtime_error("Unknown scale-info option "+key);
  }
  if(name!="all") need(scale056::find(name),"Unknown scale profile");
  bool first=true;puts("[");
  for(auto &p:scale056::profiles) {
    if(name!="all" && name!=p.name) continue;
    uint64_t base=scale056::base_params(p.width,p.layers,vocab);
    uint64_t layer=scale056::layer_params(p.width);
    uint64_t heads=scale056::head_params(p.width,images,audios,chars),total=base+heads;
    string line=string(first?"":",\n")+"  {\"profile\":\""+p.name+"\",\"width\":"+std::to_string(p.width)+
      ",\"layers\":"+std::to_string(p.layers)+",\"heads\":"+std::to_string(p.heads)+
      ",\"vocab\":"+std::to_string(vocab)+",\"base_params\":"+std::to_string(base)+
      ",\"head_params\":"+std::to_string(heads)+",\"params\":"+std::to_string(total)+
      ",\"fp32_bytes\":"+std::to_string(4*total)+",\"adam_resident_bytes\":"+std::to_string(16*total)+
      ",\"with_accumulator_bytes\":"+std::to_string(20*total)+
      ",\"training_resident_bytes\":"+std::to_string(16*total)+
      ",\"checkpoint_bytes_per_slot\":"+std::to_string(12*total)+
      ",\"decoder_params\":"+std::to_string(layer*p.layers)+
      ",\"image_encoder_params\":"+std::to_string(layer)+
      ",\"audio_encoder_params\":"+std::to_string(layer)+
      ",\"shared_projection_params\":"+std::to_string(base-layer*(p.layers+2))+"}";
    fputs(line.c_str(),stdout);first=false;
  }
  puts("\n]");return 0;
}
