#pragma once
#include "apps.hpp"
inline int train080_cli(const std::vector<string> &a) {
  if(a[1]=="help080") {
    puts("neulon-train pretrain080|sft080|resume080 DATA.jsonl MODEL_DIR [options]\n"
         "  --profile micro|small|1m|s1m|s3m|s8m|s13m|s27m|s42m|s62m|s100m\n"
         "  --init DIR --validation FILE --epochs N --context 16..510\n"
         "  --batch 1..8 --accum N --lr RATE --warmup N --seed N --patience N\n"
         "  --checkpoint-steps N --stop-after-steps N (also on resume)");
    return 0;
  }
  need(a.size()>=4,"080 training needs DATA and MODEL_DIR; use help080");
  bool fresh=a[1]!="resume080";
  string mode=a[1].substr(0,a[1].size()-3),init,validation,profile="micro";
  nl080_train_options o;nl080_train_defaults(&o);
  if(!fresh) o.checkpoint_steps=0;
  for(size_t i=4;i<a.size();i++) {
    string key=a[i],val=take(a,i);
    if(key=="--validation") validation=val;
    else if(key=="--checkpoint-steps") o.checkpoint_steps=integer(val,1,1000000);
    else if(key=="--stop-after-steps") o.stop_steps=integer(val,1,INT_MAX);
    else if(fresh && key=="--init") init=val;
    else if(fresh && key=="--profile") profile=val;
    else if(fresh && key=="--epochs") o.epochs=integer(val,1,100000);
    else if(fresh && key=="--batch") o.batch=integer(val,1,8);
    else if(fresh && key=="--accum") o.accumulation=integer(val,1,256);
    else if(fresh && key=="--context") o.context=integer(val,16,510);
    else if(fresh && key=="--warmup") o.warmup=integer(val,0,1000000);
    else if(fresh && key=="--patience") o.patience=integer(val,0,100000);
    else if(fresh && key=="--seed") o.seed=uint32_t(integer(val,0,INT_MAX));
    else if(fresh && key=="--lr") o.lr=real(val);
    else throw std::runtime_error("Unknown 080 option "+key);
  }
  o.profile=profile.c_str();o.init=init.empty()?nullptr:init.c_str();
  o.validation=validation.empty()?nullptr:validation.c_str();
  if(nl080_train(mode.c_str(),a[2].c_str(),a[3].c_str(),&o)) throw std::runtime_error(nl_error());
  return 0;
}
