#pragma once
#include "apps.hpp"
inline int train075_cli(const std::vector<string> &a) {
  if(a.size()==2 && a[1]=="help075") {
    puts("neulon-train pretrain075|sft075|resume075|eval-pretrain075|eval-sft075 DATA.jsonl MODEL_DIR [options]\n"
         "  --profile micro|small|1m|s1m|s3m|s8m|s13m|s27m|s42m|s62m|s100m\n"
         "  --init MODEL_DIR --validation FILE --epochs N --accum N --context 16..510\n"
         "  --lr RATE --seed N --warmup STEPS --patience EPOCHS --limit-epochs N");
    return 0;
  }
  need(a.size()>=4,"075 training needs DATA and MODEL_DIR; use help075");
  string mode=a[1];mode.resize(mode.size()-3);
  nl070_train_options o;nl070_train_defaults(&o);
  string init,validation,profile="micro";
  bool fresh=mode=="pretrain" || mode=="sft";
  bool resume=mode=="resume",eval=mode=="eval-pretrain" || mode=="eval-sft";
  need(fresh || resume || eval,"Unknown 075 training command");
  for(size_t i=4;i<a.size();i++) {
    string key=a[i],val=take(a,i);
    if(key=="--context" && (fresh || eval)) o.context=integer(val,16,510);
    else if(key=="--validation" && (fresh || resume)) validation=val;
    else if(key=="--limit-epochs" && (fresh || resume)) o.limit_epochs=integer(val,1,100000);
    else if(fresh && key=="--init") init=val;
    else if(fresh && key=="--profile") profile=val;
    else if(fresh && key=="--epochs") o.epochs=integer(val,1,100000);
    else if(fresh && key=="--accum") o.accumulation=integer(val,1,256);
    else if(fresh && key=="--seed") o.seed=uint32_t(integer(val,0,INT_MAX));
    else if(fresh && key=="--warmup") o.warmup=integer(val,0,1000000);
    else if(fresh && key=="--patience") o.patience=integer(val,0,100000);
    else if(fresh && key=="--lr") o.lr=real(val);
    else throw std::runtime_error("Unknown option "+key);
  }
  o.init=init.empty()?nullptr:init.c_str();o.validation=validation.empty()?nullptr:validation.c_str();
  o.profile=profile.c_str();
  if(nl070_train(mode.c_str(),a[2].c_str(),a[3].c_str(),&o)) throw std::runtime_error(nl_error());
  return 0;
}
