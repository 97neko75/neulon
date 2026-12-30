#include "apps.hpp"
#include "train20_cli.hpp"
#include "train030_cli.hpp"
#include "real050_cli.hpp"
#include "language075_cli.hpp"
#include "train080_cli.hpp"
#include <climits>
int main(int argc, char **argv) try {
  BackendScope backend_scope;
  auto a = args(argc, argv);
  if(a.size()>1 && (a[1]=="help080" || a[1]=="pretrain080" || a[1]=="sft080" || a[1]=="resume080")) return train080_cli(a);
  if(a.size()>1 && a[1]=="grow076") {
    need(a.size()==6 && a[4]=="--layers","grow076 SOURCE_DIR NEW_DIR --layers N");
    if(nl076_grow(a[2].c_str(),a[3].c_str(),integer(a[5],1,26))) throw std::runtime_error(nl_error());
    puts("Grown checkpoint written. Fine-tune before use.");return 0;
  }
  if(a.size()>1 && (a[1]=="help075" || a[1]=="pretrain075" || a[1]=="sft075" ||
      a[1]=="resume075" || a[1]=="eval-pretrain075" || a[1]=="eval-sft075")) return train075_cli(a);
  if(a.size()>1 && (a[1]=="init50" || a[1]=="train50" || a[1]=="resume50" || a[1]=="eval50")) {
    int rc=real50_train_cli(a);
    if(std::getenv("NEULON_GPU_STATS")) {
      auto stats=nl_backend_stats(0);if(stats) fprintf(stderr,"backend_stats=%s\n",stats);
    }
    return rc;
  }
  if(a.size()>1 && (a[1]=="train30" || a[1]=="resume30" || a[1]=="eval30")) {
    int rc=train030_cli(a);
    if(std::getenv("NEULON_GPU_STATS")) {
      auto info=nl_backend_info();if(info) fprintf(stderr,"backend_info=%s\n",info);
      auto stats=nl_backend_stats(0);if(stats) fprintf(stderr,"backend_stats=%s\n",stats);
    }
    return rc;
  }
  if(a.size()>1 && (a[1]=="train20" || a[1]=="resume20" || a[1]=="eval20")) return train20_cli(a);
  if (a.size() == 1 || a[1] == "--help") {
    puts("0.8: help080 for grouped training and step recovery\n"
         "grow076 SOURCE_DIR NEW_DIR --layers N\n"
         "0.7: help075 for pretraining and dialogue tuning\n"
         "neulon-train train|resume|eval CORPUS MODEL_DIR [--profile av16-micro|av16-small|av16-1m|av16-3m]\n"
         "neulon-train synth|synth-resume|synth-eval CORPUS MODEL_DIR [--profile micro|small|1m] [--side N] [--codes N]\n"
         "train20|resume20|eval20 CORPUS MODEL_DIR [--validation FILE] [--profile micro|small|1m|3m]\n"
         "train30|resume30|eval30 CORPUS|- MODEL_DIR [--pairs FILE] [--validation FILE] [--pair-validation FILE]\n"
         "train30 options --init DIR --profile micro|small|1m|3m --epochs N --batch 2..16 --accum N\n"
         "  --lr RATE --warmup STEPS --decay RATE --align-weight W --temperature T --clip N --patience N --seed N\n"
         "init50|train50|resume50|eval50 MANIFEST MODEL_DIR [--validation FILE]\n"
         "init50/train50 options --init DIR --profile micro|small|1m|s1m|s3m|s8m|s13m|s27m|s42m|s62m|s100m --epochs N --accum N --lr RATE --seed N --tile-side 64|128 --tiles N\n"
         "train50/resume50 options --limit-epochs N\n"
         "Options --epochs N --batch N --accum N --lr RATE --side N --codes N --merges N");
    return 0;
  }
  need(a.size() >= 4, "Expected command, data file and model directory");
  bool synth=a[1]=="synth" || a[1]=="synth-resume" || a[1]=="synth-eval";
  int epochs=10,batch=4,accum=1,side=32,codes=32;
  float lr=.002f;
  string profile=synth?"micro":"av16-micro";
  for(size_t i=4;i<a.size();i++) {
    auto key=a[i],val=take(a,i);
    if(key=="--epochs") epochs=integer(val,1,9999999);
    else if(key=="--batch") batch=integer(val,1,64);
    else if(key=="--accum") accum=integer(val,1,256);
    else if(key=="--lr") lr=real(val);
    else if(key=="--profile" && (a[1]=="train" || a[1]=="synth")) profile=val;
    else if(key=="--side" && a[1]=="synth") side=integer(val,16,128);
    else if(key=="--codes" && a[1]=="synth") codes=integer(val,2,256);
    else throw std::runtime_error("Invalid option "+key);
  }
  int result=synth ? nl_synth_train(a[1].c_str(),a[2].c_str(),a[3].c_str(),profile.c_str(),
                                     side,codes,epochs,batch,accum,lr)
                   : nl_train(a[1].c_str(),a[2].c_str(),a[3].c_str(),profile.c_str(),
                              epochs,batch,accum,lr);
  if(result) throw std::runtime_error(nl_error());
  return 0;
} catch(const std::exception &e) {
  fprintf(stderr,"neulon-train: %s\n",e.what()); return 1;
}
