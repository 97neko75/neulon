#pragma once
inline int train030_cli(const std::vector<string> &a) {
  need(a.size()>=4,"Expected train30|resume30|eval30 CORPUS MODEL_DIR");
  bool fresh=a[1]=="train30";
  nl30_options o;nl30_default_options(&o);
  string init,pairs,validation,pval,profile="small";
  for(size_t i=4;i<a.size();i++) {
    string key=a[i],v=take(a,i);
    if(key=="--pairs") pairs=v;
    else if(key=="--validation") validation=v;
    else if(key=="--pair-validation") pval=v;
    else if(key=="--limit-epochs" && a[1]!="eval30") o.limit_epochs=integer(v,1,100000);
    else if(!fresh) throw std::runtime_error("Only dataset paths and limit are accepted for resume/eval");
    else if(key=="--init") init=v;
    else if(key=="--profile") profile=v;
    else if(key=="--side") o.side=integer(v,16,128);
    else if(key=="--codes") o.codes=integer(v,2,256);
    else if(key=="--merges") o.merges=integer(v,0,2048);
    else if(key=="--epochs") o.epochs=integer(v,1,100000);
    else if(key=="--batch") o.batch=integer(v,2,16);
    else if(key=="--accum") o.accumulation=integer(v,1,64);
    else if(key=="--warmup") o.warmup=integer(v,0,INT_MAX-1);
    else if(key=="--patience") o.patience=integer(v,0,100000);
    else if(key=="--seed") o.seed=integer(v,0,INT_MAX-1);
    else if(key=="--lr") o.lr=real(v);
    else if(key=="--decay") o.decay=real(v);
    else if(key=="--align-weight") o.alignment=real(v);
    else if(key=="--temperature") o.temperature=real(v);
    else if(key=="--clip") o.clip=real(v);
    else throw std::runtime_error("Unknown option "+key);
  }
  o.init=init.empty()?nullptr:init.c_str();o.pairs=pairs.empty()?nullptr:pairs.c_str();
  o.validation=validation.empty()?nullptr:validation.c_str();
  o.pair_validation=pval.empty()?nullptr:pval.c_str();o.profile=profile.c_str();
  if(nl30_train(a[1].c_str(),a[2].c_str(),a[3].c_str(),&o)<0)
    throw std::runtime_error(nl_error());
  return 0;
}
