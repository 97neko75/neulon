#pragma once
inline int train20_cli(const std::vector<string> &a) {
  need(a.size()>=4,"Expected train20|resume20|eval20 CORPUS MODEL_DIR");
  nl20_train_options o{"micro","",32,32,256,10,4,1,.002f};
  string profile="micro",validation;
  bool fresh=a[1]=="train20";
  for(size_t i=4;i<a.size();i++) {
    string key=a[i];
    if(key=="--reset-best" && a[1]=="resume20") {o.reset_best=1;continue;}
    string v=take(a,i);
    if(key=="--profile" && fresh) profile=v;
    else if(key=="--validation" && a[1]!="eval20") validation=v;
    else if(key=="--side" && fresh) o.side=integer(v,16,128);
    else if(key=="--codes" && fresh) o.codes=integer(v,2,256);
    else if(key=="--merges" && fresh) o.merges=integer(v,0,2048);
    else if(key=="--epochs") o.epochs=integer(v,1,9999999);
    else if(key=="--batch") o.batch=integer(v,1,64);
    else if(key=="--accum") o.accumulation=integer(v,1,256);
    else if(key=="--lr") o.lr=real(v);
    else throw std::runtime_error("Unknown option "+key);
  }
  o.profile=profile.c_str();o.validation=validation.c_str();
  int rc=nl20_train(a[1].c_str(),a[2].c_str(),a[3].c_str(),&o);
  if(rc<0) throw std::runtime_error(nl_error());
  return 0;
}
