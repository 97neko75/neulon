#pragma once
inline int synth_cli(const std::vector<string> &a) {
  string cmd=a[1];
  bool audio=cmd=="render-audio" || cmd=="codec-audio";
  bool codec=cmd=="codec-image" || cmd=="codec-audio";
  bool info=cmd=="synth-info";
  need(info || a.size()>=3,"Provide prompt or input file");
  string model, output, image, sound;
  nl_synth_options opt{64,24,0,97};
  for(size_t i=info?2:3;i<a.size();i++) {
    auto key=a[i],val=take(a,i);
    if(key=="--model") model=val;
    else if(key=="--output") output=val;
    else if(key=="--image") image=val;
    else if(key=="--audio") sound=val;
    else if(key=="--limit") opt.max_tokens=integer(val,1,125);
    else if(key=="--top-k") opt.top_k=integer(val,1,256);
    else if(key=="--temp") opt.temperature=real(val);
    else if(key=="--seed") opt.seed=uint32_t(integer(val,0,INT_MAX));
    else throw std::runtime_error("Unknown option "+key);
  }
  need(!model.empty(),"Provide a legacy model with --model DIR");
  std::unique_ptr<nl_synth,decltype(&nl_synth_close)> s(nl_synth_open(model.c_str()),nl_synth_close);
  if(!s) throw std::runtime_error(nl_error());
  if(info) {puts(nl_synth_info(s.get())); return 0;}
  need(!output.empty(),"Provide --output");
  int n=codec?nl_synth_reconstruct(s.get(),audio,a[2].c_str(),output.c_str()):
              nl_synth_render(s.get(),audio,a[2].c_str(),image.c_str(),sound.c_str(),output.c_str(),&opt);
  if(n<0) throw std::runtime_error(nl_error());
  printf("wrote %s (%d codes)\n",output.c_str(),n); return 0;
}
