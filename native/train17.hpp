#pragma once
// NEULM017 trains a conditional Transformer over learned media codebooks.
namespace syn17 {
struct Row {
  string prompt, path, input_image, input_audio;
  bool audio=false;
};
template<class F> void rows(const string &path,F fn) {
  auto f=open_file(path.c_str(),"rb");
  string dir=util::path(util::u8(path).parent_path()), line;
  int number=0;
  for(;;) {
    line.clear(); int ch;
    while((ch=fgetc(f.get()))!=EOF && ch!='\n') {
      need(line.size()<4*1024*1024,"Line exceeds 4 MiB"); line+=char(ch);
    }
    if(line.empty() && ch==EOF) break;
    ++number;
    try {
      if(number==1 && line.starts_with("\xef\xbb\xbf")) line.erase(0,3);
      if(line.find_first_not_of(" \r\t")==string::npos) continue;
      auto j=util::Parser{line}.parse();
      for(auto &[key,v]:j.obj) need(key=="prompt" || key=="image" || key=="audio" ||
          key=="input_image" || key=="input_audio","Unknown synthesis dataset field");
      Row r; r.prompt=j.at("prompt").str();
      auto image=j.get("image"), audio=j.get("audio");
      need(image.empty()!=audio.empty(),"Specify exactly one target image or audio");
      r.audio=!audio.empty(); r.path=util::join(dir,r.audio?audio:image);
      if(!j.get("input_image").empty()) r.input_image=util::join(dir,j.get("input_image"));
      if(!j.get("input_audio").empty()) r.input_audio=util::join(dir,j.get("input_audio"));
      prompt_ids(r.prompt,r.audio);
      fn(r);
    } catch(const std::exception &e) {
      throw std::runtime_error(path+" line "+std::to_string(number)+": "+e.what());
    }
  }
  need(!ferror(f.get()),"Dataset read failed");
}
struct Reservoir {
  int dim; size_t seen=0; std::vector<V> samples; std::mt19937 rng{1701};
  explicit Reservoir(int d):dim(d) {}
  void add(const V &v) {
    need(v.size()%dim==0,"Invalid codec training feature");
    for(size_t i=0;i<v.size();i+=dim) {
      ++seen; size_t index=samples.size();
      if(samples.size()>=2048) index=std::uniform_int_distribution<size_t>(0,seen-1)(rng);
      if(index>=2048) continue;
      V row(v.begin()+i,v.begin()+i+dim);
      if(index==samples.size()) samples.push_back(std::move(row)); else samples[index]=std::move(row);
    }
  }
  void fit(Book &book,bool audio) {
    need(samples.size()>=size_t(book.k),"Not enough target patches for requested codebook");
    V &dst=audio?book.aud:book.img;
    std::vector<size_t> order(samples.size()); std::iota(order.begin(),order.end(),0);
    std::shuffle(order.begin(),order.end(),rng);
    for(int j=0;j<book.k;j++)
      std::copy(samples[order[j]].begin(),samples[order[j]].end(),dst.begin()+j*dim);
    for(int iter=0;iter<12;iter++) {
      std::vector<double> sums(size_t(book.k)*dim,0); std::vector<int> counts(book.k);
      for(auto &x:samples) {
        int id=book.nearest(x.data(),dst,dim); counts[id]++;
        for(int i=0;i<dim;i++) sums[id*dim+i]+=x[i];
      }
      for(int j=0;j<book.k;j++) {
        if(counts[j]) for(int i=0;i<dim;i++) dst[j*dim+i]=float(sums[j*dim+i]/counts[j]);
        else {
          auto &x=samples[std::uniform_int_distribution<size_t>(0,samples.size()-1)(rng)];
          std::copy(x.begin(),x.end(),dst.begin()+j*dim);
        }
      }
    }
  }
};
inline void prepare(av16::Pack &pack,const string &src,const Session &s) {
  rows(src,[&](const Row &r) {
    auto m=av16::media(r.input_image,r.input_audio);
    auto ids=prompt_ids(r.prompt,r.audio);
    auto codes=s.book.encode(target(r.path,r.audio,s.book.side),r.audio);
    int offset=first_code+(r.audio?s.book.k:0);
    av16::Sample sample; sample.media=std::move(m); sample.ids=std::move(ids);
    size_t base=sample.ids.size();
    need(sample.media.prefix()+base+codes.size()<=size_t(s.weights.model.c.context),
         "Target and conditioning exceed context");
    for(int id:codes) sample.ids.push_back(offset+id);
    for(size_t i=0;i<=codes.size();i++) {
      sample.take.push_back(sample.media.prefix()+int(base)-1+int(i));
      sample.labels.push_back(i==codes.size()?1:offset+codes[i]);
    }
    pack.write(sample);
  });
  need(!pack.offsets.empty() && !fflush(pack.file.get()),"Empty or unwritable training pack");
}
inline void train(const string &mode,const string &src,const string &dir,const string &profile,
                  int side,int codes,int epochs,int batch,int accum,float lr) {
  bool fresh=mode=="synth", update=mode!="synth-eval";
  need(fresh || mode=="synth-resume" || !update,"Invalid synthesis training mode");
  need(!dir.empty() && epochs>=1 && epochs<10000000 && batch>=1 && batch<=64 &&
       accum>=1 && accum<=256 && lr>0 && lr<=.1f,"Invalid training options");
  string model=util::join(dir,"model.bin");
  std::unique_ptr<Session> s;
  if(fresh) {
    need(!util::fs::exists(util::u8(model)),"Choose a new model directory or resume");
    std::map<string,omni::Config> profiles={
      {"micro",{first_code+2*codes,32,2,4,512}},
      {"small",{first_code+2*codes,64,3,4,512}},
      {"1m",{first_code+2*codes,96,5,8,512}}};
    need(profiles.count(profile),"Unknown synthesis profile");
    s=std::make_unique<Session>(profiles.at(profile),side,codes);
    Reservoir img(imgdim),aud(auddim);
    rows(src,[&](const Row &r) {
      auto x=target(r.path,r.audio,side);
      (r.audio?aud:img).add(x);
    });
    img.fit(s->book,false); aud.fit(s->book,true);
  } else s=Session::load(model);
  auto c=s->weights.model.c;
  av16::Pack pack; prepare(pack,src,*s);
  if(fresh) { util::fs::create_directories(util::u8(dir)); s->save(model); }
  printf("NEULM017 samples=%zu side=%d codes=%d context=%d\n",pack.offsets.size(),s->book.side,s->book.k,c.context);
  std::vector<size_t> order(pack.offsets.size()); std::iota(order.begin(),order.end(),0);
  std::vector<V> sums;
  if(update) for(auto p:s->weights.model.params) sums.emplace_back(p->x.size(),0.f);
  for(int ep=0;ep<(update?epochs:1);ep++) {
    if(update) {
      std::iota(order.begin(),order.end(),0);
      std::mt19937 rng(97+s->weights.epoch); std::shuffle(order.begin(),order.end(),rng);
    }
    double losses[2]{}; size_t tokens[2]{}, correct[2]{}, pending_tokens=0; int pending=0;
    auto step=[&] {
      if(!pending) return;
      double norm=0;
      for(auto &v:sums) for(float g:v) {double x=g/double(pending_tokens); norm+=x*x;}
      need(std::isfinite(norm),"Nonfinite gradient");
      float scale=float(1./(pending_tokens*std::max(1.,std::sqrt(norm))));
      for(size_t i=0;i<sums.size();i++) {
        auto &g=s->weights.model.params[i]->g;
        for(size_t j=0;j<g.size();j++) {g[j]=sums[i][j]*scale; sums[i][j]=0;}
      }
      s->weights.opt.step(lr); pending=0; pending_tokens=0;
    };
    for(size_t index:order) {
      auto x=pack.read(index,c);
      int modality=x.labels[0]>=first_code+s->book.k;
      if(update) for(auto p:s->weights.model.params) std::fill(p->g.begin(),p->g.end(),0.f);
      auto logits=s->weights.model.forward(x.media,x.ids,x.take);
      auto loss=cross_entropy(logits,x.labels);
      losses[modality]+=loss->x[0]*x.labels.size(); tokens[modality]+=x.labels.size();
      for(int i=0;i<logits->n;i++) {
        auto p=logits->x.begin()+i*logits->d;
        correct[modality]+=int(std::max_element(p,p+logits->d)-p)==x.labels[i];
      }
      if(update) {
        backward(loss);
        for(size_t i=0;i<sums.size();i++) {
          auto &g=s->weights.model.params[i]->g;
          for(size_t j=0;j<g.size();j++) sums[i][j]+=g[j]*x.labels.size();
        }
        pending_tokens+=x.labels.size();
        if(++pending>=batch*accum) step();
      }
    }
    if(update) { step(); ++s->weights.epoch; s->save(model); }
    printf("%s=%d steps=%d image_tokens=%zu image_loss=%.6f image_acc=%.2f%% audio_tokens=%zu audio_loss=%.6f audio_acc=%.2f%%\n",
      update?"epoch":"eval",s->weights.epoch,s->weights.opt.t,tokens[0],
      tokens[0]?losses[0]/tokens[0]:0, tokens[0]?100.*correct[0]/tokens[0]:0,
      tokens[1],tokens[1]?losses[1]/tokens[1]:0,tokens[1]?100.*correct[1]/tokens[1]:0);
    fflush(stdout);
  }
}
} // namespace syn17
