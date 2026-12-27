#pragma once
namespace real050 {
inline void replace_file(const string &src,const string &dst) {
#ifdef _WIN32
  need(MoveFileExW(util::wide(src).c_str(),util::wide(dst).c_str(),
      MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH)!=0,"Checkpoint rename failed");
#else
  need(std::rename(src.c_str(),dst.c_str())==0,"Checkpoint rename failed");
#endif
}
struct Transfer {
  FILE *f;bool write;
  void bytes(void *p,size_t n) {
    if(n) need((write?fwrite(p,1,n,f):fread(p,1,n,f))==n,"050 checkpoint read/write failed");
  }
  template<class T> void value(T &v) {bytes(&v,sizeof(v));}
  void strings(std::vector<string> &v) {
    uint32_t n=uint32_t(v.size());value(n);
    need(n<=4096,"Invalid vocabulary size");if(!write) v.resize(n);
    for(auto &s:v) {
      uint32_t len=uint32_t(s.size());value(len);need(len>0 && len<=4096,"Invalid vocabulary entry");
      if(!write) s.resize(len);bytes(s.data(),len);
      for(size_t i=0;i<s.size();) util::next(s,i);
    }
    if(!write) need(std::is_sorted(v.begin(),v.end()) &&
      std::adjacent_find(v.begin(),v.end())==v.end(),"Invalid vocabulary ordering");
  }
  void settings(Settings &s) {
    for(uint32_t *v:{&s.epochs,&s.completed,&s.steps,&s.seed,&s.accum,&s.side,&s.tiles}) value(*v);
    value(s.train_hash);value(s.val_hash);value(s.lr);
    need(s.epochs>0 && s.epochs<=100000 && s.completed<=s.epochs &&
      s.accum>=1 && s.accum<=256 && (s.side==64 || s.side==128) &&
      s.tiles>=1 && s.tiles<=16 && std::isfinite(s.lr) && s.lr>0 && s.lr<=.1f,"Invalid 050 settings");
  }
  void heads(Heads &h) {
    value(h.opt->t);need(h.opt->t>=0 && h.opt->t<INT_MAX,"Invalid optimizer step");
    for(size_t i=0;i<h.params.size();i++) for(V *v:{&h.params[i]->x,&h.opt->m[i],&h.opt->v[i]}) {
      bytes(v->data(),v->size()*sizeof(float));
      if(!write) for(float x:*v) need(std::isfinite(x) && (v!=&h.opt->v[i] || x>=0),"Invalid head weights");
    }
  }
};
inline void Model50::save(const string &dir) {
  need(!base->weights->inference_only,"Cannot save an inference-only model");
  int next=slot==0?1:0;
  string folder=util::join(dir,"slot"+std::to_string(next)),base_dir=util::join(folder,"base");
  util::fs::create_directories(util::u8(base_dir));
  base->trainer={};base->best=INFINITY;
  string base_path=util::join(base_dir,"model.bin");
  uint64_t hash=base->save(base_path,true);
  string out=util::join(folder,"heads.bin"),tmp=out+".tmp";
  auto f=open_file(tmp.c_str(),"wb+");Transfer t{f.get(),true};
  char magic[]="NEULM050";t.bytes(magic,8);t.value(hash);
  t.settings(state);t.strings(images);t.strings(audios);t.strings(alphabet);t.heads(*heads);
  checkpoint021::seal(f.get(),"NLCRC050");
  need(fclose(f.release())==0,"050 checkpoint close failed");replace_file(tmp,out);
  string pointer=util::join(dir,"CURRENT"),ptmp=pointer+".tmp";
  auto pf=open_file(ptmp.c_str(),"wb");
  char val=char('0'+next);need(fwrite(&val,1,1,pf.get())==1,"Pointer write failed");
  need(fclose(pf.release())==0,"Pointer close failed");replace_file(ptmp,pointer);slot=next;
}
inline std::unique_ptr<Model50> load_slot(const string &dir,int slot,bool inference_only=false) {
  string folder=util::join(dir,"slot"+std::to_string(slot));
  string path=util::join(folder,"heads.bin"),base_path=util::join(folder,"base/model.bin");
  auto f=open_file(path.c_str(),"rb");
  need(media050::seek(f.get(),0,SEEK_END),"Checkpoint seek failed");
  int64_t size=media050::tell(f.get());
  need(size>=20 && size<=INT_MAX,"Invalid 050 checkpoint size");
  std::array<unsigned char,12> tail;
  need(media050::seek(f.get(),size-12) && fread(tail.data(),1,12,f.get())==12,"Invalid 050 trailer");
  uint64_t fingerprint=0;
  auto crc=checkpoint021::checksum(f.get(),long(size-12),&fingerprint);
  need(!memcmp(tail.data(),"NLCRC050",8) && tail==checkpoint021::trailer(crc,"NLCRC050"),
       "050 checkpoint checksum mismatch");
  // The head contains the verified base-model hash, so this identifies both.
  fingerprint=checkpoint021::hash_update(fingerprint,tail.data(),tail.size());
  need(media050::seek(f.get(),0),"Checkpoint seek failed");
  Transfer t{f.get(),false};char magic[8];t.bytes(magic,8);need(!memcmp(magic,"NEULM050",8),"Expected NEULM050");
  auto m=std::make_unique<Model50>();uint64_t hash=0;t.value(hash);

  t.settings(m->state);t.strings(m->images);t.strings(m->audios);t.strings(m->alphabet);
  need(m->images.size()<=4096 && m->audios.size()<=4096 && m->alphabet.size()<=2048,"050 vocabulary too large");
  m->base=Session::load(base_path,&hash,inference_only);m->make_heads(inference_only);t.heads(*m->heads);
  if(inference_only) {
    for(auto p:m->heads->params) V().swap(p->g);
    m->heads->opt->m.clear();m->heads->opt->v.clear();
  }
  need(media050::tell(f.get())==size-12,"Unexpected 050 checkpoint data");
  m->slot=slot;m->fingerprint=fingerprint;return m;
}
inline std::unique_ptr<Model50> load(const string &dir,bool inference_only=false) {
  auto p=util::read(util::join(dir,"CURRENT"),16);
  need(p=="0" || p=="1","Invalid 050 CURRENT pointer");
  int slot=p[0]-'0';
  try {return load_slot(dir,slot,inference_only);}
  catch(const std::exception &first) {
    try {
      auto m=load_slot(dir,1-slot,inference_only);
      fprintf(stderr,"Warning: recovered previous checkpoint: %s\n",first.what());return m;
    } catch(...) {throw std::runtime_error(string("Both 050 checkpoints unavailable: ")+first.what());}
  }
}
} // namespace real050
