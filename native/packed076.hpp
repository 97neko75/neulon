#pragma once
// NEULQ076 is an inference-only, CRC-protected single-file container.
// Decoder projection weights are quantized; all other weights stay FP32.
namespace packed076 {
using namespace real050;
using util::need;
using util::string;
using Map=std::map<Node *,infer050::QuantLinear *>;
inline Map mapping(av16::Decoder &m,infer050::Quant &q) {
  Map map;
  auto add=[&](const Model::Linear &l,infer050::QuantLinear &v) {map.emplace(l.w.get(),&v);};
  add(m.head,q.head);
  need(m.blocks.size()==q.layers.size(),"Invalid quantized layer count");
  for(size_t i=0;i<m.blocks.size();i++) {
    auto &l=m.blocks[i];auto &p=q.layers[i];
    add(l.q,p.q);add(l.k,p.k);add(l.v,p.v);add(l.proj,p.proj);
    add(l.gate,p.gate);add(l.up,p.up);add(l.down,p.down);
  }
  return map;
}
inline bool is_file(const string &s) {
  auto p=util::u8(s);return p.extension()==".nlq" && util::fs::is_regular_file(p);
}
inline void tensor(Transfer &t,T p,Map &map,int bits) {
  int dims[]={p->n,p->d};t.bytes(dims,sizeof dims);
  need(dims[0]==p->n && dims[1]==p->d,"Quantized tensor shape mismatch");
  auto it=map.find(p.get());uint8_t tag=it==map.end()?0:uint8_t(bits);t.value(tag);
  need(tag==(it==map.end()?0:bits),"Invalid quantized tensor type");
  if(it==map.end()) {
    size_t n=size_t(p->n)*p->d;
    if(!t.write && p->x.empty()) p->x.resize(n);
    need(p->x.size()==n,"Invalid float tensor");
    t.bytes(p->x.data(),n*sizeof(float));
    if(!t.write) for(float v:p->x) need(std::isfinite(v),"Nonfinite tensor");
  } else {
    auto &q=*it->second;
    t.bytes(q.scale.data(),q.scale.size()*sizeof(float));
    if(bits==8) t.bytes(q.weight.data(),q.weight.size());
    else t.bytes(q.nibble.data(),q.nibble.size());
    if(!t.write) {
      for(float v:q.scale) need(std::isfinite(v) && v>0,"Invalid quantization scale");
      if(bits==8) for(auto v:q.weight) need(v!=-128,"Invalid Q8 value");
      else for(int i=0;i<q.input;i++) for(int j=0;j<q.output;j++)
        need(q.value(i,j)>=-7,"Invalid Q4 value");
    }
  }
}
inline void pack(const string &source,const string &output,int bits) {
  need(bits==4 || bits==8,"Expected Q4 or Q8");
  need(util::u8(output).extension()==".nlq" && !util::fs::exists(util::u8(output)),
       "Output must be a new .nlq file");
  auto m=real050::load(source,true);
  auto &s=*m->base;auto &dec=s.weights->model;
  infer050::Quant quant(dec,bits,true);auto map=mapping(dec,quant);
  string tmp=output+".tmp";
  need(!util::fs::exists(util::u8(tmp)),"Temporary output already exists");
  try {
    auto f=open_file(tmp.c_str(),"wb+");Transfer t{f.get(),true};
    char magic[]="NEULQ076";t.bytes(magic,8);t.value(bits);
    t.value(dec.c);
    int h[]={s.book.side,s.book.k,s.flags,int(s.tok.merges.size()),int(s.tok.alphabet.size())};
    t.bytes(h,sizeof h);t.value(m->fingerprint);
    for(auto &c:s.tok.alphabet) t.value(c);
    for(auto &[a,b]:s.tok.merges) {t.value(a);t.value(b);}
    for(V *v:{&s.book.img,&s.book.aud}) t.bytes(v->data(),v->size()*sizeof(float));
    t.settings(m->state);t.strings(m->images);t.strings(m->audios);t.strings(m->alphabet);
    for(auto p:dec.params) tensor(t,p,map,bits);
    for(auto p:m->heads->params) tensor(t,p,map,bits);
    checkpoint021::seal(f.get(),"NLCRC076");
    need(fclose(f.release())==0,"Quantized file close failed");replace_file(tmp,output);
  } catch(...) {std::error_code ec;util::fs::remove(util::u8(tmp),ec);throw;}
}
inline std::unique_ptr<Model50> load(const string &path) {
  auto f=open_file(path.c_str(),"rb");
  need(!std::fseek(f.get(),0,SEEK_END),"Quantized seek failed");
  long size=std::ftell(f.get());need(size>=64,"Invalid quantized file size");
  std::array<unsigned char,12> tail{};
  need(!std::fseek(f.get(),size-12,SEEK_SET) && std::fread(tail.data(),1,12,f.get())==12,
       "Quantized trailer read failed");
  need(tail==checkpoint021::trailer(checkpoint021::checksum(f.get(),size-12),"NLCRC076"),
       "Quantized file CRC mismatch");
  need(!std::fseek(f.get(),0,SEEK_SET),"Quantized seek failed");
  Transfer t{f.get(),false};char magic[8];int bits=0;omni::Config c{};int h[5];uint64_t fingerprint=0;
  t.bytes(magic,8);t.value(bits);t.value(c);t.bytes(h,sizeof h);t.value(fingerprint);
  need(!std::memcmp(magic,"NEULQ076",8) && (bits==4 || bits==8),"Invalid NEULQ076 header");
  c.validate();
  need(h[2]>=0 && h[2]<=7 && h[3]>=0 && h[3]<=3072 && h[4]>=0 && h[4]<=1536,
       "Invalid quantized metadata");
  auto m=std::make_unique<Model50>();m->base=std::make_unique<uni20::Session>(h[0],h[1]);
  auto &s=*m->base;s.flags=h[2];
  for(int i=0;i<h[4];i++) {unsigned ch;t.value(ch);s.tok.add_char(ch);}
  for(int i=0;i<h[3];i++) {int a,b;t.value(a);t.value(b);s.tok.append(a,b);}
  need(int(s.tok.pieces.size())==c.vocab,"Quantized vocabulary mismatch");
  for(V *v:{&s.book.img,&s.book.aud}) {
    t.bytes(v->data(),v->size()*sizeof(float));
    for(float x:*v) need(std::isfinite(x) && std::abs(x)<=100,"Invalid codebook");
  }
  t.settings(m->state);t.strings(m->images);t.strings(m->audios);t.strings(m->alphabet);
  need(m->images.size()<=4096 && m->audios.size()<=4096 && m->alphabet.size()<=2048,
       "Quantized head metadata too large");
  // Budget includes resident FP32 tensors, compressed decoder weights and heads.
  uint64_t base=scale056::base_params(c.d,c.layers,c.vocab);
  uint64_t qweights=13ull*c.layers*c.d*c.d+uint64_t(c.d)*c.vocab;
  uint64_t scales=11ull*c.layers*c.d+c.vocab;
  uint64_t heads=scale056::head_params(c.d,int(m->images.size()),int(m->audios.size()),int(m->alphabet.size()));
  uint64_t estimate=4*(base-qweights+heads+scales)+(bits==8?qweights:(qweights+1)/2);
  uint64_t limit=budget056::limit_bytes();
  need(!limit || estimate<=limit,"Quantized weights exceed NEULON_RAM_MB");
  // Deferred linear allocation avoids ever materializing FP32 decoder matrices.
  s.weights=std::make_unique<av16::Session>(c,97,true,true);
  auto &dec=s.weights->model;
  m->quant=std::make_shared<infer050::Quant>(dec,bits,false);auto map=mapping(dec,*m->quant);
  m->heads=std::make_shared<Heads>(c.d,int(m->images.size()),int(m->audios.size()),int(m->alphabet.size()));
  Map none;
  for(auto p:dec.params) tensor(t,p,map,bits);
  for(auto p:m->heads->params) tensor(t,p,none,bits);
  for(auto p:dec.params) V().swap(p->g);
  for(auto p:m->heads->params) V().swap(p->g);
  m->heads->opt.reset();
  need(std::ftell(f.get())==size-12,"Unexpected quantized trailing data");
  m->fingerprint=fingerprint;m->inference_handle=true;m->compact_quant=true;m->disk_bits=bits;
  s.checksum_verified=true;return m;
}
} // namespace packed076
