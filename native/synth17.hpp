#pragma once
// Discrete media codecs and conditional generation for NEULM017.
namespace syn17 {
using namespace neulon;
using util::need;
using util::string;
using omni::Ids;
constexpr int image_tag = 260, audio_tag = 261, first_code = 262;
constexpr int imgdim = av16::image_dim, auddim = av16::audio_dim;

inline void write_bytes(FILE *f, const void *p, size_t n) {
  need(!n || fwrite(p, 1, n, f) == n, "Output write failed");
}
inline void u16(std::vector<unsigned char> &b, uint16_t x) {
  b.push_back(x & 255); b.push_back(x >> 8);
}
inline void le32(std::vector<unsigned char> &b, uint32_t x) {
  for (int i = 0; i < 4; ++i) b.push_back((x >> (8*i)) & 255);
}
inline void be32(std::vector<unsigned char> &b, uint32_t x) {
  for (int i = 3; i >= 0; --i) b.push_back((x >> (8*i)) & 255);
}
inline uint32_t crc(const unsigned char *p, size_t n) {
  uint32_t c = ~0u;
  for (size_t i = 0; i < n; ++i) {
    c ^= p[i];
    for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (0xedb88320u & (0u - (c & 1)));
  }
  return ~c;
}
inline void chunk(std::vector<unsigned char> &out, const char *type,
                  const std::vector<unsigned char> &data) {
  be32(out, uint32_t(data.size()));
  size_t start = out.size();
  out.insert(out.end(), type, type + 4);
  out.insert(out.end(), data.begin(), data.end());
  be32(out, crc(out.data() + start, out.size() - start));
}
// PNG with standard zlib stored blocks. Keeps the runtime dependency-free.
inline void png(const string &path, int side, const V &patches) {
  need(side >= 16 && side <= 128 && side % 8 == 0 &&
       patches.size() == size_t(side) * side * 3, "Invalid RGB patches");
  std::vector<unsigned char> raw;
  for (int y = 0; y < side; ++y) {
    raw.push_back(0);
    for (int x = 0; x < side; ++x)
      for (int c = 0; c < 3; ++c) {
        int patch = (y / 8) * (side / 8) + x / 8;
        float v = patches[(((patch * 8 + y % 8) * 8 + x % 8) * 3) + c];
        need(std::isfinite(v), "Nonfinite image");
        raw.push_back((unsigned char)std::lround(std::clamp((v + 1) * 127.5f, 0.f, 255.f)));
      }
  }
  std::vector<unsigned char> z{0x78, 0x01};
  uint32_t a = 1, b = 0;
  for (unsigned char x : raw) { a = (a+x)%65521; b = (b+a)%65521; }
  for (size_t p = 0; p < raw.size();) {
    uint16_t n = uint16_t(std::min(size_t(65535), raw.size()-p));
    z.push_back(p+n == raw.size() ? 1 : 0);
    u16(z,n); u16(z,uint16_t(~n));
    z.insert(z.end(),raw.begin()+p,raw.begin()+p+n); p += n;
  }
  be32(z,(b << 16) | a);
  std::vector<unsigned char> out{137,80,78,71,13,10,26,10}, ihdr;
  be32(ihdr,side); be32(ihdr,side);
  ihdr.insert(ihdr.end(),{8,2,0,0,0});
  chunk(out,"IHDR",ihdr); chunk(out,"IDAT",z); chunk(out,"IEND",{});
  auto f = open_file(path.c_str(),"wbx"); write_bytes(f.get(),out.data(),out.size());
  check(fclose(f.release())==0);
}
inline V image(const string &path, int side) {
  need(side >= 16 && side <= 128 && side % 8 == 0, "Invalid image side");
  auto bytes = util::read(path);
  int w = 0, h = 0;
  std::vector<unsigned char> rgba;
  av16::decode_image((const unsigned char *)bytes.data(), int(bytes.size()), w, h, rgba);
  V out(size_t(side)*side*3);
  auto pixel = [&](int x,int y,int c) {
    auto p = rgba.data() + (size_t(y)*w+x)*4;
    return p[c]*(p[3]/255.f)+127.5f*(1-p[3]/255.f);
  };
  for (int py=0;py<side/8;py++) for (int px=0;px<side/8;px++)
    for (int y=0;y<8;y++) for (int x=0;x<8;x++) {
      double sx=std::clamp((px*8+x+.5)*w/side-.5,0.,double(w-1));
      double sy=std::clamp((py*8+y+.5)*h/side-.5,0.,double(h-1));
      int x0=int(sx),y0=int(sy),x1=std::min(x0+1,w-1),y1=std::min(y0+1,h-1);
      float fx=float(sx-x0),fy=float(sy-y0);
      for (int c=0;c<3;c++) {
        float top=pixel(x0,y0,c)*(1-fx)+pixel(x1,y0,c)*fx;
        float bot=pixel(x0,y1,c)*(1-fx)+pixel(x1,y1,c)*fx;
        out[(((py*(side/8)+px)*8+y)*8+x)*3+c] = (top*(1-fy)+bot*fy)/127.5f-1;
      }
    }
  return out;
}
// Invert the same 40-band log-Mel representation used by AV16.
// Nonnegative multiplicative updates estimate power, then Griffin-Lim
// estimates phase. This is an approximate, non-neural waveform decoder.
inline std::vector<int16_t> waveform(const V &mel) {
  need(!mel.empty() && mel.size()%av16::audio_dim == 0, "Invalid audio features");
  int frames=int(mel.size()/av16::mel_bins);
  need(frames <= av16::max_audio_tokens*av16::frame_pack, "Audio too long");
  constexpr int bins=257, bands=av16::mel_bins, win=400, hop=av16::audio_hop, fftn=512;
  constexpr double tau=6.283185307179586;
  double edges[bands+2], weights[bands][bins]{}, denom[bins]{}, window[win];
  for(int k=0;k<bands+2;k++)
    edges[k]=700*(std::pow(1+8000./700,double(k)/(bands+1))-1);
  for(int k=0;k<bands;k++) for(int j=0;j<bins;j++) {
    double hz=j*(16000./fftn);
    weights[k][j]=std::max(0.,std::min((hz-edges[k])/(edges[k+1]-edges[k]),
                                      (edges[k+2]-hz)/(edges[k+2]-edges[k+1])));
    denom[j]+=weights[k][j];
  }
  for(int i=0;i<win;i++) window[i]=.5-.5*std::cos(tau*i/(win-1));
  std::vector<double> mag(size_t(frames)*bins);
  for(int t=0;t<frames;t++) {
    double target[bands], power[bins]{};
    for(int k=0;k<bands;k++) {
      float v=mel[t*bands+k]; need(std::isfinite(v),"Nonfinite audio");
      target[k]=std::exp(std::clamp(double(v)*10,-18.5,20.));
    }
    for(int j=0;j<bins;j++) {
      for(int k=0;k<bands;k++) power[j]+=weights[k][j]*target[k];
      power[j]=denom[j]>0 ? power[j]/denom[j] : 1e-12;
    }
    for(int iter=0;iter<8;iter++) {
      double ratio[bands]{};
      for(int k=0;k<bands;k++) {
        double pred=1e-12;
        for(int j=0;j<bins;j++) pred+=weights[k][j]*power[j];
        ratio[k]=target[k]/pred;
      }
      for(int j=0;j<bins;j++) if(denom[j]>0) {
        double factor=0;
        for(int k=0;k<bands;k++) factor+=weights[k][j]*ratio[k];
        power[j]*=factor/denom[j];
      }
    }
    for(int j=0;j<bins;j++) mag[t*bins+j]=std::sqrt(std::max(0.,power[j]));
  }
  std::mt19937 rng(97);
  std::uniform_real_distribution<double> phase(0,tau);
  std::vector<std::complex<double>> spec(size_t(frames)*bins);
  for(int t=0;t<frames;t++) for(int j=0;j<bins;j++)
    spec[t*bins+j]=std::polar(mag[t*bins+j],phase(rng));
  int length=(frames-1)*hop+win;
  std::vector<double> signal(length), norm(length);
  for(int t=0;t<frames;t++) for(int i=0;i<win;i++) norm[t*hop+i]+=window[i]*window[i];
  for(int iter=0;iter<=20;iter++) {
    std::fill(signal.begin(),signal.end(),0.);
    for(int t=0;t<frames;t++) {
      std::complex<double> f[fftn]{};
      for(int j=0;j<bins;j++) f[j]=std::conj(spec[t*bins+j]);
      for(int j=1;j<fftn/2;j++) f[fftn-j]=std::conj(f[j]);
      av16::fft(f,fftn);
      for(int i=0;i<win;i++) signal[t*hop+i]+=f[i].real()/fftn*window[i];
    }
    for(int i=0;i<length;i++) if(norm[i]>1e-8) signal[i]/=norm[i];
    if(iter==20) break;
    for(int t=0;t<frames;t++) {
      std::complex<double> f[fftn]{};
      for(int i=0;i<win;i++) f[i]=signal[t*hop+i]*window[i];
      av16::fft(f,fftn);
      for(int j=0;j<bins;j++) {
        double a=std::abs(f[j]);
        spec[t*bins+j]=a>1e-12 ? f[j]*(mag[t*bins+j]/a) :
                               std::complex<double>(mag[t*bins+j],0);
      }
      spec[t*bins]={spec[t*bins].real(),0};
      spec[t*bins+bins-1]={spec[t*bins+bins-1].real(),0};
    }
  }
  int samples=frames*hop, start=win/2;
  need(start+samples<=length,"Invalid synthesis length");
  double peak=1.;
  for(int i=0;i<samples;i++) peak=std::max(peak,std::abs(signal[start+i]));
  std::vector<int16_t> pcm(samples);
  for(int i=0;i<samples;i++) {
    need(std::isfinite(signal[start+i]),"Nonfinite waveform");
    pcm[i]=int16_t(std::lround(std::clamp(signal[start+i]/peak,-1.,1.)*32767));
  }
  return pcm;
}
inline void wav(const string &path,const V &mel) {
  auto pcm=waveform(mel);
  std::vector<unsigned char> b;
  auto tag=[&](const char *s){ b.insert(b.end(),s,s+4); };
  tag("RIFF"); le32(b,36+uint32_t(pcm.size()*2)); tag("WAVE"); tag("fmt ");
  le32(b,16); u16(b,1); u16(b,1); le32(b,16000); le32(b,32000);
  u16(b,2); u16(b,16); tag("data"); le32(b,uint32_t(pcm.size()*2));
  for(int16_t x:pcm) u16(b,uint16_t(x));
  auto f=open_file(path.c_str(),"wbx"); write_bytes(f.get(),b.data(),b.size());
  check(fclose(f.release())==0);
}
struct Book {
  int side=32, k=32;
  V img, aud;
  Book(int side,int k):side(side),k(k) {
    need(side>=16 && side<=128 && side%8==0 && k>=2 && k<=256,"Invalid codec settings");
    img.resize(size_t(k)*imgdim); aud.resize(size_t(k)*auddim);
  }
  int nearest(const float *x,const V &book,int dim) const {
    int best=0; double min=INFINITY;
    for(int j=0;j<k;j++) {
      double d=0; const float *p=book.data()+j*dim;
      for(int i=0;i<dim;i++) { double a=x[i]-p[i]; d+=a*a; }
      if(d<min) { min=d; best=j; }
    }
    return best;
  }
  Ids encode(const V &x,bool audio) const {
    int dim=audio?auddim:imgdim; const auto &v=audio?aud:img;
    need(!x.empty() && x.size()%dim==0,"Invalid codec input");
    Ids ids;
    for(size_t i=0;i<x.size();i+=dim) ids.push_back(nearest(x.data()+i,v,dim));
    return ids;
  }
  V decode(const Ids &ids,bool audio) const {
    int dim=audio?auddim:imgdim; const auto &v=audio?aud:img;
    need(!ids.empty() && ids.size()<=size_t(audio?av16::max_audio_tokens:(side/8)*(side/8)),
         "Invalid code sequence");
    V out; out.reserve(ids.size()*dim);
    for(int id:ids) {
      need(id>=0 && id<k,"Invalid code");
      out.insert(out.end(),v.begin()+id*dim,v.begin()+(id+1)*dim);
    }
    return out;
  }
};
inline V target(const string &path,bool audio,int side) {
  if(!audio) return image(path,side);
  av16::Media m; av16::audio_features(path,m,true); return std::move(m.audio);
}
struct Session {
  Book book;
  av16::Session weights;
  Session(omni::Config c,int side,int codes):book(side,codes),weights(c) {
    need(c.vocab==first_code+2*codes,"Codec vocabulary mismatch");
  }
  void save(const string &path) {
    string tmp=path+".tmp";
    auto f=open_file(tmp.c_str(),"wb");
    write_bytes(f.get(),"NEULM017",8);
    write_bytes(f.get(),&weights.model.c,sizeof(omni::Config));
    int dims[]={book.side,book.k};
    write_bytes(f.get(),dims,sizeof(dims));
    write_bytes(f.get(),book.img.data(),book.img.size()*4);
    write_bytes(f.get(),book.aud.data(),book.aud.size()*4);
    weights.state(f.get(),true);
    check(fclose(f.release())==0);
#ifdef _WIN32
    if(!MoveFileExW(util::wide(tmp).c_str(),util::wide(path).c_str(),
                    MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH))
      throw std::runtime_error("Checkpoint rename failed");
#else
    check(std::rename(tmp.c_str(),path.c_str())==0);
#endif
  }
  static std::unique_ptr<Session> load(const string &path) {
    auto f=open_file(path.c_str(),"rb"); char magic[8]; omni::Config c{}; int dims[2]{};
    need(fread(magic,1,8,f.get())==8 && !memcmp(magic,"NEULM017",8) &&
         fread(&c,sizeof(c),1,f.get())==1 && fread(dims,4,2,f.get())==2,
         "Expected NEULM017 checkpoint");
    c.validate();
    auto s=std::make_unique<Session>(c,dims[0],dims[1]);
    for(V *v:{&s->book.img,&s->book.aud}) {
      need(fread(v->data(),4,v->size(),f.get())==v->size(),"Truncated codebook");
      for(float x:*v) need(std::isfinite(x) && std::abs(x)<=100,"Invalid codebook");
    }
    s->weights.state(f.get(),false);
    return s;
  }
};
inline Ids prompt_ids(const string &prompt,bool audio) {
  need(!prompt.empty() && prompt.size()<=4096,"Invalid prompt length");
  for(size_t i=0;i<prompt.size();) util::next(prompt,i);
  Ids ids{0,2};
  for(unsigned char c:prompt) ids.push_back(4+c);
  ids.push_back(3); ids.push_back(audio?audio_tag:image_tag);
  return ids;
}
inline void output(const Book &book,const string &path,bool audio,const Ids &ids) {
  auto features=book.decode(ids,audio);
  if(audio) wav(path,features);
  else {
    need(int(ids.size())==(book.side/8)*(book.side/8),"Invalid image code count");
    png(path,book.side,features);
  }
}
inline int render(Session &s,bool audio,const string &prompt,const string &image_path,
                  const string &audio_path,const string &out,int limit,float temp,int top_k,uint32_t seed) {
  need(limit>=1 && limit<=av16::max_audio_tokens && temp>=0 && temp<=5 &&
       top_k>=1 && top_k<=256,"Invalid sampling options");
  auto ext=util::u8(out).extension().string();
  for(char &c:ext) if(c>='A' && c<='Z') c+=32;
  need(ext==(audio?".wav":".png"),"Output must be .png or .wav");
  need(!util::fs::exists(util::u8(out)),"Output already exists");
  auto m=av16::media(image_path,audio_path);
  auto ids=prompt_ids(prompt,audio);
  int count=audio?limit:(s.book.side/8)*(s.book.side/8);
  need(m.prefix()+int(ids.size())+count<=s.weights.model.c.context,
       "Prompt and media exceed context");
  av16::Stream stream(s.weights.model);
  stream.reset(s.weights.model.prefix(m));
  T logits;
  for(int id:ids) logits=stream.token(id);
  int lo=first_code+(audio?s.book.k:0), hi=lo+s.book.k;
  Ids codes; std::mt19937 rng(seed);
  for(int t=0;t<count;t++) {
    std::vector<int> choices;
    for(int id=lo;id<hi;id++) choices.push_back(id);
    if(audio && t>0) choices.push_back(1);
    auto &v=logits->x;
    std::stable_sort(choices.begin(),choices.end(),[&](int a,int b){return v[a]>v[b];});
    int id=choices[0];
    if(temp>0) {
      int n=std::min(top_k,int(choices.size())); std::vector<double> prob(n);
      for(int i=0;i<n;i++) prob[i]=std::exp(double(v[choices[i]]-v[choices[0]])/temp);
      id=choices[std::discrete_distribution<int>(prob.begin(),prob.end())(rng)];
    }
    if(id==1) break;
    codes.push_back(id-lo);
    if(t+1<count) logits=stream.token(id);
  }
  output(s.book,out,audio,codes);
  return int(codes.size());
}
inline int reconstruct(Session &s,bool audio,const string &src,const string &out) {
  auto ext=util::u8(out).extension().string();
  for(char &c:ext) if(c>='A' && c<='Z') c+=32;
  need(ext==(audio?".wav":".png") && !util::fs::exists(util::u8(out)),
       "Expected a new .png or .wav output");
  auto ids=s.book.encode(target(src,audio,s.book.side),audio);
  output(s.book,out,audio,ids); return int(ids.size());
}
} // namespace syn17
