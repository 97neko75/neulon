#pragma once
// Media readers for the 050 task head. WAV data is read in bounded chunks.
namespace media050 {
using util::need;
using util::string;
using neulon::V;
inline uint32_t u32(const unsigned char *p) {
  return uint32_t(p[0]) | uint32_t(p[1])<<8 | uint32_t(p[2])<<16 | uint32_t(p[3])<<24;
}
inline unsigned u16(const unsigned char *p) {return p[0] | unsigned(p[1])<<8;}
inline void put16(string &s,uint32_t n) {s+=char(n);s+=char(n>>8);}
inline void put32(string &s,uint32_t n) {put16(s,n);put16(s,n>>16);}
inline int64_t tell(FILE *f) {
#ifdef _WIN32
  return _ftelli64(f);
#else
  return ftello(f);
#endif
}
inline bool seek(FILE *f,int64_t p,int whence=SEEK_SET) {
#ifdef _WIN32
  return _fseeki64(f,p,whence)==0;
#else
  return fseeko(f,p,whence)==0;
#endif
}
struct Wav {
  File f;
  unsigned rate=0,channels=0;
  int64_t offset=0,frames=0;
  explicit Wav(const string &path):f(open_file(path.c_str(),"rb")) {
    unsigned char h[16];
    auto read=[&](void *p,size_t n){need(fread(p,1,n,f.get())==n,"Truncated WAV");};
    need(seek(f.get(),0,SEEK_END),"WAV seek failed");int64_t size=tell(f.get());
    need(size>=44 && seek(f.get(),0),"Invalid WAV size");read(h,12);
    need(!memcmp(h,"RIFF",4) && !memcmp(h+8,"WAVE",4),"Expected RIFF/WAVE");
    int64_t limit=std::min(size,int64_t(u32(h+4))+8),bytes=0;
    bool fmt=false;
    for(int chunks=0; chunks<10000 && tell(f.get())+8<=limit;chunks++) {
      read(h,8);uint32_t n=u32(h+4);int64_t p=tell(f.get());
      need(p>=0 && int64_t(n)<=limit-p,"Invalid WAV chunk size");
      if(!memcmp(h,"fmt ",4)) {
        need(n>=16,"Invalid WAV format");read(h,16);
        need(u16(h)==1 && u16(h+14)==16,"Expected PCM16 WAV");
        channels=u16(h+2);rate=u32(h+4);
        need((channels==1 || channels==2) && rate>=8000 && rate<=192000 &&
             u16(h+12)==channels*2,"Invalid WAV channels or rate");fmt=true;
      } else if(!memcmp(h,"data",4) && !offset) {offset=p;bytes=n;}
      if(fmt && offset) break;
      need(seek(f.get(),p+n+(n&1)),"WAV seek failed");
    }
    need(fmt && offset && bytes>=channels*2 && bytes%(channels*2)==0,"Missing WAV data");
    frames=bytes/(channels*2);
  }
  double seconds() const {return double(frames)/rate;}
  string chunk(int64_t a,int64_t b) {
    need(a>=0 && b>a && b<=frames && b-a<=int64_t(rate)*10,"WAV chunk must be 0..10 seconds");
    size_t bytes=size_t(b-a)*channels*2;
    string out;out.reserve(44+bytes);out+="RIFF";put32(out,uint32_t(36+bytes));
    out+="WAVEfmt ";put32(out,16);put16(out,1);put16(out,channels);
    put32(out,rate);put32(out,rate*channels*2);put16(out,channels*2);put16(out,16);
    out+="data";put32(out,uint32_t(bytes));out.resize(44+bytes);
    need(seek(f.get(),offset+a*channels*2) && fread(out.data()+44,1,bytes,f.get())==bytes,
         "WAV chunk read failed");
    return out;
  }
  av16::Media features(double start=0,double end=-1,int *nframes=nullptr) {
    if(end<0) end=seconds();
    need(std::isfinite(start) && std::isfinite(end) && start>=0 && end>start &&
         end<=seconds()+1e-6 && end-start<=10.000001,"Invalid WAV segment, maximum 10 seconds");
    auto a=std::clamp(int64_t(std::llround(start*rate)),int64_t(0),frames);
    auto b=std::clamp(int64_t(std::llround(end*rate)),int64_t(0),frames);
    av16::Media m;int n=av16::audio_features_bytes(chunk(a,b),m,true);
    if(nframes) *nframes=n;
    return m;
  }
};
struct Tile {av16::Media m;int x=0,y=0;};
struct Tiles {std::vector<Tile> tiles;int cols=0,rows=0,width=0,height=0;};
inline Tiles image(const string &path,int side,int max_tiles) {
  need((side==64 || side==128) && max_tiles>=1 && max_tiles<=16,"Invalid tile settings");
  auto bytes=util::read(path);int w=0,h=0;std::vector<unsigned char> pixels;
  av16::decode_image((const unsigned char *)bytes.data(),int(bytes.size()),w,h,pixels);
  Tiles out;out.width=w;out.height=h;
  int cols=std::clamp((w+side-1)/side,1,4),rows=std::clamp((h+side-1)/side,1,4);
  while(cols*rows>max_tiles) {
    if(cols>=rows && cols>1) --cols;else --rows;
  }
  out.cols=cols;out.rows=rows;
  auto pixel=[&](int x,int y,int c) {
    auto p=&pixels[(size_t(y)*w+x)*4];float a=p[3]/255.f;
    return p[c]*a+127.5f*(1-a);
  };
  auto make=[&](double left,double top,double right,double bottom,int tx,int ty) {
    Tile t;t.x=tx;t.y=ty;
    double cw=right-left,ch=bottom-top,scale=std::min(1.,side/std::max(cw,ch));
    int rw=std::max(1,int(std::round(cw*scale))),rh=std::max(1,int(std::round(ch*scale)));
    auto &m=t.m;m.cols=(rw+7)/8;m.rows=(rh+7)/8;
    m.image.resize(size_t(m.images())*av16::image_dim);
    for(int py=0;py<m.rows;py++) for(int px=0;px<m.cols;px++)
      for(int y=0;y<8;y++) for(int x=0;x<8;x++) {
        double sx=std::clamp(left+(std::min(px*8+x,rw-1)+.5)*cw/rw-.5,0.,double(w-1));
        double sy=std::clamp(top+(std::min(py*8+y,rh-1)+.5)*ch/rh-.5,0.,double(h-1));
        int x0=int(sx),y0=int(sy),x1=std::min(x0+1,w-1),y1=std::min(y0+1,h-1);
        float fx=float(sx-x0),fy=float(sy-y0);
        for(int c=0;c<3;c++) {
          float a=pixel(x0,y0,c)*(1-fx)+pixel(x1,y0,c)*fx;
          float b=pixel(x0,y1,c)*(1-fx)+pixel(x1,y1,c)*fx;
          m.image[(((py*m.cols+px)*8+y)*8+x)*3+c]=(a*(1-fy)+b*fy)/127.5f-1;
        }
      }
    m.validate();out.tiles.push_back(std::move(t));
  };
  if(cols*rows>1) make(0,0,w,h,4,4); // Global thumbnail.
  for(int y=0;y<rows;y++) for(int x=0;x<cols;x++)
    make(double(w)*x/cols,double(h)*y/rows,double(w)*(x+1)/cols,double(h)*(y+1)/rows,x,y);
  return out;
}
// Two 10 ms log-Mel frames per input row. The last frame is padded if needed.
inline neulon::T audio_rows(const av16::Media &m,int frames) {
  need(frames>0 && frames<=m.audios()*av16::frame_pack,"Invalid audio frame count");
  auto x=neulon::tensor((frames+1)/2,2*av16::mel_bins);
  for(int i=0;i<x->n;i++) for(int j=0;j<x->d;j++) {
    int k=i*x->d+j;x->x[k]=k<int(m.audio.size())?m.audio[k]:float(std::log(1e-8)/10.);
  }
  return x;
}
inline std::vector<string> chars(const string &text) {
  std::vector<string> out;
  for(size_t i=0;i<text.size();) {size_t p=i;util::next(text,i);out.push_back(text.substr(p,i-p));}
  return out;
}
inline size_t edit(const std::vector<string> &a,const std::vector<string> &b) {
  std::vector<size_t> row(b.size()+1);std::iota(row.begin(),row.end(),0);
  for(size_t i=0;i<a.size();i++) {
    size_t prev=row[0];row[0]=i+1;
    for(size_t j=0;j<b.size();j++) {
      size_t old=row[j+1];row[j+1]=std::min({row[j]+1,old+1,prev+size_t(a[i]!=b[j])});prev=old;
    }
  }
  return row.back();
}
} // namespace media050
