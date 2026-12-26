#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <winsock2.h>
#include <ws2tcpip.h>
using Sock = SOCKET;
#define CLOSE closesocket
#else
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>
using Sock = int;
#define CLOSE close
#endif
#include "apps.hpp"
#include <random>
#include <climits>
static string base64(const string &bytes) {
  static constexpr char alphabet[]="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  string out; out.reserve((bytes.size()+2)/3*4);
  for(size_t i=0;i<bytes.size();i+=3) {
    unsigned a=(unsigned char)bytes[i], b=i+1<bytes.size()?(unsigned char)bytes[i+1]:0;
    unsigned c=i+2<bytes.size()?(unsigned char)bytes[i+2]:0, n=(a<<16)|(b<<8)|c;
    out+=alphabet[(n>>18)&63]; out+=alphabet[(n>>12)&63];
    out+=i+1<bytes.size()?alphabet[(n>>6)&63]:'=';
    out+=i+2<bytes.size()?alphabet[n&63]:'=';
  }
  return out;
}
struct TempDir {
  fs::path dir;
  TempDir() {
    std::random_device rng;
    for(int i=0;i<32;i++) {
      auto p=fs::temp_directory_path()/("neulon-"+std::to_string(rng())+"-"+std::to_string(rng()));
      std::error_code ec;
      if(fs::create_directory(p,ec)) {dir=p; return;}
    }
    throw std::runtime_error("Cannot create temporary directory");
  }
  ~TempDir() {if(!dir.empty()) {std::error_code ec; fs::remove_all(dir,ec);}}
};
using SynthHandle=std::unique_ptr<nl_synth,decltype(&nl_synth_close)>;
using UnifiedHandle=std::unique_ptr<nl20,decltype(&nl20_close)>;
using RealHandle=std::unique_ptr<nl50,decltype(&nl50_close)>;
static nl20_options options20(const Json &body) {
  nl20_options o{64,24,0,.9f,1.08f,97};
  auto num=[&](const string &k) -> string {
    auto &v=body.at(k);need(v.type=='n',"Expected numeric option");return v.val;
  };
  if(body.obj.count("max_tokens")) o.max_tokens=integer(num("max_tokens"),1,512);
  if(body.obj.count("top_k")) o.top_k=integer(num("top_k"),1,4096);
  if(body.obj.count("temperature")) o.temperature=real(num("temperature"));
  if(body.obj.count("top_p")) o.top_p=real(num("top_p"));
  if(body.obj.count("penalty")) o.penalty=real(num("penalty"));
  if(body.obj.count("seed")) o.seed=uint32_t(integer(num("seed"),0,INT_MAX));
  return o;
}
struct Connection {
  Sock fd;
  ~Connection() { CLOSE(fd); }
  void reply(int code, const string &body) {
    auto result =
        "HTTP/1.1 " + std::to_string(code) + (code == 200 ? " OK" : " Error") +
        "\r\nContent-Type: application/json; charset=utf-8\r\nConnection: "
        "close\r\nCache-Control: no-store\r\nContent-Length: " +
        std::to_string(body.size()) + "\r\n\r\n" + body;
    for (int sent = 0; sent < int(result.size());) {
      int n = send(fd, result.c_str() + sent, int(result.size()) - sent, 0);
      if (n <= 0)
        break;
      sent += n;
    }
  }
  void handle(nl_model *m, int port, SynthHandle &synth, const string &synth_dir,
              UnifiedHandle &unified,const string &dir20,RealHandle &real50,const string &dir50) {
    string data;
    auto receive = [&]() {
      char buf[4096];
      auto n = recv(fd, buf, sizeof(buf), 0);
      need(n > 0, "Incomplete request");
      data.append(buf, n);
    };
    size_t end;
    while ((end = data.find("\r\n\r\n")) == string::npos) {
      need(data.size() < 8192, "Header too long");
      receive();
    }
    need(end < 8192 && data.find('\0') == string::npos, "Bad headers");
    auto pos = data.find("\r\n");
    auto line = data.substr(0, pos);
    pos += 2;
    std::map<string, string> headers;
    while (pos < end) {
      auto j = data.find("\r\n", pos), sep = data.find(':', pos);
      need(sep < j && sep != pos, "Invalid header");
      string key = data.substr(pos, sep - pos);
      for (auto &c : key) {
        if (c >= 'A' && c <= 'Z')
          c += 32;
        need(c > 32 && c < 127, "Invalid header");
      }
      need(!headers.count(key), "Duplicate header");
      sep++;
      while (sep < j && data[sep] == ' ')
        sep++;
      headers[key] = data.substr(sep, j - sep);
      pos = j + 2;
    }
    auto suffix = ":" + std::to_string(port);
    need((headers["host"] == "localhost" + suffix ||
          headers["host"] == "127.0.0.1" + suffix) &&
             !headers.count("transfer-encoding") && !headers.count("origin"),
         "Use a local non-browser client");
    if (line == "GET /health HTTP/1.1") {
      reply(200,
            string("{\"ok\":true,\"version\":") + quote(nl_version()) + "}");
      return;
    }
    auto get20=[&] {
      if(!unified) unified.reset(nl20_open(dir20.c_str()));
      if(!unified) throw std::runtime_error(nl_error());
    };
    auto get50=[&] {
      need(!dir50.empty(),"Start server with --model50 DIR");
      if(!real50) real50.reset(nl50_open(dir50.c_str()));
      if(!real50) throw std::runtime_error(nl_error());
    };
    if(line=="GET /v5/model HTTP/1.1") {get50();reply(200,nl50_info(real50.get()));return;}
    if(line=="GET /v2/model HTTP/1.1" || line=="GET /v3/model HTTP/1.1") {
      get20();reply(200,nl20_info(unified.get()));return;
    }
    if (line == "GET /v1/model HTTP/1.1") {
      reply(200, nl_info(m));
      return;
    }
    if(line=="GET /v1/synth-model HTTP/1.1") {
      if(!synth) synth.reset(nl_synth_open(synth_dir.c_str()));
      if(!synth) throw std::runtime_error(nl_error());
      reply(200,nl_synth_info(synth.get())); return;
    }
    bool render=line=="POST /v1/render HTTP/1.1";
    bool chat20=line=="POST /v2/chat HTTP/1.1", render20=line=="POST /v2/render HTTP/1.1";
    bool predict50=line=="POST /v5/predict HTTP/1.1",render50=line=="POST /v5/render HTTP/1.1";
    bool embed30=line=="POST /v3/embed HTTP/1.1";
    if (line != "POST /v1/chat HTTP/1.1" && !render && !chat20 && !render20 && !embed30 && !predict50 && !render50) {
      reply(404, R"({"error":"Unknown route"})");
      return;
    }
    need(headers["content-type"].starts_with("application/json"),
         "Expected application/json");
    int n = integer(headers["content-length"], 1, 32768);
    while (data.size() < end + 4 + n)
      receive();
    auto body = Parser{data.substr(end + 4, n)}.parse();
    if(predict50 || render50) {
      for(auto &[key,_]:body.obj)
        need(key=="task" || key=="input" || key=="question" || key=="max_tokens" ||
          (render50 && (key=="kind" || key=="prompt")),"Unsupported v5 field");
      int limit=64;
      if(body.obj.count("max_tokens")) {
        need(body.at("max_tokens").type=='n',"Expected numeric max_tokens");
        limit=integer(body.at("max_tokens").val,1,512);
      }
      get50();
      if(predict50) {
        string task=body.at("task").str(),input=body.get("input"),question=body.get("question");
        const char *result=nl50_predict(real50.get(),task.c_str(),input.c_str(),question.c_str(),limit);
        if(!result) throw std::runtime_error(nl_error());
        reply(200,result);
      } else {
        string kind=body.at("kind").str(),prompt=body.at("prompt").str();
        need(kind=="image" || kind=="audio","Expected image or audio");
        TempDir tmp;string file=path(tmp.dir/(kind=="image"?"output.png":"output.wav"));
        if(nl50_render(real50.get(),kind=="audio",prompt.c_str(),file.c_str(),limit)<0)
          throw std::runtime_error(nl_error());
        reply(200,"{\"mime\":"+quote(kind=="image"?"image/png":"audio/wav")+
          ",\"data_base64\":"+quote(base64(read(file)))+"}");
      }
      return;
    }
    if(embed30) {
      need(body.obj.size()==2 && body.obj.count("kind") && body.obj.count("input"),
           "Expected kind and input");
      string kind=body.at("kind").str(), input=body.at("input").str();
      int k=kind=="text"?0:kind=="image"?1:kind=="audio"?2:-1;
      need(k>=0,"Invalid embedding kind");get20();
      int d=nl30_embed(unified.get(),k,input.c_str(),nullptr,0);
      if(d<0) throw std::runtime_error(nl_error());
      std::vector<float> v(d);
      if(nl30_embed(unified.get(),k,input.c_str(),v.data(),d)<0) throw std::runtime_error(nl_error());
      string json="{\"embedding\":[";
      for(int i=0;i<d;i++) {if(i) json+=",";json+=std::to_string(v[i]);}
      reply(200,json+"],\"dimensions\":"+std::to_string(d)+"}");return;
    }
    if(chat20 || render20) {
      for(auto &[key,_]:body.obj) {
        bool common=key=="image" || key=="audio" || key=="max_tokens" ||
          key=="top_k" || key=="temperature" || key=="top_p" || key=="penalty" || key=="seed";
        need(common || (chat20 && key=="messages") || (render20 && (key=="kind" || key=="prompt")),
             "Unsupported v2 field");
      }
      auto opt=options20(body);
      string image=body.get("image"),audio=body.get("audio");
      get20();
      if(chat20) {
        auto &items=body.at("messages");need(items.type=='[' && !items.list.empty() &&
          items.list.size()<=128,"Expected messages array");
        std::vector<nl20_message> messages;
        for(auto &item:items.list) {
          need(item.type=='{' && item.obj.size()==2,"Invalid message");
          item.at("role").str(); item.at("content").str();
        }
        // Json::str returns a copy, so retain owned strings for the C ABI.
        std::vector<string> roles,contents;
        for(auto &item:items.list) {roles.push_back(item.at("role").str());contents.push_back(item.at("content").str());}
        messages.clear();
        for(size_t i=0;i<roles.size();i++) messages.push_back({roles[i].c_str(),contents[i].c_str()});
        int rc=nl20_complete(unified.get(),messages.data(),int(messages.size()),image.c_str(),audio.c_str(),
                             &opt,nullptr,nullptr);
        if(rc<0) throw std::runtime_error(nl_error());
        reply(200,"{\"text\":"+quote(nl20_text(unified.get()))+",\"status\":"+std::to_string(rc)+"}");
      } else {
        string kind=body.at("kind").str();need(kind=="image" || kind=="audio","Invalid kind");
        TempDir tmp;string file=path(tmp.dir/(kind=="image"?"output.png":"output.wav"));
        int n=nl20_render(unified.get(),kind=="audio",body.at("prompt").str().c_str(),
                          image.c_str(),audio.c_str(),file.c_str(),&opt);
        if(n<0) throw std::runtime_error(nl_error());
        reply(200,"{\"mime\":"+quote(kind=="image"?"image/png":"audio/wav")+
          ",\"codes\":"+std::to_string(n)+",\"data_base64\":"+quote(base64(read(file)))+"}");
      }
      return;
    }
    if(render) {
      for(auto &[key,_]:body.obj)
        need(key=="kind" || key=="prompt" || key=="image" || key=="audio" ||
             key=="max_tokens" || key=="temperature" || key=="top_k" || key=="seed",
             "Unsupported render field");
      string kind=body.at("kind").str(), prompt=body.at("prompt").str();
      need(kind=="image" || kind=="audio","Expected image or audio kind");
      string image=body.get("image"), audio=body.get("audio");
      nl_synth_options opt{64,24,0,97};
      if(body.obj.count("max_tokens")) opt.max_tokens=integer(body.at("max_tokens").val,1,125);
      if(body.obj.count("top_k")) opt.top_k=integer(body.at("top_k").val,1,256);
      if(body.obj.count("temperature")) opt.temperature=real(body.at("temperature").val);
      if(body.obj.count("seed")) opt.seed=uint32_t(integer(body.at("seed").val,0,INT_MAX));
      if(!synth) synth.reset(nl_synth_open(synth_dir.c_str()));
      if(!synth) throw std::runtime_error(nl_error());
      TempDir tmp; string file=path(tmp.dir/(kind=="image"?"output.png":"output.wav"));
      int codes=nl_synth_render(synth.get(),kind=="audio",prompt.c_str(),image.c_str(),
                                audio.c_str(),file.c_str(),&opt);
      if(codes<0) throw std::runtime_error(nl_error());
      auto data64=base64(read(file));
      reply(200,"{\"mime\":"+quote(kind=="image"?"image/png":"audio/wav")+
                ",\"codes\":"+std::to_string(codes)+",\"data_base64\":"+quote(data64)+"}");
      return;
    }
    for (auto &[key, _] : body.obj)
      need(key == "prompt" || key == "max_tokens" || key == "image" || key == "audio",
           "Unsupported request field");
    nl_options o{48, 24, 0, .9f, 1.08f, 0, 1};
    if (body.obj.count("max_tokens"))
      o.max_tokens = integer(body.at("max_tokens").val, 1, 256);
    string image = body.obj.count("image") ? body.at("image").str() : "";
    string audio = body.obj.count("audio") ? body.at("audio").str() : "";
    auto answer = nl_generate(m, body.at("prompt").str().c_str(),
                              image.c_str(), audio.c_str(), &o);
    if (!answer)
      throw std::runtime_error(nl_error());
    reply(200, "{\"text\":" + quote(answer) +
                   ",\"uncertain\":" + (nl_uncertain(m) ? "true" : "false") +
                   ",\"min_token_probability\":" +
                   std::to_string(nl_confidence(m)) + "}");
  }
};
int main(int argc, char **argv) try {
  BackendScope backend_scope;
  auto a = args(argc, argv);
  int port = 8713;
  string dir = join(assets(), "demo16/model"), synth_dir=join(assets(),"demo17/model"),
         dir20=join(assets(),"demo20/model"),dir50;
  auto preferred=join(assets(),"demo30/model/best");
  if(fs::exists(util::u8(join(preferred,"model.bin")))) dir20=preferred;
  for (size_t i = 1; i < a.size(); i++) {
    if (a[i] == "--help") {
      puts("neulon-server [--port 8713] [--model DIR] [--synth-model DIR] [--model20 DIR] [--model50 DIR]");
      return 0;
    }
    auto key = a[i], val = take(a, i);
    if (key == "--port")
      port = integer(val, 1024, 65535);
    else if (key == "--model")
      dir = val;
    else if(key=="--synth-model") synth_dir=val;
    else if(key=="--model20") dir20=val;
    else if(key=="--model50") dir50=val;
    else
      throw std::runtime_error("Unknown option");
  }
  auto m = load_model(dir);
  SynthHandle synth(nullptr,nl_synth_close);
  UnifiedHandle unified(nullptr,nl20_close);
  RealHandle real50(nullptr,nl50_close);
#ifdef _WIN32
  WSADATA ws;
  need(WSAStartup(MAKEWORD(2, 2), &ws) == 0, "Winsock initialization failed");
  DWORD timeout = 5000;
#else
  signal(SIGPIPE, SIG_IGN);
  timeval timeout{5, 0};
#endif
  Connection server{socket(AF_INET, SOCK_STREAM, 0)};
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  need(!bind(server.fd, (sockaddr *)&addr, sizeof addr) &&
           !listen(server.fd, 8),
       "Cannot bind local port");
  printf("neulon %s | http://127.0.0.1:%d | Ctrl+C to stop\n", nl_version(),
         port);
  fflush(stdout);
  for (;;) {
    Connection c{accept(server.fd, nullptr, nullptr)};
    if (c.fd == Sock(-1))
      break;
    setsockopt(c.fd, SOL_SOCKET, SO_RCVTIMEO, (const char *)&timeout,
               sizeof timeout);
    setsockopt(c.fd, SOL_SOCKET, SO_SNDTIMEO, (const char *)&timeout,
               sizeof timeout);
    try {
      c.handle(m.get(), port, synth, synth_dir,unified,dir20,real50,dir50);
    } catch (const std::exception &e) {
      c.reply(400, "{\"error\":" + quote(e.what()) + "}");
    }
  }
  return 0;
} catch (const std::exception &e) {
  fprintf(stderr, "%s\n", e.what());
  return 1;
}
