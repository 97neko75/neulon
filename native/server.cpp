#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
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
#include "default075.hpp"
#include <random>
#include <climits>
#include <csignal>
#include <condition_variable>
#include <thread>
#include "scheduler065.hpp"
#ifdef _WIN32
#include <windows.h>
#else
#include <sys/select.h>
#include <poll.h>
#endif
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
// The registry owns the original handles. Worker handles share their weights
// and keep independent output, history and KV state.
struct Registry {
  string synth_dir,dir20,dir50;
  SynthHandle synth{nullptr,nl_synth_close};
  UnifiedHandle unified{nullptr,nl20_close};
  RealHandle real{nullptr,nl50_close};
  std::mutex mutex,legacy;
  uint64_t kv_per_worker=0;
  SynthHandle fork_synth() {
    std::lock_guard lock(mutex);
    need(!synth_dir.empty(),"Start server with --synth-model DIR");
    if(!synth) synth.reset(nl_synth_open(synth_dir.c_str()));
    if(!synth) throw std::runtime_error(nl_error());
    SynthHandle out(nl_synth_fork(synth.get()),nl_synth_close);
    if(!out) throw std::runtime_error(nl_error());return out;
  }
  UnifiedHandle fork20() {
    std::lock_guard lock(mutex);
    need(!dir20.empty(),"Start server with --model20 DIR");
    if(!unified) unified.reset(nl20_open(dir20.c_str()));
    if(!unified) throw std::runtime_error(nl_error());
    UnifiedHandle out(nl20_fork(unified.get()),nl20_close);
    if(!out) throw std::runtime_error(nl_error());return out;
  }
  RealHandle fork50() {
    std::lock_guard lock(mutex);
    need(!dir50.empty(),"Start server with --model50 DIR");
    if(!real) real.reset(nl50_open(dir50.c_str()));
    if(!real) throw std::runtime_error(nl_error());
    RealHandle out(nl50_fork(real.get()),nl50_close);
    if(!out || nl50_set_kv_budget(out.get(),kv_per_worker)<0) throw std::runtime_error(nl_error());
    return out;
  }
};
struct WorkerModels {
  SynthHandle synth{nullptr,nl_synth_close};
  UnifiedHandle unified{nullptr,nl20_close};
  RealHandle real50{nullptr,nl50_close};
};
static bool readable(Sock fd,int milliseconds) {
#ifdef _WIN32
  fd_set set;FD_ZERO(&set);FD_SET(fd,&set);
  timeval tv{milliseconds/1000,(milliseconds%1000)*1000};
  return select(0,&set,nullptr,nullptr,&tv)>0;
#else
  pollfd p{fd,POLLIN,0};
  return poll(&p,1,milliseconds)>0 && (p.revents&(POLLIN|POLLHUP|POLLERR));
#endif
}
// On rejection, consume a bounded request first. A client may still be writing
// its body when accept returns, and closing early can produce EPIPE or a reset.
static void read_rejected_request(Sock fd) {
  auto until=scheduler065::Clock::now()+std::chrono::milliseconds(1000);
  std::string data;data.reserve(4096);
  size_t expected=std::string::npos;
  while(data.size()<64*1024) {
    auto left=std::chrono::duration_cast<std::chrono::milliseconds>(until-scheduler065::Clock::now()).count();
    if(left<=0 || !readable(fd,int(left))) break;
    char buf[4096];int n=recv(fd,buf,int(std::min(sizeof buf,64*1024-data.size())),0);
    if(n<=0) break;
    data.append(buf,size_t(n));
    if(expected==std::string::npos) {
      auto end=data.find("\r\n\r\n");
      if(end!=std::string::npos) {
        size_t length=0;
        std::string headers=data.substr(0,end);
        for(char &c:headers) if(c>='A' && c<='Z') c+=32;
        auto pos=headers.find("\r\ncontent-length:");
        if(pos!=std::string::npos) {
          const char *start=headers.c_str()+pos+17;char *tail=nullptr;
          unsigned long value=std::strtoul(start,&tail,10);
          if(tail!=start) length=std::min(size_t(value),size_t(64*1024));
        }
        expected=end+4+length;
      }
    }
    if(expected!=std::string::npos && data.size()>=expected) break;
  }
}
// Closing a socket with unread request bytes can reset the TCP connection
// before the client receives the 503. Bound the drain to keep overload cheap.
static void finish_rejected(Sock fd) {
#ifdef _WIN32
  shutdown(fd,SD_SEND);
#else
  shutdown(fd,SHUT_WR);
#endif
  auto until=scheduler065::Clock::now()+std::chrono::milliseconds(100);
  size_t remaining=64*1024;char buf[4096];
  while(remaining && scheduler065::Clock::now()<until && readable(fd,5)) {
    int n=recv(fd,buf,int(std::min(remaining,sizeof buf)),0);
    if(n<=0) break;
    remaining-=size_t(n);
  }
}
struct RequestControl {
  Sock fd;
  scheduler065::Deadline deadline;
  scheduler065::Time last_probe{};
  bool disconnected=false;
  bool cancelled() {
    if(deadline.timed_out() || deadline.stopped() || disconnected) return true;
    auto now=scheduler065::Clock::now();
    if(now-last_probe>=std::chrono::milliseconds(50)) {
      last_probe=now;
      if(readable(fd,0)) {
        char c;
        if(recv(fd,&c,1,MSG_PEEK)<=0) disconnected=true;
      }
    }
    return disconnected;
  }
  static int callback(void *p) {return static_cast<RequestControl *>(p)->cancelled()?1:0;}
};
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
  RequestControl *control=nullptr;
  scheduler065::Metrics *metrics=nullptr;
  bool used_real50=false;
  ~Connection() { CLOSE(fd); }
  bool send_raw(const string &data) {
    for(size_t pos=0;pos<data.size();) {
#ifdef MSG_NOSIGNAL
      constexpr int flags=MSG_NOSIGNAL;
#else
      constexpr int flags=0;
#endif
      int n=send(fd,data.data()+pos,int(data.size()-pos),flags);
      if(n<=0) return false;
      pos+=size_t(n);
    }
    return true;
  }
  struct Stream075 {Connection *connection;RequestControl *control;};
  static int chunk075(const char *chunk,void *p) {
    auto &s=*static_cast<Stream075 *>(p);
    return s.connection->send_raw("{\"delta\":"+quote(chunk)+"}\n")?0:1;
  }
  static int cancel075(void *p) {
    auto &s=*static_cast<Stream075 *>(p);
    return s.control && s.control->cancelled();
  }
  void reply(int code, const string &body) {
    if(code==200 && control && control->deadline.timed_out()) {
      reply(504,R"({"error":"Request timed out"})");return;
    }
    auto result =
        "HTTP/1.1 " + std::to_string(code) + (code == 200 ? " OK" : " Error") +
        "\r\nContent-Type: application/json; charset=utf-8\r\nConnection: "
        "close\r\nCache-Control: no-store\r\nContent-Length: " +
        std::to_string(body.size()) + "\r\n\r\n" + body;
    for (int sent = 0; sent < int(result.size());) {
#ifdef MSG_NOSIGNAL
      constexpr int send_flags=MSG_NOSIGNAL;
#else
      constexpr int send_flags=0;
#endif
      int n = send(fd, result.c_str() + sent, int(result.size()) - sent, send_flags);
      if (n <= 0)
        break;
      sent += n;
    }
  }
  void handle(nl_model *m,int port,WorkerModels &worker,Registry &registry) {
    auto &synth=worker.synth;auto &unified=worker.unified;auto &real50=worker.real50;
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
    if(line=="GET /stats HTTP/1.1") {reply(200,metrics->json());return;}
    auto get20=[&] {
      if(!unified) unified=registry.fork20();
      if(!unified) throw std::runtime_error(nl_error());
    };
    auto get50=[&] {
      if(!real50) real50=registry.fork50();
      if(!real50) throw std::runtime_error(nl_error());
    };
    if(line=="GET /v5/model HTTP/1.1") {get50();reply(200,nl50_info(real50.get()));return;}
    if(line=="GET /v2/model HTTP/1.1" || line=="GET /v3/model HTTP/1.1") {
      get20();reply(200,nl20_info(unified.get()));return;
    }
    if (line == "GET /v1/model HTTP/1.1") {
      need(m!=nullptr,"Start server with --model DIR");
      reply(200, nl_info(m));
      return;
    }
    if(line=="GET /v1/synth-model HTTP/1.1") {
      if(!synth) synth=registry.fork_synth();
      if(!synth) throw std::runtime_error(nl_error());
      reply(200,nl_synth_info(synth.get())); return;
    }
    bool render=line=="POST /v1/render HTTP/1.1";
    bool chat20=line=="POST /v2/chat HTTP/1.1", render20=line=="POST /v2/render HTTP/1.1";
    bool chat50=line=="POST /v5/chat HTTP/1.1";
    bool chat75=line=="POST /v7/chat HTTP/1.1";
    bool predict50=line=="POST /v5/predict HTTP/1.1",render50=line=="POST /v5/render HTTP/1.1";
    bool embed30=line=="POST /v3/embed HTTP/1.1";
    if (line != "POST /v1/chat HTTP/1.1" && !render && !chat20 && !render20 && !embed30 && !predict50 && !render50 && !chat50 && !chat75) {
      reply(404, R"({"error":"Unknown route"})");
      return;
    }
    need(headers["content-type"].starts_with("application/json"),
         "Expected application/json");
    int n = integer(headers["content-length"], 1, 32768);
    while (data.size() < end + 4 + n)
      receive();
    auto body = Parser{data.substr(end + 4, n)}.parse();
    if(chat75) {
      for(auto &[key,_]:body.obj)
        need(key=="messages" || key=="max_tokens" || key=="temperature" || key=="top_k" ||
          key=="top_p" || key=="repetition_penalty" || key=="seed" || key=="stream" ||
          key=="timeout_ms","Unsupported v7 field");
      nl070_chat_options opt;nl070_chat_defaults(&opt);
      auto num=[&](const string &key) -> string {
        need(body.at(key).type=='n',"Expected numeric option");return body.at(key).val;
      };
      if(body.obj.count("max_tokens")) opt.max_tokens=integer(num("max_tokens"),1,512);
      if(body.obj.count("top_k")) opt.top_k=integer(num("top_k"),1,4096);
      if(body.obj.count("top_p")) opt.top_p=real(num("top_p"));
      if(body.obj.count("temperature")) opt.temperature=real(num("temperature"));
      if(body.obj.count("repetition_penalty")) opt.repetition_penalty=real(num("repetition_penalty"));
      if(body.obj.count("seed")) opt.seed=integer(num("seed"),0,INT_MAX);
      bool stream=false;
      if(body.obj.count("stream")) {
        auto &v=body.at("stream");need(v.type=='b',"Expected boolean stream");stream=v.val=="true";
      }
      if(body.obj.count("timeout_ms")) control->deadline.shorten(integer(num("timeout_ms"),1,600000));
      auto &items=body.at("messages");
      need(items.type=='[' && !items.list.empty() && items.list.size()<=128,"Expected messages array");
      std::vector<string> roles,contents;std::vector<nl20_message> messages;
      for(auto &item:items.list) {
        need(item.type=='{' && item.obj.size()==2,"Invalid message");
        roles.push_back(item.at("role").str());contents.push_back(item.at("content").str());
      }
      for(size_t i=0;i<roles.size();i++) messages.push_back({roles[i].c_str(),contents[i].c_str()});
      get50();used_real50=true;
      if(stream) {
        if(!send_raw("HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson; charset=utf-8\r\n"
                     "Connection: close\r\nCache-Control: no-store\r\n\r\n")) return;
        Stream075 state{this,control};
        const char *result=nl070_chat(real50.get(),messages.data(),int(messages.size()),&opt,
                                      chunk075,cancel075,&state);
        if(!result) send_raw("{\"error\":"+quote(nl_error())+"}\n");
        else send_raw("{\"done\":true}\n");
      } else {
        const char *result=nl070_chat(real50.get(),messages.data(),int(messages.size()),&opt,
                                      nullptr,RequestControl::callback,control);
        if(!result) throw std::runtime_error(nl_error());
        reply(200,result);
      }
      return;
    }
    if(predict50 || render50 || chat50) {
      for(auto &[key,_]:body.obj)
        need(key=="max_tokens" || key=="timeout_ms" ||
          (predict50 && (key=="task" || key=="input" || key=="question")) ||
          (chat50 && key=="messages") ||
          (render50 && (key=="kind" || key=="prompt")),"Unsupported v5 field");
      int limit=64;
      if(body.obj.count("max_tokens")) {
        need(body.at("max_tokens").type=='n',"Expected numeric max_tokens");
        limit=integer(body.at("max_tokens").val,1,512);
      }
      if(body.obj.count("timeout_ms")) {
        need(body.at("timeout_ms").type=='n',"Expected numeric timeout_ms");
        control->deadline.shorten(integer(body.at("timeout_ms").val,1,600000));
      }
      if(control->cancelled()) throw std::runtime_error("Request cancelled");
      get50();used_real50=true;
      if(chat50) {
        auto &items=body.at("messages");
        need(items.type=='[' && !items.list.empty() && items.list.size()<=128,"Expected messages array");
        std::vector<string> roles,contents;std::vector<nl20_message> messages;
        for(auto &item:items.list) {
          need(item.type=='{' && item.obj.size()==2,"Invalid message");
          roles.push_back(item.at("role").str());contents.push_back(item.at("content").str());
        }
        for(size_t i=0;i<roles.size();i++) messages.push_back({roles[i].c_str(),contents[i].c_str()});
        const char *result=nl50_complete_ex(real50.get(),messages.data(),int(messages.size()),limit,
                                             RequestControl::callback,control);
        if(!result) throw std::runtime_error(nl_error());
        reply(200,result);
      } else if(predict50) {
        string task=body.at("task").str(),input=body.get("input"),question=body.get("question");
        const char *result=nl50_predict_ex(real50.get(),task.c_str(),input.c_str(),question.c_str(),limit,
                                          RequestControl::callback,control);
        if(!result) throw std::runtime_error(nl_error());
        reply(200,result);
      } else {
        string kind=body.at("kind").str(),prompt=body.at("prompt").str();
        need(kind=="image" || kind=="audio","Expected image or audio");
        TempDir tmp;string file=path(tmp.dir/(kind=="image"?"output.png":"output.wav"));
        if(nl50_render_ex(real50.get(),kind=="audio",prompt.c_str(),file.c_str(),limit,RequestControl::callback,control)<0)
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
      if(!synth) synth=registry.fork_synth();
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
    need(m!=nullptr,"Start server with --model DIR");
    std::unique_lock lock(registry.legacy);
    auto answer = nl_generate(m, body.at("prompt").str().c_str(),
                              image.c_str(), audio.c_str(), &o);
    if (!answer)
      throw std::runtime_error(nl_error());
    string response="{\"text\":" + quote(answer) +
                   ",\"uncertain\":" + (nl_uncertain(m) ? "true" : "false") +
                   ",\"min_token_probability\":" +
                   std::to_string(nl_confidence(m)) + "}";
    lock.unlock();reply(200,response);
  }
};

struct Job {Sock fd;scheduler065::Time accepted;};
// Keep rejected requests off the accept loop so a client sending its body
// slowly cannot block admission of other clients.
class RejectionPool {
  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<Sock> queue_;
  std::vector<std::thread> workers_;
  bool stopping_=false;
  void worker() {
    for(;;) {
      Sock fd;
      {
        std::unique_lock lock(mutex_);
        ready_.wait(lock,[&]{return stopping_ || !queue_.empty();});
        if(stopping_) return;
        fd=queue_.front();queue_.pop_front();
      }
      read_rejected_request(fd);
      Connection rejected{fd};rejected.reply(503,R"({"error":"Request queue full"})");
      finish_rejected(fd);
    }
  }
public:
  RejectionPool() {
    try {for(int i=0;i<2;i++) workers_.emplace_back([this]{worker();});}
    catch(...) {stop();throw;}
  }
  ~RejectionPool() {stop();}
  bool enqueue(Sock fd) {
    std::lock_guard lock(mutex_);
    if(stopping_ || queue_.size()>=256) return false;
    queue_.push_back(fd);ready_.notify_one();return true;
  }
  void stop() {
    {
      std::lock_guard lock(mutex_);stopping_=true;
      for(auto fd:queue_) CLOSE(fd);
      queue_.clear();
    }
    ready_.notify_all();
    for(auto &t:workers_) if(t.joinable()) t.join();
    workers_.clear();
  }
};
class ServerPool {
  nl_model *model_;
  int port_,limit_,timeout_,kv_idle_ms_;
  Registry &registry_;
  scheduler065::Metrics &metrics_;
  std::atomic<bool> stopping_{false};
  std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<Job> queue_;
  std::vector<std::thread> workers_;
  void worker() {
    WorkerModels models;
    bool may_have_cache=false;
    scheduler065::Time idle_until{};
    for(;;) {
      if(kv_idle_ms_ && may_have_cache && scheduler065::Clock::now()>=idle_until) {
        // This worker exclusively owns the handle. Never hold the queue lock
        // while freeing CPU or Vulkan allocations.
        if(models.real50) {
          uint64_t bytes=nl50_cache_bytes(models.real50.get());
          if(bytes && nl50_cache_clear(models.real50.get())==0) {
            ++metrics_.kv_evictions;metrics_.kv_released_bytes+=bytes;
          }
        }
        may_have_cache=false;
      }
      Job job;
      {
        std::unique_lock lock(mutex_);
        auto ready=[&]{return stopping_.load() || !queue_.empty();};
        if(kv_idle_ms_ && may_have_cache) {
          if(!ready_.wait_until(lock,idle_until,ready)) continue;
        } else ready_.wait(lock,ready);
        if(queue_.empty()) return;
        job=queue_.front();queue_.pop_front();--metrics_.queued;++metrics_.active;
      }
      RequestControl control{job.fd,{job.accepted,job.accepted+std::chrono::milliseconds(timeout_),&stopping_}};
      bool used_real50=false;
      {
        Connection c{job.fd,&control,&metrics_};
        try {
          if(stopping_.load()) c.reply(503,R"({"error":"Server stopping"})");
          else if(control.deadline.timed_out()) c.reply(504,R"({"error":"Request timed out in queue"})");
          else c.handle(model_,port_,models,registry_);
        } catch(const std::exception &e) {
          if(control.deadline.timed_out()) c.reply(504,R"({"error":"Request timed out"})");
          else if(!control.cancelled()) c.reply(400,"{\"error\":"+quote(e.what())+"}");
        } catch(...) {c.reply(500,R"({"error":"Internal error"})");}
        used_real50=c.used_real50;
      }
      if(control.deadline.timed_out()) ++metrics_.expired;
      else if(control.disconnected || stopping_.load()) ++metrics_.cancelled;
      else ++metrics_.completed;
      metrics_.observe(scheduler065::ms(job.accepted));--metrics_.active;
      if(used_real50) {
        may_have_cache=kv_idle_ms_ && models.real50 && nl50_cache_bytes(models.real50.get())>0;
        if(may_have_cache) idle_until=scheduler065::Clock::now()+std::chrono::milliseconds(kv_idle_ms_);
      }
    }
  }
public:
  ServerPool(nl_model *model,int port,int workers,int limit,int timeout,int kv_idle_ms,Registry &registry,
             scheduler065::Metrics &metrics)
      :model_(model),port_(port),limit_(limit),timeout_(timeout),kv_idle_ms_(kv_idle_ms),registry_(registry),metrics_(metrics) {
    try {for(int i=0;i<workers;i++) workers_.emplace_back([this]{worker();});}
    catch(...) {stop();throw;}
  }
  ~ServerPool() {stop();}
  bool enqueue(Sock fd) {
    std::lock_guard lock(mutex_);++metrics_.accepted;
    if(stopping_.load() || int(queue_.size())>=limit_) {++metrics_.rejected;return false;}
    queue_.push_back({fd,scheduler065::Clock::now()});++metrics_.queued;
    ready_.notify_one();return true;
  }
  void stop() {
    stopping_=true;ready_.notify_all();
    for(auto &t:workers_) if(t.joinable()) t.join();
    workers_.clear();
  }
};
static volatile std::sig_atomic_t stop_signal=0;
#ifdef _WIN32
static BOOL WINAPI console_stop(DWORD signal) {
  if(signal==CTRL_C_EVENT || signal==CTRL_BREAK_EVENT || signal==CTRL_CLOSE_EVENT) {
    stop_signal=1;return TRUE;
  }
  return FALSE;
}
#else
static void console_stop(int) {stop_signal=1;}
#endif
int main(int argc,char **argv) try {
  BackendScope backend_scope;
  auto a=args(argc,argv);
  int port=8713,workers=2,queue=16,timeout_ms=30000,kv_mb=512,kv_idle_ms=30000;
  string dir;
  Registry registry;
  registry.dir50=default_model075();
  for(size_t i=1;i<a.size();i++) {
    if(a[i]=="--help") {
      puts("neulon-server [--port 8713] [--workers 2] [--queue 16] [--timeout-ms 30000] "
           "[--kv-budget-mb 512] [--kv-idle-ms 30000] [--model DIR] [--synth-model DIR] [--model20 DIR] [--model50 DIR]");
      return 0;
    }
    auto key=a[i],val=take(a,i);
    if(key=="--port") port=integer(val,1024,65535);
    else if(key=="--workers") workers=integer(val,1,8);
    else if(key=="--queue") queue=integer(val,1,1024);
    else if(key=="--timeout-ms") timeout_ms=integer(val,100,600000);
    else if(key=="--kv-budget-mb") kv_mb=integer(val,8,16384);
    else if(key=="--kv-idle-ms") kv_idle_ms=integer(val,0,3600000);
    else if(key=="--model") dir=val;
    else if(key=="--synth-model") registry.synth_dir=val;
    else if(key=="--model20") registry.dir20=val;
    else if(key=="--model50") registry.dir50=val;
    else throw std::runtime_error("Unknown option");
  }
  registry.kv_per_worker=uint64_t(kv_mb)*1024*1024/workers;
  Handle model(nullptr,nl_close);
  if(!dir.empty()) model=load_model(dir);
#ifdef _WIN32
  WSADATA ws;need(WSAStartup(MAKEWORD(2,2),&ws)==0,"Winsock initialization failed");
  DWORD timeout=5000;
  SetConsoleCtrlHandler(console_stop,TRUE);
#else
  signal(SIGPIPE,SIG_IGN);signal(SIGINT,console_stop);signal(SIGTERM,console_stop);
  timeval timeout{5,0};
#endif
  Connection server{socket(AF_INET,SOCK_STREAM,0)};
  need(server.fd!=Sock(-1),"Cannot create socket");
  sockaddr_in addr{};addr.sin_family=AF_INET;addr.sin_port=htons(port);
  addr.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
  need(!bind(server.fd,(sockaddr *)&addr,sizeof addr) && !listen(server.fd,std::max(64,queue+workers)),
       "Cannot bind local port");
  scheduler065::Metrics metrics;metrics.workers=workers;metrics.queue_limit=queue;
  metrics.kv_budget=uint64_t(kv_mb)*1024*1024;metrics.kv_idle_ms=kv_idle_ms;
  ServerPool pool(model.get(),port,workers,queue,timeout_ms,kv_idle_ms,registry,metrics);
  RejectionPool rejections;
  printf("neulon %s | http://127.0.0.1:%d | workers=%d queue=%d | Ctrl+C to stop\n",
         nl_version(),port,workers,queue);fflush(stdout);
  while(!stop_signal) {
    if(!readable(server.fd,200)) continue;
    Sock fd=accept(server.fd,nullptr,nullptr);if(fd==Sock(-1)) continue;
    setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,(const char *)&timeout,sizeof timeout);
    setsockopt(fd,SOL_SOCKET,SO_SNDTIMEO,(const char *)&timeout,sizeof timeout);
    if(!pool.enqueue(fd) && !rejections.enqueue(fd)) {
      Connection rejected{fd};rejected.reply(503,R"({"error":"Request queue full"})");
      finish_rejected(fd);
    }
  }
  pool.stop();
#ifdef _WIN32
  SetConsoleCtrlHandler(console_stop,FALSE);
#endif
  return 0;
} catch(const std::exception &e) {
  fprintf(stderr,"%s\n",e.what());return 1;
}
