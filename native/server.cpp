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
  void handle(nl_model *m, int port) {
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
    if (line == "GET /v1/model HTTP/1.1") {
      reply(200, nl_info(m));
      return;
    }
    if (line != "POST /v1/chat HTTP/1.1") {
      reply(404, R"({"error":"Unknown route"})");
      return;
    }
    need(headers["content-type"].starts_with("application/json"),
         "Expected application/json");
    int n = integer(headers["content-length"], 1, 32768);
    while (data.size() < end + 4 + n)
      receive();
    auto body = Parser{data.substr(end + 4, n)}.parse();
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
  auto a = args(argc, argv);
  int port = 8713;
  string dir = join(assets(), "demo16/model");
  for (size_t i = 1; i < a.size(); i++) {
    if (a[i] == "--help") {
      puts("neulon-server [--port 8713] [--model DIR]");
      return 0;
    }
    auto key = a[i], val = take(a, i);
    if (key == "--port")
      port = integer(val, 1024, 65535);
    else if (key == "--model")
      dir = val;
    else
      throw std::runtime_error("Unknown option");
  }
  auto m = load_model(dir);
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
      c.handle(m.get(), port);
    } catch (const std::exception &e) {
      c.reply(400, "{\"error\":" + quote(e.what()) + "}");
    }
  }
  return 0;
} catch (const std::exception &e) {
  fprintf(stderr, "%s\n", e.what());
  return 1;
}
