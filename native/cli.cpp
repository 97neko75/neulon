#include "apps.hpp"
#include <climits>
#include "synth_cli.hpp"
#include "cli20.hpp"
#include "search030_cli.hpp"
#include "real050_cli.hpp"
#include "scale056_cli.hpp"
#include "chat075_cli.hpp"
#include "retrieve075.hpp"
#include "default075.hpp"
#include "plan076_cli.hpp"
int main(int argc, char **argv) try {
  BackendScope backend_scope;
  auto a = args(argc, argv);
  string cmd = a.size() > 1 ? a[1] : "chat";
  if(cmd=="plan076") return plan076_cli(a);
  if(cmd=="pack076") {
    need(a.size()==5,"pack076 MODEL_DIR OUTPUT.nlq q8|q4");
    need(a[4]=="q8" || a[4]=="q4","Expected q8 or q4");
    if(nl076_pack(a[2].c_str(),a[3].c_str(),a[4]=="q8"?8:4)) throw std::runtime_error(nl_error());
    puts("Packed model written.");return 0;
  }
  if(cmd=="compare076") {
    need(a.size()==5 || a.size()==6,"compare076 MODEL_DIR MODEL.nlq PROMPT [STEPS]");
    int steps=a.size()==6?integer(a[5],1,128):8;
    const char *r=nl076_compare(a[2].c_str(),a[3].c_str(),a[4].c_str(),steps);
    if(!r) throw std::runtime_error(nl_error());
    puts(r);return 0;
  }
  if(cmd=="vk-info" || cmd=="vk-check" || cmd=="vk-bench" || cmd=="vk-stats") {
    const char *result=nullptr;
    if(cmd=="vk-info") result=nl_backend_info();
    else if(cmd=="vk-check") result=nl_backend_check();
    else if(cmd=="vk-stats") result=nl_backend_stats(0);
    else {
      need(a.size()<=4,"vk-bench [size] [iterations]");
      int size=a.size()>2?integer(a[2],16,1024):256;
      int iterations=a.size()>3?integer(a[3],1,30):5;
      result=nl_backend_bench(size,iterations);
    }
    if(!result) throw std::runtime_error(nl_error());
    puts(result);return 0;
  }
  if(cmd=="chat075") return chat075_cli(a);
  if(cmd=="search075") {
    need(a.size()==4,"search075 INDEX.jsonl QUERY");
    puts(retrieve075::json(retrieve075::search(retrieve075::load(a[2]),a[3])).c_str());
    return 0;
  }
  if(cmd=="perf50") return perf066_cli(a);
  if(cmd=="infer-stats50") return infer_stats066_cli(a);
  if(cmd=="scale-info") return scale056_cli(a);
  if(cmd=="chat50" || cmd=="bench50") return chat056_cli(a);
  if(cmd=="info50" || cmd=="predict50" || cmd=="render50") return real50_cli(a);
  if(cmd=="embed30" || cmd=="search30") return search030_cli(a);
  if(cmd=="info20" || cmd=="verify20" || cmd=="convert20" || cmd=="chat20" || cmd=="ask20" || cmd=="render20") return cli20(a);
  if (cmd=="selftest") {char *p=a[0].data();return nl_legacy(1, &p);}
  if(cmd=="render-image" || cmd=="render-audio" || cmd=="codec-image" ||
     cmd=="codec-audio" || cmd=="synth-info") return synth_cli(a);
  if (cmd == "--version") {
    puts(nl_version());
    return 0;
  }
  if (cmd == "--help" || cmd == "help") {
    puts("neulon-cli [chat | ask TEXT | generate TEXT | model-info]\n"
         "  Default: bundled 075 chat if present, otherwise 050 synthetic. --model DIR --image PNG/JPEG/BMP --audio WAV --limit N\n"
         "  pack076 MODEL_DIR OUTPUT.nlq q8|q4 | compare076 MODEL_DIR MODEL.nlq PROMPT [STEPS]\n"
         "  plan076 PROFILE VOCAB CONTEXT fp32|q8|q4 f32|f16 [PREFILL]\n"
         "  chat075 MODEL MESSAGES.json|- [--temp N --stream 0|1] | search075 INDEX.jsonl QUERY\n"
         "  Legacy models: --temp T --top-k K "
         "--top-p P --penalty R\n"
         "chat: /reset /image PATH /audio PATH /clear /exit\n"
         "synthesis: synth-info | render-image TEXT | render-audio TEXT | codec-image FILE | codec-audio FILE\n"
         "  --model DIR --output NEW_FILE --image INPUT --audio INPUT --limit N --temp T --top-k K --seed N\n"
         "unified: info20 MODEL | verify20 MODEL | convert20 MODEL NEW_DIR | chat20 MODEL | ask20 MODEL TEXT | render20 MODEL image|audio TEXT\n"
         "alignment: embed30 MODEL text|image|audio INPUT | search30 MODEL QUERY_KIND QUERY CANDIDATE_KIND CANDIDATES...\n"
         "scale-info [all|s1m|s3m|s8m|s13m|s27m|s42m|s62m|s100m] [--vocab N] [--image-classes N] [--audio-classes N] [--ctc-chars N]\n"
         "media: info50 MODEL | predict50 MODEL TASK INPUT [QUESTION] | render50 MODEL image|audio PROMPT OUTPUT\n"
         "  predict50 MODEL chat QUESTION; optional --max-tokens N\n"
         "chat50 MODEL MESSAGES.json [--max-tokens N] | bench50 MODEL PROMPT [--max-tokens N] [--warmup N] [--iterations N]\n"
         "infer-stats50 MODEL PROMPT [--max-tokens N]\n"
         "perf50 MODEL PROMPT [--max-tokens N] [--warmup N] [--iterations N] [--policy FILE]\n"
         "Vulkan: vk-info | vk-check | vk-bench [size] [iterations] | vk-stats\n"
         "engine: bench | omni-info FILE | omni-check FILE | eval MODEL DATA | "
         "score MODEL DATA");
    return 0;
  }
  if (cmd != "chat" && cmd != "ask" && cmd != "generate" &&
      cmd != "model-info") {
    std::vector<char *> ptr;
    for (auto &v : a)
      ptr.push_back(v.data());
    ptr.push_back(nullptr);
    return nl_legacy(int(a.size()), ptr.data());
  }
  bool single = cmd == "ask" || cmd == "generate";
  need(!single || a.size() > 2, "Provide a prompt");
  string folder = default_model075(), image, audio;
  nl_options opt{48, 24, 0, .9f, 1.08f, cmd == "generate", 0};
  nl070_chat_options chatopt;nl070_chat_defaults(&chatopt);
  chatopt.temperature=0;chatopt.repetition_penalty=1;
  for (size_t i = single ? 3 : 2; i < a.size(); i++) {
    auto key = a[i], val = take(a, i);
    if (key == "--model")
      folder = val;
    else if (key == "--image")
      image = val;
    else if (key == "--audio")
      audio = val;
    else if (key == "--limit")
      chatopt.max_tokens=opt.max_tokens = integer(val, 1, 2048);
    else if (key == "--temp")
      chatopt.temperature=opt.temperature = real(val);
    else if (key == "--top-k")
      chatopt.top_k=opt.top_k = integer(val, 1, 4096);
    else if (key == "--top-p")
      chatopt.top_p=opt.top_p = real(val);
    else if (key == "--penalty")
      chatopt.repetition_penalty=opt.penalty = real(val);
    else if (key == "--seed")
      chatopt.seed=uint32_t(integer(val,0,INT_MAX));
    else
      throw std::runtime_error("Unknown option " + key);
  }
  bool is50=(fs::is_regular_file(util::u8(folder)) && util::u8(folder).extension()==".nlq") ||
    fs::exists(util::u8(join(folder,"CURRENT")));
  Handle m(nullptr,nl_close);
  std::unique_ptr<nl50,decltype(&nl50_close)> m50(nullptr,nl50_close);
  std::vector<std::pair<string,string>> history50;
  if(is50) {
    m50.reset(nl50_open(folder.c_str()));
    if(!m50) throw std::runtime_error(nl_error());
    need(cmd!="generate","Raw generation requires a legacy --model DIR");
    need(chatopt.max_tokens<=512,"050 supports at most 512 tokens");
  } else m=load_model(folder);
  if (cmd == "model-info") {
    puts(is50?nl50_info(m50.get()):nl_info(m.get()));
    return 0;
  }
  do {
    string prompt;
    if (single)
      prompt = a[2];
    else {
      printf("you > ");
      fflush(stdout);
#ifdef _WIN32
      DWORD mode;
      HANDLE in = GetStdHandle(STD_INPUT_HANDLE);
      if (GetConsoleMode(in, &mode)) {
        wchar_t line[4096];
        DWORD n = 0;
        if (!ReadConsoleW(in, line, 4095, &n, nullptr) || !n)
          break;
        prompt = utf(std::wstring(line, n));
      } else
#endif
      {
        char buf[16384];
        if (!fgets(buf, sizeof(buf), stdin))
          break;
        prompt = buf;
      }
      while (!prompt.empty() &&
             (prompt.back() == '\n' || prompt.back() == '\r'))
        prompt.pop_back();
      if (prompt.empty())
        continue;
      if (prompt == "/exit")
        break;
      if (prompt == "/reset") {
        if(m) nl_reset(m.get());
        history50.clear();
        continue;
      }
      if (prompt == "/clear") {
        image.clear();
        audio.clear();
        continue;
      }
      if (prompt.starts_with("/image ")) {
        image = prompt.substr(7);
        continue;
      }
      if (prompt.starts_with("/audio ")) {
        audio = prompt.substr(7);
        continue;
      }
    }
    if(is50) {
      if(!image.empty() && !audio.empty()) {
        fprintf(stderr,"050 accepts one attachment per request\n");
        if(single) return 1;
        continue;
      }
      const char *result=nullptr;
      if(!image.empty()) result=nl50_predict(m50.get(),"vqa",image.c_str(),prompt.c_str(),opt.max_tokens);
      else if(!audio.empty()) result=nl50_predict(m50.get(),"transcribe",audio.c_str(),"",opt.max_tokens);
      else {
        std::vector<nl20_message> messages;
        for(auto &turn:history50) {
          messages.push_back({"user",turn.first.c_str()});
          messages.push_back({"assistant",turn.second.c_str()});
        }
        messages.push_back({"user",prompt.c_str()});
        result=nl070_chat(m50.get(),messages.data(),int(messages.size()),&chatopt,nullptr,nullptr,nullptr);
      }
      if(!result) {
        fprintf(stderr,"%s\n",nl_error());
        if(single) return 1;
        continue;
      }
      auto json=Parser{string(result)}.parse('{');
      string answer=json.get("text");
      if(answer.empty()) answer=json.get("label");
      if(image.empty() && audio.empty() && !answer.empty()) {
        if(history50.size()>=32) history50.erase(history50.begin());
        history50.emplace_back(prompt,answer);
      }
      printf("%s%s\n",single?"":"neulon > ",answer.c_str());
      continue;
    }
    auto result = nl_generate(m.get(), prompt.c_str(), image.c_str(),
                              audio.c_str(), &opt);
    if (!result) {
      fprintf(stderr, "%s\n", nl_error());
      if (single)
        return 1;
      continue;
    }
    if (nl_uncertain(m.get()))
      fprintf(stderr, "[low confidence; history %s]\n", nl_history_saved(m.get()) ? "saved" : "unchanged");
    printf("%s%s\n", single ? "" : "neulon > ", result);
  } while (!single);
  return 0;
} catch (const std::exception &e) {
  fprintf(stderr, "neulon-cli: %s\n", e.what());
  return 1;
}
