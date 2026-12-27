#ifndef UNICODE
#define UNICODE
#endif
#include "apps.hpp"
#include "retrieve075.hpp"
#include <commdlg.h>
#include <mmsystem.h>
#include <thread>
#include <cstring>
using std::wstring;
namespace {
enum Control {
  Edit = 101,
  Send,
  Model,
  Open,
  New,
  Picture,
  Sound,
  Play,
  Clear,
  Demo,
  Describe,
  AskImage,
  AskAudio,
  Raw
};
constexpr UINT Finished = WM_APP + 5, Chunk20 = WM_APP + 6;
constexpr COLORREF ink = RGB(22, 43, 57), panel = RGB(19, 39, 52),
                   muted = RGB(164, 191, 205), accent = RGB(6, 112, 104),
                   paper = RGB(240, 245, 247);
HBRUSH dark, light, white;
HFONT normal, heading, brand, small;
float scale = 1;
int px(int x) { return int(x * scale + .5f); }
HWND win, logbox, input, modelbox;
WNDPROC original;
wstring status = L"就绪", pic, snd, custom;
Handle model(nullptr, nl_close);
using Handle20=std::unique_ptr<nl20,decltype(&nl20_close)>;
Handle20 model20(nullptr,nl20_close);
using Handle50=std::unique_ptr<nl50,decltype(&nl50_close)>;
Handle50 model50(nullptr,nl50_close);
std::vector<std::pair<std::string,std::string>> history50;
int custom_kind=0;
bool custom_quant=false;
std::thread job;
bool busy = false;
int mode = 0;
int selected = 6;
struct Answer {
  wstring text;
  std::string user50, assistant50;
  bool error = false, uncertain = false, saved = false, streamed = false, chat50 = false;
};
HFONT makefont(int size, int weight,
               const wchar_t *face = L"Microsoft YaHei UI") {
  return CreateFontW(-px(size), 0, 0, 0, weight, 0, 0, 0, DEFAULT_CHARSET, 0, 0,
                     CLEARTYPE_QUALITY, 0, face);
}
void label(HDC dc, const wstring &value, RECT area, COLORREF color, HFONT f,
           UINT align = DT_LEFT) {
  SelectObject(dc, f);
  SetTextColor(dc, color);
  SetBkMode(dc, TRANSPARENT);
  DrawTextW(dc, value.c_str(), -1, &area,
            align | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX);
}
void append(const wstring &msg) {
  SendMessageW(logbox, EM_SETSEL, -1, -1);
  SendMessageW(logbox, EM_REPLACESEL, FALSE, (LPARAM)msg.c_str());
  SendMessageW(logbox, EM_SCROLLCARET, 0, 0);
}
wstring basename(const wstring &path) {
  return path.empty() ? L"未选择" : path.substr(path.find_last_of(L"/\\") + 1);
}
void refresh() { InvalidateRect(win, nullptr, FALSE); }
void clear() {
  if (model) nl_reset(model.get());
  if (model20) nl20_reset(model20.get());
  history50.clear();
  SetWindowTextW(logbox, L"");
  status = L"就绪";
  refresh();
  SetFocus(input);
}
bool unified() {return selected==5 && custom_kind==20;}
bool has_chat075() {return fs::exists(util::u8(join(assets(),"demo075/chat/CURRENT")));}
bool has_core075() {return fs::exists(util::u8(join(assets(),"examples/core075/train-sft.jsonl")));}
bool search_mode() {return selected==8;}
bool experimental076() {return selected>=9 && selected<=11;}
bool has_model076(const char *name) {return fs::exists(util::u8(join(assets(),name)));}
int add_model(const wchar_t *label,int id) {
  int i=int(SendMessageW(modelbox,CB_ADDSTRING,0,(LPARAM)label));
  if(i>=0) SendMessageW(modelbox,CB_SETITEMDATA,i,id);
  return i;
}
bool text075() {return selected==6 && has_chat075();}
bool realmodel() {return selected==6 || selected==7 || experimental076() || (selected==5 && custom_kind==50);}
bool synthesis() {return selected==5 && custom_kind==17;}
string folder() {
  if(selected==5) return utf(custom);
  if(selected==9) return join(assets(),"demo076/general");
  if(selected==10) return join(assets(),"demo076/general-q8.nlq");
  if(selected==11) return join(assets(),"demo076/general-q4.nlq");
  if(search_mode()) return join(assets(),"examples/core075/train-sft.jsonl");
  if(selected==6 && has_chat075()) return join(assets(),"demo075/chat");
  return join(assets(),"demo50/model-example");
}
int stream20(const char *chunk,void *) {
  auto text=std::make_unique<wstring>(wide(chunk));
  if(!PostMessageW(win,Chunk20,0,(LPARAM)text.get())) return 1;
  text.release();return 0;
}
void mode_label() {
  if(search_mode()) {SetWindowTextW(GetDlgItem(win,Raw),L"模式    本地知识检索");return;}
  if(text075() || experimental076()) {SetWindowTextW(GetDlgItem(win,Raw),L"模式    文本对话");return;}
  if(realmodel()) {
    const wchar_t *labels50[]={L"模式    对话 / 图像问答",L"模式    图像描述",L"模式    生成图像",
      L"模式    生成音频",L"模式    语音转写",L"模式    图像分类",L"模式    音频分类"};
    SetWindowTextW(GetDlgItem(win,Raw),labels50[mode]);return;
  }
  const wchar_t *labels[]={L"模式    对话",L"模式    文本续写",L"模式    生成图像",L"模式    生成音频"};
  SetWindowTextW(GetDlgItem(win,Raw),labels[mode]);
}
wstring save_media(bool audio) {
  std::vector<wchar_t> file(32768);
  OPENFILENAMEW d{}; d.lStructSize=sizeof(d); d.hwndOwner=win;
  d.lpstrFilter=audio?L"WAV\0*.wav\0\0":L"PNG\0*.png\0\0";
  d.lpstrDefExt=audio?L"wav":L"png"; d.lpstrFile=file.data(); d.nMaxFile=DWORD(file.size());
  d.Flags=OFN_PATHMUSTEXIST|OFN_NOCHANGEDIR|OFN_EXPLORER;
  if(!GetSaveFileNameW(&d)) return L"";
  if(fs::exists(fs::path(file.data()))) {
    MessageBoxW(win,L"请选择一个尚不存在的文件名。",L"neulon",MB_OK|MB_ICONWARNING);
    return L"";
  }
  return file.data();
}
void submit() {
  if (busy)
    return;
  std::vector<wchar_t> buffer(GetWindowTextLengthW(input) + 2);
  GetWindowTextW(input, buffer.data(), int(buffer.size()));
  wstring question = buffer.data();
  if (question.find_first_not_of(L" \n\r\t") == wstring::npos) {
    if(!realmodel() || (mode!=1 && mode<4)) return;
    question=L"执行任务";
  }
  auto name = folder();
  int current_mode=mode;
  bool use20=unified(),use50=realmodel(),use_search=search_mode();
  auto history=history50;
  wstring destination;
  if(current_mode==2 || current_mode==3) {
    destination=save_media(current_mode==3);
    if(destination.empty()) return;
  }
  string q = utf(question), image = utf(pic), audio = utf(snd), out=utf(destination);
  append(L"你    " + question + L"\r\n");
  if (!pic.empty() || !snd.empty())
    append(L"附件    " + basename(pic) + L"   /   " + basename(snd) + L"\r\n");
  SetWindowTextW(input, L"");
  status = L"正在本地生成…";
  busy = true;
  for (int id : {Model, Open, New, Send, Raw})
    EnableWindow(GetDlgItem(win, id), FALSE);
  refresh();
  bool stream50=use50 && current_mode==0 && image.empty() && audio.empty();
  if((use20 && current_mode==0) || stream50) append(L"neulon    ");
  job = std::thread([name, q, image, audio, out, current_mode,use20,use50,use_search,history] {
    auto response = std::make_unique<Answer>();
    try {
      if(use_search) {
        auto hit=retrieve075::search(retrieve075::load(name),q);
        response->text=hit.found?wide(hit.answer)+L"\r\n  [本地资料 " +wide(hit.source)+L"]":
                                 L"本地资料中没有可靠匹配，请换一种问法或切换对话模型。";
        response->saved=true;
      } else if(use50) {
        if(!model50) model50.reset(nl50_open(name.c_str()));
        if(!model50) throw std::runtime_error(nl_error());
        if(current_mode==2 || current_mode==3) {
          if(!image.empty() || !audio.empty()) throw std::runtime_error("050 render does not support attachments");
          if(nl50_render(model50.get(),current_mode==3,q.c_str(),out.c_str(),64)<0)
            throw std::runtime_error(nl_error());
          response->text=L"已保存 "+wide(out);response->saved=true;
        } else {
          string task,input_path,question_text;
          if(current_mode==1) {task="caption";input_path=image;}
          else if(current_mode==4) {task="transcribe";input_path=audio;}
          else if(current_mode==5) {task="image_class";input_path=image;}
          else if(current_mode==6) {task="audio_class";input_path=audio;}
          else if(!image.empty() && !audio.empty()) throw std::runtime_error("050 accepts one attachment per task");
          else if(!image.empty()) {task="vqa";input_path=image;question_text=q;}
          else if(!audio.empty()) {task="transcribe";input_path=audio;}
          else {task="chat";question_text=q;}
          const char *result=nullptr;
          if(task=="chat") {
            std::vector<nl20_message> messages;
            for(auto &turn:history) {
              messages.push_back({"user",turn.first.c_str()});
              messages.push_back({"assistant",turn.second.c_str()});
            }
            messages.push_back({"user",q.c_str()});
            nl070_chat_options opt;nl070_chat_defaults(&opt);
            opt.temperature=0;opt.repetition_penalty=1;
            result=nl070_chat(model50.get(),messages.data(),int(messages.size()),&opt,
                              stream20,nullptr,nullptr);
            response->streamed=true;
          } else result=nl50_predict(model50.get(),task.c_str(),input_path.c_str(),question_text.c_str(),64);
          if(!result) throw std::runtime_error(nl_error());
          auto json=util::Parser{std::string(result)}.parse();
          response->text=wide(json.get("text").empty()?json.get("label"):json.get("text"));
          response->saved=true;
          if(task=="chat" && !json.get("text").empty()) {
            response->chat50=true;response->user50=q;response->assistant50=json.get("text");
          }
        }
      } else if(use20) {
        if(!model20) model20.reset(nl20_open(name.c_str()));
        if(!model20) throw std::runtime_error(nl_error());
        nl20_options opt{64,24,0,.9f,1.08f,97};
        if(current_mode>=2) {
          int n=nl20_render(model20.get(),current_mode==3,q.c_str(),image.c_str(),audio.c_str(),out.c_str(),&opt);
          if(n<0) throw std::runtime_error(nl_error());
          response->text=L"已保存 "+wide(out);response->saved=true;
        } else {
          int rc=nl20_chat(model20.get(),q.c_str(),image.c_str(),audio.c_str(),&opt,stream20,nullptr);
          if(rc<0) throw std::runtime_error(nl_error());
          response->streamed=true;response->saved=rc==0;response->uncertain=rc!=0;
        }
      } else if(current_mode>=2) {
        std::unique_ptr<nl_synth,decltype(&nl_synth_close)> synth(nl_synth_open(name.c_str()),nl_synth_close);
        if(!synth) throw std::runtime_error(nl_error());
        int n=nl_synth_render(synth.get(),current_mode==3,q.c_str(),image.c_str(),audio.c_str(),out.c_str(),nullptr);
        if(n<0) throw std::runtime_error(nl_error());
        response->text=L"已保存 "+wide(out); response->saved=true;
      } else {
      if (!model)
        model = load_model(name);
      nl_options opt{64, 24, 0, .9f, 1.08f, current_mode==1, 0};
      auto answer = nl_generate(model.get(), q.c_str(), image.c_str(),
                                audio.c_str(), &opt);
      if (!answer)
        throw std::runtime_error(nl_error());
      response->text = wide(*answer ? answer : "（空输出）");
      response->uncertain = nl_uncertain(model.get());
      response->saved = nl_history_saved(model.get());
      }
    } catch (const std::exception &e) {
      response->streamed=false;
      response->error = true;
      try {
        response->text = wide(e.what());
      } catch (...) {
        response->text = L"模型调用失败";
      }
    }
    if (PostMessageW(win, Finished, 0, (LPARAM)response.get()))
      response.release();
  });
}
wstring choose(const wchar_t *filter) {
  std::vector<wchar_t> file(32768);
  OPENFILENAMEW dialog{};
  dialog.lStructSize = sizeof(dialog);
  dialog.hwndOwner = win;
  dialog.lpstrFilter = filter;
  dialog.lpstrFile = file.data();
  dialog.nMaxFile = DWORD(file.size());
  dialog.Flags =
      OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR | OFN_EXPLORER;
  return GetOpenFileNameW(&dialog) ? file.data() : L"";
}
void fill(const wchar_t *text) {
  SetWindowTextW(input, text);
  SetFocus(input);
  SendMessageW(input, EM_SETSEL, -1, -1);
}
void command(int id, int event) {
  if (id == Send) {
    submit();
    return;
  }
  if (id == New && !busy) {
    clear();
    return;
  }
  if (id == Raw && !busy) {
    if(text075() || experimental076() || search_mode()) return;
    if(realmodel()) {mode=(mode+1)%7;mode_label();clear();return;}
    mode=(mode+1)%4;
    if(unified() && mode==1) mode=2;
    if(selected==5 && !unified() && !synthesis() && mode>=2) mode=0;
    model.reset();model20.reset();model50.reset();mode_label();clear();
  }
  if (id == Model && !busy && event == CBN_SELCHANGE) {
    int index=int(SendMessageW(modelbox,CB_GETCURSEL,0,0));
    if(index<0) return;
    selected=int(SendMessageW(modelbox,CB_GETITEMDATA,index,0));
    mode=synthesis()?2:0;
    if(text075() || experimental076() || search_mode()) {pic.clear();snd.clear();}
    mode_label();model.reset();model20.reset();model50.reset();clear();
  }
  if (id == Open && !busy) {
    auto p=choose(L"neulon model or quantized model\0model.bin;CURRENT;*.nlq\0\0");
    if(p.empty()) return;
    bool quant=fs::path(p).extension()==L".nlq";
    custom_quant=quant;
    custom=quant?p:fs::path(p).parent_path().wstring();
    auto f=util::file(utf(p).c_str(),"rb");char magic[8]{};
    if(f) {fread(magic,1,8,f);fclose(f);}
    custom_kind=(quant || fs::path(p).filename()==L"CURRENT")?50:(!memcmp(magic,"NEULM020",8) || !memcmp(magic,"NEULM021",8) ||
                 !memcmp(magic,"NEULM030",8))?20:
                !memcmp(magic,"NEULM017",8)?17:0;
    int custom_index=int(SendMessageW(modelbox,CB_FINDSTRINGEXACT,-1,(LPARAM)L"自定义模型"));
    if(custom_index==CB_ERR) custom_index=add_model(L"自定义模型",5);
    selected=5;mode=custom_kind==17?2:0;
    SendMessageW(modelbox,CB_SETCURSEL,custom_index,0);
    model.reset();model20.reset();model50.reset();mode_label();clear();
  }
  if (id == Picture) {
    if(text075() || experimental076() || search_mode()) {status=L"当前模式仅支持文本，请切换模型";refresh();return;}
    auto p = choose(L"PNG / JPEG / BMP\0*.png;*.jpg;*.jpeg;*.bmp\0\0");
    if (!p.empty())
      pic = p;
  }
  if (id == Sound) {
    if(text075() || experimental076() || search_mode()) {status=L"当前模式仅支持文本，请切换模型";refresh();return;}
    auto p = choose(L"WAV\0*.wav\0\0");
    if (!p.empty())
      snd = p;
  }
  if (id == Play && !snd.empty())
    PlaySoundW(snd.c_str(), nullptr, SND_FILENAME | SND_ASYNC | SND_NODEFAULT);
  if (id == Clear) {
    pic.clear();
    snd.clear();
    PlaySoundW(nullptr, nullptr, 0);
  }
  if (id == Demo) {
    if(text075() || experimental076() || search_mode()) {pic.clear();snd.clear();fill(L"你好");refresh();return;}
    if(realmodel()) {
      pic.clear();snd.clear();
      if(mode==2 || mode==3) fill(mode==2?L"生成红色横条":L"生成先低后高的声音");
      else if(mode==4 || mode==6) {
        snd=wide(join(assets(),"demo50/samples/valid-0.wav"));fill(L"识别音频");
      } else {
        pic=wide(join(assets(),"demo50/samples/valid-0.png"));fill(L"图里是什么？");
      }
      refresh();return;
    }
    if(mode>=2) {
      pic.clear(); snd.clear();
      fill(mode==2?L"生成红色横条":L"生成先低后高的声音");
      refresh(); return;
    }
    pic = wide(join(assets(),"demo50/samples/valid-0.png"));
    snd = wide(join(assets(),"demo50/samples/valid-0.wav"));
    fill(L"描述图像和声音");
  }
  if (id == Describe)
    fill(L"描述图像和声音");
  if (id == AskAudio)
    fill(L"声音怎么变？");
  if (id == AskImage)
    fill(L"图里是什么？");
  refresh();
}
void layout(int w, int h) {
  auto place = [](HWND control, int x, int y, int width, int height) {
    MoveWindow(control, px(x), px(y), px(width), px(height), TRUE);
  };
  auto item = [&](int id, int x, int y, int width, int height = 34) {
    place(GetDlgItem(win, id), x, y, width, height);
  };
  item(Model, 20, 116, 190, 150);
  item(Open, 20, 157, 190);
  item(Raw, 20, 199, 190);
  item(Picture, 20, 285, 190);
  item(Sound, 20, 353, 118);
  item(Play, 144, 353, 66);
  item(Clear, 20, 422, 190);
  item(Demo, 20, 466, 190);
  item(New, w - 133, 20, 108);
  place(logbox, 254, 79, w - 278, h - 244);
  item(AskImage, 254, h - 148, 118);
  item(AskAudio, 382, h - 148, 122);
  item(Describe, 514, h - 148, 161);
  place(input, 254, h - 97, w - 400, 72);
  item(Send, w - 132, h - 97, 108, 72);
}
LRESULT CALLBACK editProc(HWND h, UINT msg, WPARAM w, LPARAM l) {
  if (msg == WM_KEYDOWN && w == VK_RETURN &&
      !(GetKeyState(VK_SHIFT) & 0x8000)) {
    submit();
    return 0;
  }
  if (msg == WM_CHAR && w == VK_RETURN && !(GetKeyState(VK_SHIFT) & 0x8000))
    return 0;
  return CallWindowProcW(original, h, msg, w, l);
}
LRESULT CALLBACK proc(HWND h, UINT msg, WPARAM w, LPARAM l) {
  switch (msg) {
  case WM_CREATE: {
    win = h;
    auto child = [&](const wchar_t *cls, const wchar_t *text, DWORD style,
                     int id) {
      HWND item = CreateWindowExW(
          0, cls, text, WS_CHILD | WS_VISIBLE | WS_TABSTOP | style, 0, 0, 0, 0,
          h, (HMENU)(INT_PTR)id, nullptr, nullptr);
      SendMessageW(item, WM_SETFONT, (WPARAM)normal, 0);
      return item;
    };
    modelbox = child(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_VSCROLL, Model);
    if(has_chat075()) add_model(L"0.7 基础对话实验",6);
    add_model(L"0.5 合成示例",7);
    if(has_core075()) add_model(L"0.7 本地知识检索",8);
    if(has_model076("demo076/general/CURRENT")) add_model(L"0.7.12 扩层实验",9);
    if(has_model076("demo076/general-q8.nlq")) add_model(L"0.7.12 Q8 实验",10);
    if(has_model076("demo076/general-q4.nlq")) add_model(L"0.7.12 Q4 实验",11);
    selected=has_chat075()?6:7;
    SendMessageW(modelbox, CB_SETCURSEL, 0, 0);
    logbox = child(L"EDIT", L"",
                   ES_READONLY | ES_MULTILINE | WS_VSCROLL | ES_AUTOVSCROLL, 0);
    input =
        child(L"EDIT", L"",
              ES_MULTILINE | ES_AUTOVSCROLL | ES_WANTRETURN | WS_VSCROLL, Edit);
    for (auto box : {input, logbox})
      SendMessageW(box, EM_SETMARGINS, EC_LEFTMARGIN | EC_RIGHTMARGIN,
                   MAKELPARAM(px(12), px(12)));
    SendMessageW(logbox, EM_SETLIMITTEXT, 4000000, 0);
    original =
        (WNDPROC)SetWindowLongPtrW(input, GWLP_WNDPROC, (LONG_PTR)editProc);
    auto button = [&](int id, const wchar_t *name) {
      child(L"BUTTON", name, BS_OWNERDRAW, id);
    };
    button(Send, L"发送");
    button(New, L"新对话");
    button(Picture, L"选择图像    PNG/JPG");
    button(Sound, L"音频 WAV");
    button(Play, L"播放");
    button(Open, L"打开模型文件");
    button(Raw, L"模式    对话");
    button(Clear, L"移除附件");
    button(Demo, L"载入图文音示例");
    button(AskAudio, L"声音怎么变？");
    button(AskImage, L"图里是什么？");
    button(Describe, L"描述图像和声音");
    mode_label();
    if(text075()) append(L"\r\n  当前使用小型基础问答实验权重，通用对话能力有限。\r\n\r\n  "
                         L"图像和音频任务可切换到合适的多模态模型。\r\n\r\n");
    else append(L"\r\n  欢迎使用 neulon。输入文字，或在左侧载入示例。\r\n\r\n  "
                L"点击模式可切换图像和音频生成。通用聊天请打开经过对话训练的模型。\r\n\r\n");
    return 0;
  }
  case WM_GETMINMAXINFO: {
    auto m = (MINMAXINFO *)l;
    m->ptMinTrackSize = {px(780), px(610)};
    return 0;
  }
  case WM_SIZE:
    if (logbox && w != SIZE_MINIMIZED)
      layout(int(LOWORD(l) / scale), int(HIWORD(l) / scale));
    return 0;
  case WM_PAINT: {
    PAINTSTRUCT ps;
    auto dc = BeginPaint(h, &ps);
    RECT area;
    GetClientRect(h, &area);
    FillRect(dc, &area, light);
    RECT left{0, 0, px(230), area.bottom};
    FillRect(dc, &left, dark);
    label(dc, L"neulon", {px(20), px(15), px(212), px(64)}, RGB(134, 237, 209),
          brand);
    auto sub = [&](wstring s, int y) {
      label(dc, s, {px(22), px(y), px(210), px(y + 24)}, muted, small);
    };
    sub(L"本地模型", 83);
    sub(L"当前附件", 253);
    sub(basename(pic), 322);
    sub(basename(snd), 389);
    static const wstring backend_label=[] {
      const char *info=nl_backend_info();
      bool vk=info && std::strstr(info,"\"available\":true") &&
              !std::strstr(info,"\"mode\":\"cpu\"");
      return wstring(vk?L"0.7.12-alpha    /    Vulkan":L"0.7.12-alpha    /    CPU");
    }();
    const wstring cpu_label=L"0.7.12-alpha    /    CPU";
    const wstring &active_label=(selected==10 || selected==11 || (selected==5 && custom_quant))?cpu_label:backend_label;
    label(dc, active_label,
          {px(20), area.bottom - px(50), px(221), area.bottom - px(12)}, muted,
          small);
    label(dc, L"本地对话", {px(254), px(6), px(410), px(45)}, ink, heading);
    label(dc, status + L"    ·    Enter 发送    Shift+Enter 换行",
          {px(255), px(43), area.right - px(144), px(69)}, RGB(80, 100, 110),
          small);
    EndPaint(h, &ps);
    return 0;
  }
  case WM_DRAWITEM: {
    auto di = (DRAWITEMSTRUCT *)l;
    if (di->CtlType != ODT_BUTTON)
      break;
    auto dc = di->hDC;
    RECT r = di->rcItem;
    auto id = di->CtlID;
    bool sidebar = id == Open || id == Raw || (id >= Picture && id <= Demo);
    bool primary = id == Send || id == Demo;
    COLORREF bg = primary   ? accent
                  : sidebar ? RGB(40, 63, 77)
                            : RGB(218, 231, 235);
    if (di->itemState & ODS_SELECTED)
      bg = RGB(55, 125, 126);
    auto brush = CreateSolidBrush(bg);
    FillRect(dc, &r, brush);
    DeleteObject(brush);
    wchar_t text[96];
    GetWindowTextW(di->hwndItem, text, 96);
    label(dc, text, r,
          di->itemState & ODS_DISABLED ? muted
          : primary || sidebar         ? RGB(255, 255, 255)
                                       : ink,
          normal, DT_CENTER);
    if (di->itemState & ODS_FOCUS) {
      InflateRect(&r, -3, -3);
      DrawFocusRect(dc, &r);
    }
    return TRUE;
  }
  case WM_CTLCOLOREDIT:
  case WM_CTLCOLORSTATIC:
    SetTextColor((HDC)w, ink);
    SetBkColor((HDC)w, RGB(255, 255, 255));
    return (LRESULT)white;
  case WM_COMMAND:
    if (LOWORD(w) != Edit && LOWORD(w) != 0)
      command(LOWORD(w), HIWORD(w));
    return 0;
  case Chunk20: {
    std::unique_ptr<wstring> chunk((wstring *)l);append(*chunk);return 0;
  }
  case Finished: {
    std::unique_ptr<Answer> answer((Answer *)l);
    job.join();
    busy = false;
    if(!answer->error && answer->chat50) {
      history50.emplace_back(answer->user50,answer->assistant50);
      if(history50.size()>32) history50.erase(history50.begin());
    }
    if(answer->streamed) append(L"\r\n\r\n");
    else append((answer->error ? L"错误    " : L"neulon    ") + answer->text + L"\r\n\r\n");
    status = answer->error ? L"生成失败" : answer->uncertain ? L"低置信度"
             : answer->saved ? L"完成" : L"完成，未写入历史";
    for (int id : {Model, Open, New, Send, Raw})
      EnableWindow(GetDlgItem(win, id), TRUE);
    refresh();
    SetFocus(input);
    return 0;
  }
  case WM_CLOSE:
    if (busy) {
      status = L"正在完成本次生成";
      refresh();
      SetTimer(h, 1, 200, nullptr);
      return 0;
    }
    DestroyWindow(h);
    return 0;
  case WM_TIMER:
    if (!busy) {
      KillTimer(h, 1);
      DestroyWindow(h);
    }
    return 0;
  case WM_DESTROY:
    PostQuitMessage(0);
    return 0;
  }
  return DefWindowProcW(h, msg, w, l);
}
} // namespace
int WINAPI WinMain(HINSTANCE inst, HINSTANCE, LPSTR, int show) {
  BackendScope backend_scope;
  SetProcessDPIAware();
  auto dc = GetDC(nullptr);
  scale = GetDeviceCaps(dc, LOGPIXELSX) / 96.f;
  ReleaseDC(nullptr, dc);
  RECT work{};
  SystemParametersInfoW(SPI_GETWORKAREA, 0, &work, 0);
  scale = std::min({scale, (work.bottom - work.top) / 620.f,
                    (work.right - work.left) / 800.f});
  if (scale <= 0)
    scale = 1;
  normal = makefont(15, 400);
  small = makefont(13, 400);
  brand = makefont(31, 700, L"Segoe UI");
  heading = makefont(21, 600);
  dark = CreateSolidBrush(panel);
  light = CreateSolidBrush(paper);
  white = CreateSolidBrush(RGB(255, 255, 255));
  WNDCLASSW wc{};
  wc.lpfnWndProc = proc;
  wc.hInstance = inst;
  wc.lpszClassName = L"NeulonWindow";
  wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
  wc.hIcon = LoadIconW(nullptr, IDI_APPLICATION);
  if (!RegisterClassW(&wc))
    return 1;
  auto h = CreateWindowExW(0, wc.lpszClassName, L"neulon",
                           WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN, CW_USEDEFAULT,
                           CW_USEDEFAULT,
                           std::min(px(1050), int(work.right - work.left)),
                           std::min(px(730), int(work.bottom - work.top)),
                           nullptr, nullptr, inst, nullptr);
  if (!h)
    return 1;
  ShowWindow(h, show);
  SetFocus(input);
  MSG msg;
  while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
    TranslateMessage(&msg);
    DispatchMessageW(&msg);
  }
  return 0;
}
