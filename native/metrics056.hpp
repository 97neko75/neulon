#pragma once
#include <chrono>
#include <cstdint>
#include <cstdio>
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#elif defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#endif
namespace metrics056 {
using Clock=std::chrono::steady_clock;
inline double seconds(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now()-start).count();
}
// Process-wide high water mark, including the runtime and loaded libraries.
inline uint64_t peak_bytes() {
#ifdef _WIN32
  using Fn=BOOL (WINAPI *)(HANDLE,PPROCESS_MEMORY_COUNTERS,DWORD);
  auto fn=reinterpret_cast<Fn>(GetProcAddress(GetModuleHandleW(L"kernel32.dll"),
                                               "K32GetProcessMemoryInfo"));
  PROCESS_MEMORY_COUNTERS c{};c.cb=sizeof(c);
  return fn && fn(GetCurrentProcess(),&c,sizeof(c))?uint64_t(c.PeakWorkingSetSize):0;
#elif defined(__unix__) || defined(__APPLE__)
#if defined(__linux__)
  // VmHWM belongs to the current address space and avoids carrying a
  // Python launcher's pre-exec high water mark into small-model reports.
  if(FILE *f=std::fopen("/proc/self/status","r")) {
    char line[256];unsigned long long kb=0;bool found=false;
    while(std::fgets(line,sizeof line,f)) {
      if(std::sscanf(line,"VmHWM: %llu kB",&kb)==1) {found=true;break;}
    }
    std::fclose(f);
    if(found) return uint64_t(kb)*1024;
  }
#endif
  rusage r{};if(getrusage(RUSAGE_SELF,&r)) return 0;
#ifdef __APPLE__
  return uint64_t(r.ru_maxrss);
#else
  return uint64_t(r.ru_maxrss)*1024;
#endif
#else
  return 0;
#endif
}
}
