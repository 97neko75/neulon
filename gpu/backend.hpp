#pragma once
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "sync_range.hpp"

#ifdef NEULON_VK
#include <vulkan/vulkan_core.h>
#ifdef _WIN32
#ifndef NOMINMAX
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif
#ifndef WIN32_LEAN_AND_MEAN
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include <chrono>
#include <memory>
#include <mutex>
#include "compute.inc"
#include "gemm.inc"
#include "matvec.inc"
#endif

namespace neulon::gpu {
struct Buffer {
  const void *in=nullptr;
  void *out=nullptr;
  size_t words=0;
};
template<class T> inline Buffer input(const std::vector<T> &v) {
  static_assert(sizeof(T)==4);return {v.data(),nullptr,v.size()};
}
template<class T> inline Buffer output(std::vector<T> &v) {
  static_assert(sizeof(T)==4);return {nullptr,v.data(),v.size()};
}
template<class T> inline Buffer inout(std::vector<T> &v) {
  static_assert(sizeof(T)==4);return {v.data(),v.data(),v.size()};
}
inline uint32_t bits(float f) {return std::bit_cast<uint32_t>(f);}
enum class Mode { Auto, Cpu, Vulkan };
inline Mode parse_mode(const std::string &s) {
  if(s=="auto") return Mode::Auto;
  if(s=="cpu") return Mode::Cpu;
  if(s=="vulkan") return Mode::Vulkan;
  throw std::runtime_error("Backend must be auto, cpu or vulkan");
}
inline Mode &current_mode() {
  static thread_local Mode value=[] {
    auto p=std::getenv("NEULON_BACKEND");
    if(p && std::strcmp(p,"cpu")==0) return Mode::Cpu;
    if(p && std::strcmp(p,"vulkan")==0) return Mode::Vulkan;
    return Mode::Auto;
  }();
  return value;
}
inline bool requested() {
#ifdef NEULON_VK
  return current_mode()!=Mode::Cpu;
#else
  return false;
#endif
}
inline const char *name(Mode m) {return m==Mode::Auto?"auto":m==Mode::Cpu?"cpu":"vulkan";}
inline std::string quote(const std::string &s) {
  std::string r="\"";
  for(unsigned char c:s) {
    if(c=='"' || c=='\\') r+='\\';
    if(c>=32) r+=char(c);
  }
  return r+'"';
}
#ifdef NEULON_VK
#define NL_VK_FUNCTIONS(X) \
 X(CreateInstance) X(DestroyInstance) X(EnumeratePhysicalDevices) \
 X(GetPhysicalDeviceProperties) X(GetPhysicalDeviceMemoryProperties) \
 X(GetPhysicalDeviceQueueFamilyProperties) X(CreateDevice) X(DestroyDevice) \
 X(GetDeviceQueue) X(DeviceWaitIdle) X(CreateBuffer) X(DestroyBuffer) \
 X(GetBufferMemoryRequirements) X(AllocateMemory) X(FreeMemory) X(BindBufferMemory) \
 X(MapMemory) X(UnmapMemory) X(FlushMappedMemoryRanges) X(InvalidateMappedMemoryRanges) \
 X(CreateShaderModule) X(DestroyShaderModule) X(CreateDescriptorSetLayout) \
 X(DestroyDescriptorSetLayout) X(CreatePipelineLayout) X(DestroyPipelineLayout) \
 X(CreateComputePipelines) X(DestroyPipeline) X(CreateDescriptorPool) X(DestroyDescriptorPool) \
 X(AllocateDescriptorSets) X(UpdateDescriptorSets) X(CreateCommandPool) X(DestroyCommandPool) \
 X(AllocateCommandBuffers) X(ResetCommandBuffer) X(BeginCommandBuffer) X(EndCommandBuffer) \
 X(CmdPipelineBarrier) X(CmdBindPipeline) X(CmdBindDescriptorSets) X(CmdPushConstants) \
 X(CmdDispatch) X(QueueSubmit) X(QueueWaitIdle)

inline void require(bool ok,const std::string &message) {
  if(!ok) throw std::runtime_error(message);
}
struct Device {
#ifdef _WIN32
  HMODULE library=nullptr;
#else
  void *library=nullptr;
#endif
#define NL_DECLARE(n) decltype(&vk##n) n=nullptr;
  NL_VK_FUNCTIONS(NL_DECLARE)
#undef NL_DECLARE
  VkInstance instance=VK_NULL_HANDLE;
  VkPhysicalDevice physical=VK_NULL_HANDLE;
  VkDevice dev=VK_NULL_HANDLE;
  VkQueue queue=VK_NULL_HANDLE;
  VkBuffer buffer=VK_NULL_HANDLE;
  VkDeviceMemory memory=VK_NULL_HANDLE;
  VkDescriptorSetLayout desc=VK_NULL_HANDLE;
  VkPipelineLayout layout=VK_NULL_HANDLE;
  VkPipeline compute=VK_NULL_HANDLE,gemm=VK_NULL_HANDLE,matvec=VK_NULL_HANDLE;
  VkDescriptorPool pool=VK_NULL_HANDLE;
  VkDescriptorSet set=VK_NULL_HANDLE;
  VkCommandPool commands=VK_NULL_HANDLE;
  VkCommandBuffer cb=VK_NULL_HANDLE;
  VkPhysicalDeviceProperties props{};
  VkPhysicalDeviceMemoryProperties memprops{};
  uint32_t family=0,selected=0,device_count=0;
  size_t capacity=0, allocation=0, budget=0, peak=0;
  bool coherent=false,range_sync=true;
  sync067::Dirty dirty;
  VkPipeline bound_pipeline=VK_NULL_HANDLE;
  bool descriptors_bound=false;
  uint64_t batch_submissions=0,flushed_bytes=0,invalidated_bytes=0;
  uint64_t pipeline_binds=0,descriptor_binds=0;
  uint64_t resident_barriers=0,deferred_barriers=0;
  uint32_t *mapped=nullptr;
  uint64_t dispatches=0,uploaded=0,downloaded=0,fallbacks=0;
  double milliseconds=0;
  std::string failure;
  static constexpr size_t min_buffer=1024*1024;
  static void ok(VkResult r,const char *what) {
    if(r!=VK_SUCCESS) throw std::runtime_error(std::string(what)+" failed ("+std::to_string(r)+")");
  }
  void load() {
#ifdef _WIN32
    library=LoadLibraryW(L"vulkan-1.dll");
#else
    library=dlopen("libvulkan.so.1",RTLD_NOW|RTLD_LOCAL);
#endif
    require(library!=nullptr,"Vulkan loader unavailable");
#ifdef _WIN32
#define NL_SYMBOL(n) n=reinterpret_cast<decltype(n)>(GetProcAddress(library,"vk" #n));require(n!=nullptr,"Missing vk" #n);
#else
#define NL_SYMBOL(n) n=reinterpret_cast<decltype(n)>(dlsym(library,"vk" #n));require(n!=nullptr,"Missing vk" #n);
#endif
    NL_VK_FUNCTIONS(NL_SYMBOL)
#undef NL_SYMBOL
  }
  void make_pipeline(const uint32_t *code,size_t bytes,VkPipeline &out) {
    VkShaderModule mod=VK_NULL_HANDLE;
    VkShaderModuleCreateInfo si{};si.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    si.codeSize=bytes;si.pCode=code;ok(CreateShaderModule(dev,&si,nullptr,&mod),"vkCreateShaderModule");
    VkComputePipelineCreateInfo pi{};pi.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pi.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pi.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;pi.stage.module=mod;pi.stage.pName="main";pi.layout=layout;
    VkResult r=CreateComputePipelines(dev,VK_NULL_HANDLE,1,&pi,nullptr,&out);
    DestroyShaderModule(dev,mod,nullptr);ok(r,"vkCreateComputePipelines");
  }
  // Only resident decoding uses this pipeline. Other GPU tasks keep their
  // original startup cost and shader set.
  void enable_matvec() {
    if(!matvec) make_pipeline(matvec_spv,sizeof matvec_spv,matvec);
  }
  void init(bool allow_cpu) {
    load();
    VkApplicationInfo app{};app.sType=VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName="neulon";app.apiVersion=VK_API_VERSION_1_0;
    VkInstanceCreateInfo ci{};ci.sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;ci.pApplicationInfo=&app;
    ok(CreateInstance(&ci,nullptr,&instance),"vkCreateInstance");
    uint32_t count=0;ok(EnumeratePhysicalDevices(instance,&count,nullptr),"vkEnumeratePhysicalDevices");
    require(count>0,"No Vulkan physical devices");
    std::vector<VkPhysicalDevice> devices(count);
    ok(EnumeratePhysicalDevices(instance,&count,devices.data()),"vkEnumeratePhysicalDevices");
    device_count=count;
    const char *requested=std::getenv("NEULON_VK_DEVICE");
    int wanted=-1;
    if(requested) {
      char *end=nullptr;long v=std::strtol(requested,&end,10);
      require(end!=requested && *end==0 && v>=0 && v<count,"Invalid NEULON_VK_DEVICE");
      wanted=int(v);
    }
    int best=-1;
    for(uint32_t i=0;i<count;i++) {
      if(wanted>=0 && int(i)!=wanted) continue;
      VkPhysicalDeviceProperties p{};GetPhysicalDeviceProperties(devices[i],&p);
      if(p.deviceType==VK_PHYSICAL_DEVICE_TYPE_CPU && !allow_cpu && wanted<0) continue;
      if(p.limits.maxPushConstantsSize<104 || p.limits.maxComputeWorkGroupInvocations<64 ||
         p.limits.maxComputeWorkGroupSize[0]<64 || p.limits.maxComputeWorkGroupSize[1]<8) continue;
      uint32_t nq=0;GetPhysicalDeviceQueueFamilyProperties(devices[i],&nq,nullptr);
      std::vector<VkQueueFamilyProperties> qs(nq);GetPhysicalDeviceQueueFamilyProperties(devices[i],&nq,qs.data());
      for(uint32_t q=0;q<nq;q++) if(qs[q].queueCount && (qs[q].queueFlags&VK_QUEUE_COMPUTE_BIT)) {
        int score=p.deviceType==VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU?4:
          p.deviceType==VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU?3:
          p.deviceType==VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU?2:1;
        if(score>best) {best=score;physical=devices[i];props=p;family=q;selected=i;}
        break;
      }
    }
    require(physical!=VK_NULL_HANDLE,"No suitable Vulkan GPU (software devices require explicit selection)");
    GetPhysicalDeviceMemoryProperties(physical,&memprops);
    float priority=1.f;
    VkDeviceQueueCreateInfo qi{};qi.sType=VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qi.queueFamilyIndex=family;qi.queueCount=1;qi.pQueuePriorities=&priority;
    VkDeviceCreateInfo di{};di.sType=VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    di.queueCreateInfoCount=1;di.pQueueCreateInfos=&qi;
    ok(CreateDevice(physical,&di,nullptr,&dev),"vkCreateDevice");GetDeviceQueue(dev,family,0,&queue);
    size_t mb=128;
    if(auto env=std::getenv("NEULON_VK_MEMORY_MB")) {
      char *end=nullptr;long v=std::strtol(env,&end,10);
      require(end!=env && *end==0 && v>=4 && v<=1024,"NEULON_VK_MEMORY_MB must be 4..1024");
      mb=size_t(v);
    }
    budget=std::min(mb*1024*1024,size_t(props.limits.maxStorageBufferRange));
    size_t heap_limit=0;
    for(uint32_t i=0;i<memprops.memoryTypeCount;i++) {
      auto &t=memprops.memoryTypes[i];
      if(t.propertyFlags&VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
        heap_limit=std::max(heap_limit,size_t(memprops.memoryHeaps[t.heapIndex].size));
    }
    budget=std::min(budget,heap_limit);
    require(budget>=min_buffer,"Vulkan storage buffer limit too small");
    VkDescriptorSetLayoutBinding binding{};binding.binding=0;binding.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    binding.descriptorCount=1;binding.stageFlags=VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutCreateInfo dci{};dci.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dci.bindingCount=1;dci.pBindings=&binding;
    ok(CreateDescriptorSetLayout(dev,&dci,nullptr,&desc),"vkCreateDescriptorSetLayout");
    VkPushConstantRange range{};range.stageFlags=VK_SHADER_STAGE_COMPUTE_BIT;range.size=104;
    VkPipelineLayoutCreateInfo lci{};lci.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    lci.setLayoutCount=1;lci.pSetLayouts=&desc;lci.pushConstantRangeCount=1;lci.pPushConstantRanges=&range;
    ok(CreatePipelineLayout(dev,&lci,nullptr,&layout),"vkCreatePipelineLayout");
    make_pipeline(compute_spv,sizeof compute_spv,compute);make_pipeline(gemm_spv,sizeof gemm_spv,gemm);
    VkDescriptorPoolSize ps{};ps.type=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;ps.descriptorCount=1;
    VkDescriptorPoolCreateInfo pci{};pci.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pci.maxSets=1;pci.poolSizeCount=1;pci.pPoolSizes=&ps;
    ok(CreateDescriptorPool(dev,&pci,nullptr,&pool),"vkCreateDescriptorPool");
    VkDescriptorSetAllocateInfo ai{};ai.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool=pool;ai.descriptorSetCount=1;ai.pSetLayouts=&desc;
    ok(AllocateDescriptorSets(dev,&ai,&set),"vkAllocateDescriptorSets");
    VkCommandPoolCreateInfo cpi{};cpi.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpi.queueFamilyIndex=family;cpi.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    ok(CreateCommandPool(dev,&cpi,nullptr,&commands),"vkCreateCommandPool");
    VkCommandBufferAllocateInfo cai{};cai.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cai.commandPool=commands;cai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;cai.commandBufferCount=1;
    ok(AllocateCommandBuffers(dev,&cai,&cb),"vkAllocateCommandBuffers");
  }
  void free_buffer() {
    if(mapped) {UnmapMemory(dev,memory);mapped=nullptr;}
    if(buffer) {DestroyBuffer(dev,buffer,nullptr);buffer=VK_NULL_HANDLE;}
    if(memory) {FreeMemory(dev,memory,nullptr);memory=VK_NULL_HANDLE;}
    capacity=allocation=0;dirty.clear();
  }
  void reserve(size_t bytes) {
    require(bytes<=budget,"Vulkan arena exceeds configured memory budget");
    if(bytes<=capacity) return;
    size_t size=min_buffer;
    while(size<bytes && size<=budget/2) size*=2;
    if(size<bytes) size=budget;
    free_buffer();
    VkBufferCreateInfo bi{};bi.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size=size;bi.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;bi.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
    ok(CreateBuffer(dev,&bi,nullptr,&buffer),"vkCreateBuffer");
    VkMemoryRequirements req{};GetBufferMemoryRequirements(dev,buffer,&req);
    int type=-1;
    for(uint32_t i=0;i<memprops.memoryTypeCount;i++) {
      auto flags=memprops.memoryTypes[i].propertyFlags;
      if((req.memoryTypeBits&(1u<<i)) && (flags&VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
        if(type<0 || (flags&VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) type=int(i);
        if(flags&VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) break;
      }
    }
    require(type>=0,"No host-visible Vulkan memory type");
    coherent=(memprops.memoryTypes[type].propertyFlags&VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)!=0;
    VkMemoryAllocateInfo mi{};mi.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mi.allocationSize=req.size;mi.memoryTypeIndex=uint32_t(type);
    ok(AllocateMemory(dev,&mi,nullptr,&memory),"vkAllocateMemory");
    ok(BindBufferMemory(dev,buffer,memory,0),"vkBindBufferMemory");
    void *p=nullptr;ok(MapMemory(dev,memory,0,VK_WHOLE_SIZE,0,&p),"vkMapMemory");mapped=static_cast<uint32_t *>(p);
    capacity=size;allocation=size_t(req.size);peak=std::max(peak,allocation);
    VkDescriptorBufferInfo db{};db.buffer=buffer;db.range=size;
    VkWriteDescriptorSet w{};w.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet=set;w.dstBinding=0;w.descriptorCount=1;w.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;w.pBufferInfo=&db;
    UpdateDescriptorSets(dev,1,&w,0,nullptr);
  }
  struct Push {uint32_t op,count,b[12],p[12];};
  static_assert(sizeof(Push)==104);
  void host_written(size_t offset,size_t bytes) {
    if(!coherent && range_sync) dirty.add(offset,bytes);
  }
  void sync_range(bool flush,sync067::Range r) {
    VkMappedMemoryRange range{};range.sType=VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    range.memory=memory;range.offset=r.begin;range.size=r.size();
    if(flush) {
      ok(FlushMappedMemoryRanges(dev,1,&range),"vkFlushMappedMemoryRanges");
      flushed_bytes+=r.size();
    } else {
      ok(InvalidateMappedMemoryRanges(dev,1,&range),"vkInvalidateMappedMemoryRanges");
      invalidated_bytes+=r.size();
    }
  }
  // Only call after the batch has completed. Coherent memory needs no invalidate.
  void host_read(size_t offset,size_t bytes) {
    if(!coherent && range_sync && bytes)
      sync_range(false,sync067::aligned(offset,bytes,size_t(props.limits.nonCoherentAtomSize),allocation));
  }
  // Record multiple operations against persistent offsets in the mapped arena.
  // The caller owns all offsets and must wait for end_batch before host access.
  void begin_batch() {
    if(!coherent) {
      if(!range_sync) sync_range(true,{0,allocation});
      else if(!dirty.empty()) sync_range(true,sync067::aligned(dirty.begin,dirty.end-dirty.begin,
                                        size_t(props.limits.nonCoherentAtomSize),allocation));
    }
    dirty.clear();bound_pipeline=VK_NULL_HANDLE;descriptors_bound=false;
    ok(ResetCommandBuffer(cb,0),"vkResetCommandBuffer");
    VkCommandBufferBeginInfo begin{};begin.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    ok(BeginCommandBuffer(cb,&begin),"vkBeginCommandBuffer");
    VkMemoryBarrier barrier{};barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask=VK_ACCESS_HOST_WRITE_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    CmdPipelineBarrier(cb,VK_PIPELINE_STAGE_HOST_BIT|VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&barrier,0,nullptr,0,nullptr);
  }
  void record_batch(uint32_t op,size_t count,std::initializer_list<uint32_t> offsets,
                    std::initializer_list<uint32_t> params,bool barrier_after=true) {
    require(count && count<=UINT32_MAX && offsets.size()<=12 && params.size()<=12,
            "Invalid resident dispatch");
    Push push{};push.op=op;push.count=uint32_t(count);
    std::copy(offsets.begin(),offsets.end(),push.b);
    std::copy(params.begin(),params.end(),push.p);
    uint64_t gx,gy;
    if(op==0) {gx=(push.p[2]+7ull)/8;gy=(push.p[0]+7ull)/8;}
    else if(op==41) {
      require(matvec!=VK_NULL_HANDLE,"Resident matvec pipeline unavailable");
      uint64_t groups=(count+7)/8;
      gx=std::min<uint64_t>(groups,props.limits.maxComputeWorkGroupCount[0]);gy=(groups+gx-1)/gx;
    } else {
      uint64_t groups=(count+63)/64;
      gx=std::min<uint64_t>(groups,props.limits.maxComputeWorkGroupCount[0]);gy=(groups+gx-1)/gx;
    }
    require(gx && gy && gx<=props.limits.maxComputeWorkGroupCount[0] &&
            gy<=props.limits.maxComputeWorkGroupCount[1],"Resident dispatch exceeds device limits");
    VkPipeline pipeline=op==0?gemm:op==41?matvec:compute;
    if(bound_pipeline!=pipeline) {
      CmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pipeline);
      bound_pipeline=pipeline;++pipeline_binds;
    }
    // Both pipelines use the same pipeline layout.
    if(!descriptors_bound) {
      CmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,layout,0,1,&set,0,nullptr);
      descriptors_bound=true;++descriptor_binds;
    }
    CmdPushConstants(cb,layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof push,&push);
    CmdDispatch(cb,uint32_t(gx),uint32_t(gy),1);
    if(barrier_after) {
      VkMemoryBarrier barrier{};barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
      barrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
      barrier.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
      CmdPipelineBarrier(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0,1,&barrier,0,nullptr,0,nullptr);
      ++resident_barriers;
    } else ++deferred_barriers;
    ++dispatches;
  }
  void end_batch() {
    VkMemoryBarrier barrier{};barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;barrier.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
    CmdPipelineBarrier(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,
      0,1,&barrier,0,nullptr,0,nullptr);
    ok(EndCommandBuffer(cb),"vkEndCommandBuffer");
    VkSubmitInfo submit{};submit.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount=1;submit.pCommandBuffers=&cb;
    auto start=std::chrono::steady_clock::now();
    ok(QueueSubmit(queue,1,&submit,VK_NULL_HANDLE),"vkQueueSubmit");
    ok(QueueWaitIdle(queue),"vkQueueWaitIdle");
    ++batch_submissions;
    if(!coherent && !range_sync) sync_range(false,{0,allocation});
    milliseconds+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
  }
  void dispatch(uint32_t op,size_t count,const std::vector<Buffer> &buf,
                std::initializer_list<uint32_t> params) {
    require(count>0 && count<=UINT32_MAX && buf.size()<=12 && params.size()<=12,"Invalid GPU dispatch");
    Push push{};push.op=op;push.count=uint32_t(count);
    std::copy(params.begin(),params.end(),push.p);
    size_t words=0;
    for(size_t i=0;i<buf.size();i++) {
      words=(words+15)&~size_t(15);
      require(words<=UINT32_MAX && buf[i].words<=UINT32_MAX-words,"GPU arena offset overflow");
      push.b[i]=uint32_t(words);words+=buf[i].words;
    }
    require(words<=budget/4,"Vulkan arena exceeds configured memory budget");
    reserve(std::max(size_t(4),words*4));
    auto start=std::chrono::steady_clock::now();
    for(size_t i=0;i<buf.size();i++) if(buf[i].in && buf[i].words) {
      std::memcpy(mapped+push.b[i],buf[i].in,buf[i].words*4);uploaded+=buf[i].words*4;
    }
    VkMappedMemoryRange range{};range.sType=VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    range.memory=memory;range.size=VK_WHOLE_SIZE;
    if(!coherent) ok(FlushMappedMemoryRanges(dev,1,&range),"vkFlushMappedMemoryRanges");
    ok(ResetCommandBuffer(cb,0),"vkResetCommandBuffer");
    VkCommandBufferBeginInfo begin{};begin.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    ok(BeginCommandBuffer(cb,&begin),"vkBeginCommandBuffer");
    VkMemoryBarrier before{};before.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    before.srcAccessMask=VK_ACCESS_HOST_WRITE_BIT;before.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    CmdPipelineBarrier(cb,VK_PIPELINE_STAGE_HOST_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&before,0,nullptr,0,nullptr);
    CmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,op==0?gemm:compute);
    CmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,layout,0,1,&set,0,nullptr);
    CmdPushConstants(cb,layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof push,&push);
    uint64_t gx,gy;
    if(op==0) {gx=(push.p[2]+7ull)/8;gy=(push.p[0]+7ull)/8;}
    else {
      uint64_t groups=(count+63)/64;
      gx=std::min<uint64_t>(groups,props.limits.maxComputeWorkGroupCount[0]);gy=(groups+gx-1)/gx;
    }
    require(gx && gy && gx<=props.limits.maxComputeWorkGroupCount[0] &&
            gy<=props.limits.maxComputeWorkGroupCount[1],"Vulkan dispatch exceeds device limits");
    CmdDispatch(cb,uint32_t(gx),uint32_t(gy),1);
    VkMemoryBarrier after{};after.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    after.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;after.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
    CmdPipelineBarrier(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&after,0,nullptr,0,nullptr);
    ok(EndCommandBuffer(cb),"vkEndCommandBuffer");
    VkSubmitInfo submit{};submit.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;submit.commandBufferCount=1;submit.pCommandBuffers=&cb;
    ok(QueueSubmit(queue,1,&submit,VK_NULL_HANDLE),"vkQueueSubmit");
    ok(QueueWaitIdle(queue),"vkQueueWaitIdle");
    if(!coherent) ok(InvalidateMappedMemoryRanges(dev,1,&range),"vkInvalidateMappedMemoryRanges");
    for(size_t i=0;i<buf.size();i++) if(buf[i].out && buf[i].words) {
      std::memcpy(buf[i].out,mapped+push.b[i],buf[i].words*4);downloaded+=buf[i].words*4;
    }
    ++dispatches;
    milliseconds+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
  }
  ~Device() {
    if(dev) {
      if(DeviceWaitIdle) DeviceWaitIdle(dev);
      free_buffer();
      if(commands) DestroyCommandPool(dev,commands,nullptr);
      if(pool) DestroyDescriptorPool(dev,pool,nullptr);
      if(compute) DestroyPipeline(dev,compute,nullptr);
      if(gemm) DestroyPipeline(dev,gemm,nullptr);
      if(matvec) DestroyPipeline(dev,matvec,nullptr);
      if(layout) DestroyPipelineLayout(dev,layout,nullptr);
      if(desc) DestroyDescriptorSetLayout(dev,desc,nullptr);
      DestroyDevice(dev,nullptr);
    }
    if(instance && DestroyInstance) DestroyInstance(instance,nullptr);
#ifdef _WIN32
    if(library) FreeLibrary(library);
#else
    if(library) dlclose(library);
#endif
  }
};
#undef NL_VK_FUNCTIONS
struct Runtime;
inline Runtime &runtime();
struct Runtime {
  std::mutex mutex;
  std::unique_ptr<Device> device;
  std::string error;
  bool tried=false,tried_strict=false;
  uint64_t rejected=0;
  Device *get(bool strict) {
    if(device) return device.get();
    if(!tried || (strict && !tried_strict)) {
      tried=true;tried_strict=strict;
      try {
        auto d=std::make_unique<Device>();d->init(strict);device=std::move(d);error.clear();
        // The loader may register its own exit handlers during dlopen.
        // Release Vulkan objects before those handlers run.
#ifndef _WIN32
        std::atexit([]{runtime().device.reset();});
#endif
      } catch(const std::exception &e) {error=e.what();}
    }
    if(strict && !device) throw std::runtime_error(error);
    return device.get();
  }
};
inline Runtime &runtime() {static Runtime *r=new Runtime;return *r;}
inline void release() {
  auto &r=runtime();std::lock_guard lock(r.mutex);
  r.device.reset();r.tried=false;r.tried_strict=false;r.error.clear();r.rejected=0;
}
inline bool run(uint32_t op,size_t count,std::initializer_list<Buffer> buffers,
                std::initializer_list<uint32_t> params={}) {
  if(current_mode()==Mode::Cpu) return false;
  auto &r=runtime();std::lock_guard lock(r.mutex);
  auto d=r.get(current_mode()==Mode::Vulkan);
  if(!d) {++r.rejected;return false;}
  try {d->dispatch(op,count,std::vector<Buffer>(buffers),params);return true;}
  catch(const std::exception &e) {
    ++r.rejected;r.error=e.what();
    if(current_mode()==Mode::Vulkan) throw;
    return false;
  }
}
// Stable within this build and driver. Used only for local performance policy matching.
inline std::string identity() {
  auto &r=runtime();std::lock_guard lock(r.mutex);
  auto d=r.get(false);if(!d) return {};
  return std::string(d->props.deviceName)+"|"+std::to_string(d->props.vendorID)+"|"+
    std::to_string(d->props.deviceID)+"|"+std::to_string(d->props.driverVersion)+"|"+
    std::to_string(d->props.apiVersion)+"|"+std::to_string(d->budget);
}
inline std::string info() {
  auto &r=runtime();std::lock_guard lock(r.mutex);
  auto d=r.get(current_mode()==Mode::Vulkan);std::ostringstream s;
  s<<"{\"compiled\":true,\"mode\":"<<quote(name(current_mode()))<<",\"available\":"<<(d?"true":"false");
  if(d) s<<",\"device\":"<<quote(d->props.deviceName)<<",\"device_index\":"<<d->selected
    <<",\"device_count\":"<<d->device_count<<",\"device_type\":"<<int(d->props.deviceType)
    <<",\"vendor_id\":"<<d->props.vendorID<<",\"budget_bytes\":"<<d->budget
    <<",\"api_version\":"<<d->props.apiVersion<<",\"device_id\":"<<d->props.deviceID
    <<",\"driver_version\":"<<d->props.driverVersion;
  if(!r.error.empty()) s<<",\"error\":"<<quote(r.error);
  return s.str()+"}";
}
inline std::string stats(bool reset=false) {
  auto &r=runtime();std::lock_guard lock(r.mutex);std::ostringstream s;auto d=r.device.get();
  s<<"{\"dispatches\":"<<(d?d->dispatches:0)<<",\"uploaded_bytes\":"<<(d?d->uploaded:0)
   <<",\"downloaded_bytes\":"<<(d?d->downloaded:0)<<",\"peak_bytes\":"<<(d?d->peak:0)
   <<",\"dispatch_ms\":"<<(d?d->milliseconds:0)<<",\"fallbacks\":"<<r.rejected<<"}";
  if(reset) {r.rejected=0;if(d) {d->dispatches=d->uploaded=d->downloaded=0;d->milliseconds=0;}}
  return s.str();
}
#else
inline void release() {}
inline std::string identity() {return {};}
inline bool run(uint32_t,size_t,std::initializer_list<Buffer>,std::initializer_list<uint32_t> params={}) {
  if(current_mode()==Mode::Vulkan) throw std::runtime_error("This build has no Vulkan backend");
  return false;
}
inline std::string info() {return "{\"compiled\":false,\"available\":false,\"mode\":"+quote(name(current_mode()))+"}";}
inline std::string stats(bool=false) {return "{\"dispatches\":0,\"uploaded_bytes\":0,\"downloaded_bytes\":0,\"peak_bytes\":0,\"dispatch_ms\":0,\"fallbacks\":0}";}
#endif
inline Buffer raw_input(const float *p,size_t n) {return {p,nullptr,n};}
inline Buffer raw_output(float *p,size_t n,bool accumulate=false) {return {accumulate?p:nullptr,p,n};}
inline bool matrix(const float *a,const float *b,float *y,int n,int k,int d,
                   bool ta=false,bool tb=false,bool accumulate=false) {
  return run(0,size_t(n)*d,{raw_input(a,size_t(n)*k),raw_input(b,size_t(k)*d),
    raw_output(y,size_t(n)*d,accumulate)},
    {uint32_t(n),uint32_t(k),uint32_t(d),uint32_t(ta),uint32_t(tb),uint32_t(accumulate)});
}
inline bool axpy(const std::vector<float> &a,std::vector<float> &out,float scale=1) {
  return run(3,a.size(),{input(a),inout(out)},{bits(scale)});
}
inline void set_mode(const std::string &s) {
  Mode m=parse_mode(s);
#ifndef NEULON_VK
  if(m==Mode::Vulkan) throw std::runtime_error("This build has no Vulkan backend");
#endif
  current_mode()=m;
}
} // namespace neulon::gpu
