#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <vulkan/vulkan_core.h>
namespace neulon::vk {
#include "kernel.inc"
inline void ok(VkResult v) {
  if (v != VK_SUCCESS)
    throw std::runtime_error("Vulkan result " + std::to_string(v));
}
struct Device {
  VkInstance instance{};
  VkDevice dev{};
  VkQueue queue{};
  VkBuffer buffer{};
  VkDeviceMemory memory{};
  VkShaderModule module{};
  VkPipelineLayout layout{};
  VkPipeline pipeline{};
  VkDescriptorSetLayout desc{};
  VkDescriptorPool pool{};
  VkDescriptorSet set{};
  VkCommandPool commands{};
  VkCommandBuffer cb{};
  float *ptr = nullptr;
  static constexpr size_t capacity = 32 * 1024 * 1024;
  void init() {
    VkInstanceCreateInfo ic{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ok(vkCreateInstance(&ic, nullptr, &instance));
    uint32_t count = 0;
    ok(vkEnumeratePhysicalDevices(instance, &count, nullptr));
    std::vector<VkPhysicalDevice> list(count);
    ok(vkEnumeratePhysicalDevices(instance, &count, list.data()));
    VkPhysicalDevice chosen{};
    uint32_t family = 0;
    for (auto physical : list) {
      uint32_t n = 0;
      vkGetPhysicalDeviceQueueFamilyProperties(physical, &n, nullptr);
      std::vector<VkQueueFamilyProperties> q(n);
      vkGetPhysicalDeviceQueueFamilyProperties(physical, &n, q.data());
      for (uint32_t i = 0; i < n; i++)
        if (q[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
          family = i;
          chosen = physical;
          break;
        }
      if (chosen)
        break;
    }
    if (!chosen)
      throw std::runtime_error("No compute queue");
    float priority = 1;
    VkDeviceQueueCreateInfo qc{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qc.queueFamilyIndex = family;
    qc.queueCount = 1;
    qc.pQueuePriorities = &priority;
    VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dc.queueCreateInfoCount = 1;
    dc.pQueueCreateInfos = &qc;
    ok(vkCreateDevice(chosen, &dc, nullptr, &dev));
    vkGetDeviceQueue(dev, family, 0, &queue);
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = capacity;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    ok(vkCreateBuffer(dev, &bi, nullptr, &buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, buffer, &req);
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(chosen, &mp);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    VkMemoryPropertyFlags flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t i = 0;
    for (; i < mp.memoryTypeCount; i++)
      if ((req.memoryTypeBits & (1u << i)) &&
          (mp.memoryTypes[i].propertyFlags & flags) == flags)
        break;
    if (i == mp.memoryTypeCount)
      throw std::runtime_error("No coherent buffer");
    ai.memoryTypeIndex = i;
    ok(vkAllocateMemory(dev, &ai, nullptr, &memory));
    ok(vkBindBufferMemory(dev, buffer, memory, 0));
    void *mapped = nullptr;
    ok(vkMapMemory(dev, memory, 0, capacity, 0, &mapped));
    ptr = static_cast<float *>(mapped);
    VkDescriptorSetLayoutBinding binding{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                         1, VK_SHADER_STAGE_COMPUTE_BIT,
                                         nullptr};
    VkDescriptorSetLayoutCreateInfo di{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    di.bindingCount = 1;
    di.pBindings = &binding;
    ok(vkCreateDescriptorSetLayout(dev, &di, nullptr, &desc));
    VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, 12};
    VkPipelineLayoutCreateInfo li{
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    li.setLayoutCount = 1;
    li.pSetLayouts = &desc;
    li.pushConstantRangeCount = 1;
    li.pPushConstantRanges = &range;
    ok(vkCreatePipelineLayout(dev, &li, nullptr, &layout));
    VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    si.codeSize = sizeof(shader);
    si.pCode = shader;
    ok(vkCreateShaderModule(dev, &si, nullptr, &module));
    VkComputePipelineCreateInfo ci{
        VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.layout = layout;
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = module;
    ci.stage.pName = "main";
    ok(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr,
                                &pipeline));
    VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo pi{
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.maxSets = 1;
    pi.poolSizeCount = 1;
    pi.pPoolSizes = &size;
    ok(vkCreateDescriptorPool(dev, &pi, nullptr, &pool));
    VkDescriptorSetAllocateInfo alloc{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    alloc.descriptorPool = pool;
    alloc.descriptorSetCount = 1;
    alloc.pSetLayouts = &desc;
    ok(vkAllocateDescriptorSets(dev, &alloc, &set));
    VkDescriptorBufferInfo info{buffer, 0, capacity};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = set;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &info;
    vkUpdateDescriptorSets(dev, 1, &write, 0, nullptr);
    VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cp.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cp.queueFamilyIndex = family;
    ok(vkCreateCommandPool(dev, &cp, nullptr, &commands));
    VkCommandBufferAllocateInfo ca{
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ca.commandPool = commands;
    ca.commandBufferCount = 1;
    ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ok(vkAllocateCommandBuffers(dev, &ca, &cb));
    VkPhysicalDeviceProperties prop;
    vkGetPhysicalDeviceProperties(chosen, &prop);
    std::fprintf(stderr, "[Vulkan] %s\n", prop.deviceName);
  }
  void multiply(const float *a, const float *b, float *y, int n, int k, int d) {
    std::memcpy(ptr, a, 4 * n * k);
    std::memcpy(ptr + n * k, b, 4 * k * d);
    ok(vkResetCommandBuffer(cb, 0));
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    ok(vkBeginCommandBuffer(cb, &begin));
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1,
                            &set, 0, nullptr);
    int dims[] = {n, k, d};
    vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 12, dims);
    vkCmdDispatch(cb, (d + 7) / 8, (n + 7) / 8, 1);
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr,
                         0, nullptr);
    ok(vkEndCommandBuffer(cb));
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cb;
    ok(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE));
    ok(vkQueueWaitIdle(queue));
    std::memcpy(y, ptr + n * k + k * d, 4 * n * d);
  }
  ~Device() {
    if (dev) {
      vkDeviceWaitIdle(dev);
      vkDestroyCommandPool(dev, commands, nullptr);
      vkDestroyDescriptorPool(dev, pool, nullptr);
      vkDestroyPipeline(dev, pipeline, nullptr);
      vkDestroyShaderModule(dev, module, nullptr);
      vkDestroyPipelineLayout(dev, layout, nullptr);
      vkDestroyDescriptorSetLayout(dev, desc, nullptr);
      if (ptr)
        vkUnmapMemory(dev, memory);
      vkDestroyBuffer(dev, buffer, nullptr);
      vkFreeMemory(dev, memory, nullptr);
      vkDestroyDevice(dev, nullptr);
    }
    if (instance)
      vkDestroyInstance(instance, nullptr);
  }
};
inline bool enabled = std::getenv("NEULON_VULKAN") != nullptr;
inline bool compute(const float *a, const float *b, float *y, int n, int k,
                    int d) {
  if (!enabled || 1LL * n * k * d < 1000000 || n > 524280 || d > 524280 ||
      4LL * (1LL * n * k + 1LL * k * d + 1LL * n * d) > Device::capacity)
    return false;
  static Device device;
  static std::mutex mutex;
  std::lock_guard lock(mutex);
  if (!device.ptr)
    device.init();
  device.multiply(a, b, y, n, k, d);
  return true;
}
} // namespace neulon::vk
