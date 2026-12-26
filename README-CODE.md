# 精简源码包

此包包含构建引擎和程序所需的 C++ 源码、着色器、第三方头文件和 0.5 合成样本。旧版模型与完整回归测试数据未包含在内。

Windows 安装 MinGW-w64 GCC/G++、CMake 和 Ninja 后运行 build-code.cmd。输出在 build-code 目录。GPU 构建还需要 Vulkan 头文件，可在命令行添加 -DNEULON_VULKAN=ON 并设置 VULKAN_SDK。

需要旧版模型、完整自动测试与安装打包时，请使用完整源码包。
