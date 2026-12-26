@echo off
setlocal
cd /d "%~dp0"
cmake -S . -B build-vk-040 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DNEULON_VULKAN=ON || goto failed
cmake --build build-vk-040 -j 3 || goto failed
ctest --test-dir build-vk-040 --output-on-failure || goto failed
cmake --install build-vk-040 --prefix portable-040-vulkan || goto failed
echo Ready: portable-040-vulkan\neulon.exe
exit /b 0
:failed
echo Build failed. Check the Vulkan SDK headers and the error above.
exit /b 1
