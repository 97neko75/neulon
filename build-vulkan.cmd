@echo off
setlocal
cd /d "%~dp0"
cmake -S . -B build-vk-065 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DNEULON_VULKAN=ON || goto failed
cmake --build build-vk-065 -j 2 || goto failed
ctest --test-dir build-vk-065 --output-on-failure || goto failed
cmake --install build-vk-065 --prefix portable-065-vulkan || goto failed
echo Ready: portable-065-vulkan\neulon.exe
exit /b 0
:failed
echo Build failed. See the error above. Vulkan SDK headers are required.
exit /b 1
