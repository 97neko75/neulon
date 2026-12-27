@echo off
setlocal
cd /d "%~dp0"
cmake -S . -B build-vulkan -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DNEULON_VULKAN=ON || goto failed
cmake --build build-vulkan -j 2 || goto failed
ctest --test-dir build-vulkan --output-on-failure || goto failed
cmake --install build-vulkan --prefix portable-vulkan || goto failed
echo Ready: portable-vulkan\neulon.exe
exit /b 0
:failed
echo Build failed. See the error above. Vulkan SDK headers are required.
exit /b 1
