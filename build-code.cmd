@echo off
setlocal
cd /d "%~dp0"
cmake -S . -B build-code -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DBUILD_TESTING=OFF -DNEULON_VULKAN=OFF || exit /b 1
cmake --build build-code -j 2 || exit /b 1
echo Build complete: build-code
exit /b 0
