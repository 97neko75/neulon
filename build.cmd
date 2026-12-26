@echo off
setlocal
cd /d "%~dp0"
cmake -S . -B build-cpu-065 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DNEULON_VULKAN=OFF || goto failed
cmake --build build-cpu-065 -j 2 || goto failed
ctest --test-dir build-cpu-065 --output-on-failure || goto failed
cmake --install build-cpu-065 --prefix portable-065-cpu || goto failed
echo Ready: portable-065-cpu\neulon.exe
exit /b 0
:failed
echo Build failed. See the error above.
exit /b 1
