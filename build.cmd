@echo off
setlocal
cd /d "%~dp0"
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DNEULON_VULKAN=OFF || goto failed
cmake --build build-cpu -j 2 || goto failed
ctest --test-dir build-cpu --output-on-failure || goto failed
cmake --install build-cpu --prefix portable-cpu || goto failed
echo Ready: portable-cpu\neulon.exe
exit /b 0
:failed
echo Build failed. See the error above.
exit /b 1
