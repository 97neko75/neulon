@echo off
setlocal
cd /d "%~dp0"
cmake -S . -B build-020 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ || goto failed
cmake --build build-020 -j 3 || goto failed
ctest --test-dir build-020 --output-on-failure || goto failed
cmake --install build-020 --prefix portable-020 || goto failed
echo Ready: portable-020\neulon.exe
exit /b 0
:failed
echo Build failed. See the error above.
exit /b 1
