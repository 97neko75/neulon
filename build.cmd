@echo off
setlocal
cd /d "%~dp0"
cmake -S . -B build-017 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ || goto failed
cmake --build build-017 -j 3 || goto failed
ctest --test-dir build-017 --output-on-failure || goto failed
cmake --install build-017 --prefix portable-017 || goto failed
echo Ready: portable-017\neulon.exe
exit /b 0
:failed
echo Build failed. See the error above.
exit /b 1
