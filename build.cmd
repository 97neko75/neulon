@echo off
setlocal
cd /d "%~dp0"
cmake -S . -B build-014 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ || goto failed
cmake --build build-014 -j 3 || goto failed
ctest --test-dir build-014 --output-on-failure || goto failed
cmake --install build-014 --prefix portable-014 || goto failed
echo Ready: portable-014\neulon.exe
pause
exit /b 0
:failed
echo Build failed
pause
exit /b 1
