@echo off
setlocal
cd /d "%~dp0"
cmake -S . -B build-016 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ || goto failed
cmake --build build-016 -j 3 || goto failed
ctest --test-dir build-016 --output-on-failure || goto failed
cmake --install build-016 --prefix portable-016 || goto failed
echo Ready: portable-016\neulon.exe
pause
exit /b 0
:failed
echo Build failed.
pause
exit /b 1
