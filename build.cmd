@echo off
cd /d "%~dp0"
cmake -S . -B build-012 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++ || goto fail
cmake --build build-012 || goto fail
python run.py build-012/neulon.exe || goto fail
echo Success
pause
exit /b 0
:fail
echo Failed. Check results/run-012.log if available.
pause
exit /b 1
