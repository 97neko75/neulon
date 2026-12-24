@echo off
cd /d "%~dp0"
python run.py || goto fail
echo Success
pause
exit /b 0
:fail
echo Failed. Check results/run-012.log if available.
pause
exit /b 1
