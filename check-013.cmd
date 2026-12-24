@echo off
cd /d "%~dp0"
python test_omni.py
if errorlevel 1 echo FAILED
pause
