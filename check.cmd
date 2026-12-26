@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0verify-040.ps1" %*
exit /b %errorlevel%
