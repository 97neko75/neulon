@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0verify-lite-062.ps1" %*
exit /b %errorlevel%
