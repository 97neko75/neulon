@echo off
cd /d "%~dp0"
build-014\neulon-cli.exe vk-check
if errorlevel 1 echo Failed. Use the default CPU edition.
pause
