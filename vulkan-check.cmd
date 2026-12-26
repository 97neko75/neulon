@echo off
setlocal
cd /d "%~dp0"
if exist neulon-cli.exe (set "CLI=neulon-cli.exe") else (set "CLI=portable-040-vulkan\neulon-cli.exe")
"%CLI%" vk-info || exit /b 1
"%CLI%" vk-check || exit /b 1
"%CLI%" vk-bench 256 5
exit /b %errorlevel%
