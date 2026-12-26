@echo off
setlocal
cd /d "%~dp0"
if /I "%~1"=="-Vulkan" goto vulkan
if not "%~1"=="" goto usage
call build.cmd
exit /b %errorlevel%
:vulkan
call build-vulkan.cmd
exit /b %errorlevel%
:usage
echo Usage: build-infer.cmd [-Vulkan]
exit /b 2
