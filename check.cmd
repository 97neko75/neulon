@echo off
chcp 65001 >nul
cd /d "%~dp0"
neulon-cli.exe selftest || goto fail
neulon-cli.exe model-info --model demo16/model || goto fail
neulon-cli.exe ask "描述图像和声音" --image demo16/assets/example.png --audio demo16/assets/example.wav || goto fail
neulon-train.exe eval demo16/valid.jsonl demo16/model || goto fail
echo Checks passed.
pause
exit /b 0
:fail
echo Check failed.
pause
exit /b 1
