@echo off
chcp 65001 >nul
cd /d "%~dp0"
neulon-cli.exe selftest || goto fail
neulon-cli.exe model-info || goto fail
neulon-cli.exe ask "Hello" || goto fail
neulon-cli.exe ask "描述图像和声音" --image order/test2.bmp --audio order/test1.wav || goto fail
neulon-cli.exe omni-check joint/model.bin || goto fail
neulon-train.exe eval joint.jsonl joint --batch 8 || goto fail
echo Checks passed.
pause
exit /b 0
:fail
echo Check failed.
pause
exit /b 1
