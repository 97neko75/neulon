@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
neulon-cli.exe selftest || goto fail
neulon-cli.exe info20 demo20/model/best || goto fail
neulon-cli.exe ask20 demo20/model/best "你好" || goto fail
neulon-train.exe eval20 demo20/valid.jsonl demo20/model/best || goto fail
neulon-cli.exe model-info --model demo16/model || goto fail
set "IMG=%TEMP%\neulon-check-%RANDOM%-%RANDOM%.png"
set "AUD=%TEMP%\neulon-check-%RANDOM%-%RANDOM%.wav"
neulon-cli.exe render20 demo20/model/best image "生成红色横条" --output "%IMG%" || goto fail
neulon-cli.exe render20 demo20/model/best audio "生成先低后高的声音" --max-tokens 2 --output "%AUD%" || goto fail
del "%IMG%" "%AUD%"
echo Checks passed.
exit /b 0
:fail
echo Check failed. Inspect the error above.
exit /b 1
