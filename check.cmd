@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
neulon-cli.exe selftest || goto fail
neulon-cli.exe model-info --model demo16/model || goto fail
neulon-cli.exe ask "描述图像和声音" --image demo16/assets/example.png --audio demo16/assets/example.wav || goto fail
neulon-train.exe eval demo16/valid.jsonl demo16/model || goto fail
neulon-cli.exe synth-info --model demo17/model || goto fail
neulon-train.exe synth-eval demo17/valid.jsonl demo17/model || goto fail
set "IMG=%TEMP%\neulon-check-%RANDOM%-%RANDOM%.png"
set "AUD=%TEMP%\neulon-check-%RANDOM%-%RANDOM%.wav"
neulon-cli.exe render-image "生成红色横条" --model demo17/model --output "%IMG%" || goto fail
neulon-cli.exe render-audio "生成先低后高的声音" --model demo17/model --limit 2 --output "%AUD%" || goto fail
del "%IMG%" "%AUD%"
echo Checks passed.
exit /b 0
:fail
echo Check failed. Inspect the error above.
exit /b 1
