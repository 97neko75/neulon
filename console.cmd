@echo off
cd /d "%~dp0"
python lm.py chat
if errorlevel 1 pause
