@echo off
cd /d "%~dp0"
py -3 start_bl2.py
if errorlevel 1 pause
