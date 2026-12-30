@echo off
cd /d "%~dp0"
echo Choose a metal nut image in the file picker.
".venv\Scripts\python.exe" predict.py
if errorlevel 1 pause
