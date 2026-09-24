@echo off
chcp 65001 >nul
if not exist ".venv" (
    echo Віртуальне середовище не знайдено. Спершу запустіть setup.bat
    pause
    exit /b 1
)
call ".venv\Scripts\activate.bat"
python main.py
pause
