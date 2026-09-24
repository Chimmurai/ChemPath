@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

echo ============================================================
echo   ChemPathForGit -- встановлення залежностей
echo ============================================================
echo.

REM --- 1. Перевірка Python -------------------------------------------------
where python >nul 2>nul
if errorlevel 1 (
    echo [ПОМИЛКА] Python не знайдено в PATH.
    echo Встановіть Python 3.10+ з https://www.python.org/downloads/
    echo і обов'язково увімкніть опцію "Add Python to PATH" під час встановлення.
    pause
    exit /b 1
)

for /f "tokens=2" %%v in ('python --version 2^>^&1') do set PYVER=%%v
echo Знайдено Python %PYVER%
echo.

REM --- 2. Створення віртуального середовища --------------------------------
if not exist ".venv" (
    echo [1/3] Створюю віртуальне середовище .venv ...
    python -m venv .venv
) else (
    echo [1/3] Віртуальне середовище .venv вже існує -- пропускаю створення.
)

call ".venv\Scripts\activate.bat"
if errorlevel 1 (
    echo [ПОМИЛКА] Не вдалося активувати віртуальне середовище.
    pause
    exit /b 1
)
echo.

REM --- 3. Встановлення залежностей ------------------------------------------
echo [2/3] Оновлюю pip ...
python -m pip install --upgrade pip >nul

echo [3/3] Встановлюю залежності з requirements.txt (це може зайняти кілька хвилин)...
pip install -r requirements.txt
if errorlevel 1 (
    echo [ПОМИЛКА] Не вдалося встановити залежності. Перевірте з'єднання з інтернетом.
    pause
    exit /b 1
)
echo.

echo ============================================================
echo   Готово. Перед першим запуском переконайтесь, що data\product\
echo   містить усі 4 файли (див. розділ "Data" у README.md) --
echo   вони завеликі для git і завантажуються окремо.
echo   Запуск:
echo       run.bat
echo   або вручну:
echo       .venv\Scripts\activate
echo       python main.py
echo ============================================================
echo.
pause
