#!/usr/bin/env bash
# ChemPathForGit -- встановлення залежностей ЛИШЕ (без побудови бази --
# дані завантажуються окремо, див. розділ "Data" у README.md).
set -e

echo "============================================================"
echo "  ChemPathForGit -- встановлення залежностей"
echo "============================================================"
echo

if ! command -v python3 &> /dev/null; then
    echo "[ПОМИЛКА] python3 не знайдено. Встановіть Python 3.10+."
    exit 1
fi
echo "Знайдено: $(python3 --version)"

if [ ! -d ".venv" ]; then
    echo "[1/3] Створюю віртуальне середовище .venv ..."
    python3 -m venv .venv
else
    echo "[1/3] .venv вже існує -- пропускаю."
fi

source .venv/bin/activate

echo "[2/3] Оновлюю pip ..."
pip install --upgrade pip -q

echo "[3/3] Встановлюю залежності з requirements.txt ..."
pip install -r requirements.txt

echo
echo "============================================================"
echo "  Готово. Перед першим запуском переконайтесь, що data/product/"
echo "  містить усі 4 файли (див. розділ \"Data\" у README.md) --"
echo "  вони завеликі для git і завантажуються окремо."
echo "  Запуск:  ./run.sh   або   source .venv/bin/activate && python main.py"
echo "============================================================"
