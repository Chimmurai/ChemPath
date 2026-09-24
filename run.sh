#!/usr/bin/env bash
set -e
if [ ! -d ".venv" ]; then
    echo "Віртуальне середовище не знайдено. Спершу запустіть ./setup.sh"
    exit 1
fi
source .venv/bin/activate
python main.py
''