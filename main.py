#!/usr/bin/env python3
"""ChemPath entry point.

    python main.py              interactive menu
    python main.py A B          one search: route from substance A to substance B
"""
import sys

from chempath.cli import main

if __name__ == "__main__":
    sys.exit(main())
