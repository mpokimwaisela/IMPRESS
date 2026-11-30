#!/usr/bin/env python3
"""Entry point: build, prepare, run, plot and test the IMPreSS experiments."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.cli import main

if __name__ == "__main__":
    sys.exit(main())
