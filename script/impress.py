#!/usr/bin/env python3
"""IMPRESS experiment runner. Run `script/impress.py --help` for commands."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from impress.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
