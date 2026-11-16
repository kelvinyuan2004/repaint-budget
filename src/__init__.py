# src/__init__.py
import sys
from pathlib import Path

REPAINT_PATH = str(Path(__file__).resolve().parent.parent / "external" / "RePaint")
if REPAINT_PATH not in sys.path:
    sys.path.insert(0, REPAINT_PATH)