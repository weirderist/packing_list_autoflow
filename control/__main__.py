"""python -m control: opens the page in a window of its own. The program ends when the window is closed."""
import sys

from .server import run

if __name__ == "__main__":
    sys.exit(run())
