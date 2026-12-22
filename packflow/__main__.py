"""python -m packflow: start the program and open its window. --no-window is for development."""
import os
import sys

from . import server


def main() -> int:
    key = os.environ.pop("PACKFLOW_KEY", "") if "--restarted" in sys.argv else ""
    return server.run(window="--no-window" not in sys.argv, key=key)


if __name__ == "__main__":
    sys.exit(main())
