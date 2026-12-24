"""python -m packflow: start the program and open its window. --no-window is for development, --self-test for the updater."""
from __future__ import annotations

import os
import sys

from . import server, update


def main() -> int:
    if "--self-test" in sys.argv:
        wrong = update.self_test()
        if wrong:
            print(wrong)
        return 1 if wrong else 0
    key = os.environ.pop("PACKFLOW_KEY", "") if "--restarted" in sys.argv else ""
    return server.run(window="--no-window" not in sys.argv, key=key)


if __name__ == "__main__":
    sys.exit(main())
