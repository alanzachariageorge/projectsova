"""Allow running SOVA as `python -m sova`."""

import sys

from sova.cli import main

if __name__ == "__main__":
    sys.exit(main())
