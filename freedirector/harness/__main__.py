# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Run the same command line as `freedirector` with `python -m freedirector.harness`."""
import sys

from freedirector.cli import main

if __name__ == "__main__":
    sys.exit(main())
