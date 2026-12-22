"""Entry point with the v8 patch applied (same CLI as src/tcshot.py)."""
from . import v8  # noqa: F401
from .tcshot import main

if __name__ == "__main__":
    main()
