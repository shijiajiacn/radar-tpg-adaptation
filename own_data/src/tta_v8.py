"""Entry point with the v8 patch applied (same CLI as src/tta.py)."""
from . import v8  # noqa: F401
from .tta import main

if __name__ == "__main__":
    main()
