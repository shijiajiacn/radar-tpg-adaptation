"""Entry point with the v8 patch applied (same CLI as src/train.py)."""
from . import v8  # noqa: F401
from .train import main

if __name__ == "__main__":
    main()
