"""Entry point with the v8, v9 and v9b patches applied (same CLI as src/train.py)."""
from . import v8  # noqa: F401
from . import v9  # noqa: F401
from . import v9b  # noqa: F401
from .train import main

if __name__ == "__main__":
    main()
