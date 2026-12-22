"""Entry point with the v8, v9 and v9b patches applied (same CLI as src/sfda_v9.py)."""
from . import v8  # noqa: F401
from . import v9  # noqa: F401
from . import v9b  # noqa: F401
from .sfda_v9 import main

if __name__ == "__main__":
    main()
