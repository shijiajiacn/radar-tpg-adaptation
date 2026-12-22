"""Entry point of src/roid_v11.py with the v8, v9 and v9b patches applied (Pantomime folds 2 / 3, whose final source
models were trained subject-disjoint in v9b). Same CLI as src/roid_v11.py."""
from . import v8  # noqa: F401
from . import v9  # noqa: F401
from . import v9b  # noqa: F401
from .roid_v11 import main

if __name__ == "__main__":
    main()
