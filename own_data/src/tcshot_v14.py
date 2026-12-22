"""Entry point: src/tcshot.py with the v8 and v14 patches (option --target, see src/v14.py)."""
from . import v8  # noqa: F401
from . import v14

v14.take_args()                        # after the v8 patch, before the engine runs
from .tcshot import main  # noqa: E402

if __name__ == "__main__":
    main()
    v14.write_marker()
