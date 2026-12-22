"""Entry point: src/tcshot.py with the v8 and v13 patches (options --win / --snr-drop, see src/v13.py)."""
from . import v8  # noqa: F401
from . import v13

v13.take_args()                        # after the v8 patch, before the engine imports data helpers
from .tcshot import main  # noqa: E402

if __name__ == "__main__":
    main()
    v13.write_marker()
