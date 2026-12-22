"""Entry point: src/sfda_v9.py with the v8 / v9 patches, on v10 multi-gesture streams (--streams FILE, see src/v10.py)."""
from . import v8  # noqa: F401
from . import v9  # noqa: F401
from . import v10

v10.take_streams_arg()                 # after the v8 / v9 patches, before the engine reads any data
from .sfda_v9 import main  # noqa: E402

if __name__ == "__main__":
    main()
    v10.write_marker()
