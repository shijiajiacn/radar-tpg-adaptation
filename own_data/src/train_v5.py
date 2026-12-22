"""v4 source training with the v5 additions (front end `pca`, augmentation `tilt20`). Same CLI as src/train.py."""
from . import v5  # noqa: F401  (applies the patch)
from .train import main

if __name__ == "__main__":
    main()
