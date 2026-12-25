"""One function of scikit-image 0.26.0 (BSD licence, see LICENSE-scikit-image.txt):
a stroke reduced to its centre line. Only this file of it is needed, so the
170 MB of the whole package and what it pulls in are not installed.
Made for Python 3.12; for another Python take the same file from that
version's scikit-image."""
import numpy as np

from ._skeletonize_various_cy import _fast_skeletonize


def centre_line(shape):
    return np.asarray(_fast_skeletonize(np.ascontiguousarray(shape, dtype=bool)), bool)
