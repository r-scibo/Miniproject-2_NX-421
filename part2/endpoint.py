"""A separate no-CV run of the common 26-donor endpoint."""
from pathlib import Path
from threadpoolctl import threadpool_limits
import numpy as np

from experiments import curve, read_arrays
from recordings import sha


def endpoint(folder):
    # The parent cache already keys the data, estimator version and settings.
    # Only the no-CV routine supplies the predictions used for the curve.
    file = folder / ("endpoint_" + sha(Path(__file__))[:16] + ".npz")
    if not file.exists():
        data = read_arrays()
        with threadpool_limits(limits=1):
            result = curve(data, list(range(1,27)))
        with file.with_suffix(".tmp").open("wb") as f:
            np.savez_compressed(f, **result)
        file.with_suffix(".tmp").replace(file)
    with np.load(folder / "outer_27.npz") as held, np.load(file) as separate:
        for field in ("ids","donors","fixed"):
            np.testing.assert_array_equal(held[field], separate[field])
    return file
