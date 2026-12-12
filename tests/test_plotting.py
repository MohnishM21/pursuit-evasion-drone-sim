import numpy as np

from pursuit.plotting import _runs


def test_runs_wrap_around_the_circle():
    flags = np.array([True, True, False, False, True, True, True])
    runs = sorted(_runs(flags))
    # the two True runs at the ends join across index 0
    assert runs == [(2, 2, False), (4, 5, True)]
    assert sum(length for _, length, _ in runs) == len(flags)


def test_runs_uniform():
    assert _runs(np.ones(5, dtype=bool)) == [(0, 5, True)]
    assert _runs(np.zeros(5, dtype=bool)) == [(0, 5, False)]
