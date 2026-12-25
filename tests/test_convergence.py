import numpy as np

from convergence import convergence


def test_repeatable_study():
    args = (100, 0.07, 0.2, 2, [64, 256])

    assert (
        convergence(*args, repeats=5)
        == convergence(*args, repeats=5)
    )


def test_no_randomness():
    assert convergence(
        100, 0, 0, 2, [64], repeats=3
    ) == [(64, 0, 0, 0)]


def test_known_case():
    small, large = convergence(
        100, 0.07, 0.2, 2, [64, 1024]
    )

    assert small[0] == 64 and large[0] == 1024
    assert np.all(np.array(large[1:]) < small[1:])
    assert 0 < large[2] < large[1]
    assert 0 < large[3] < large[1]


def test_invalid_counts():
    for counts in ([], [2], [5], [4.5]):
        with np.testing.assert_raises(ValueError):
            convergence(100, 0.07, 0.2, 2, counts)


def test_invalid_repeats():
    with np.testing.assert_raises(ValueError):
        convergence(
            100, 0.07, 0.2, 2, [64], repeats=1
        )
