import numpy as np

from convergence import convergence
from efficiency import efficiency


def test_matches_convergence():
    args = (100, 0.07, 0.2, 2)

    rows = efficiency(*args, 256, repeats=10)

    expected = convergence(
        *args, [256], repeats=10
    )[0][1:]

    np.testing.assert_allclose(
        [row[0] for row in rows.values()],
        expected
    )


def test_score():
    for error, ms, score in efficiency(
        100, 0.07, 0.2, 2, 64, repeats=5
    ).values():
        assert ms >= 0
        np.testing.assert_allclose(score, error**2 * ms)


def test_constant_balance():
    rows = efficiency(100, 0, 0, 2, 64, repeats=3)

    assert all(
        error == score == 0
        for error, ms, score in rows.values()
    )


def test_invalid_settings():
    for n, repeats, seed in [
        (5, 3, 0),
        (4, 1, 0),
        (4, 3, -1)
    ]:
        with np.testing.assert_raises(ValueError):
            efficiency(
                100, 0.07, 0.2, 2, n,
                repeats=repeats,
                seed=seed
            )
