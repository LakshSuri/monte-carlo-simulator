import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulation import simulate_investment, generate_sample_paths


def test_simulation_count():
    results = simulate_investment(
        10000,
        0.07,
        0.15,
        10,
        100
    )

    assert len(results) == 100


def test_zero_volatility():
    results = simulate_investment(
        10000,
        0.05,
        0,
        2,
        10
    )

    expected_value = 10000 * (1.05 ** 2)

    for result in results:
        assert result == expected_value


def test_zero_return_and_volatility():
    results = simulate_investment(
        10000,
        0,
        0,
        10,
        50
    )

    for result in results:
        assert result == 10000


def test_sample_path_count():
    paths = generate_sample_paths(
        10000,
        0.07,
        0.15,
        10,
        path_count=5
    )

    assert len(paths) == 5


def test_sample_path_length():
    paths = generate_sample_paths(
        10000,
        0.07,
        0.15,
        10,
        path_count=5
    )

    for path in paths:
        assert len(path) == 11


def test_sample_paths_start_at_initial_value():
    paths = generate_sample_paths(
        10000,
        0.07,
        0.15,
        10,
        path_count=5
    )

    for path in paths:
        assert path[0] == 10000