import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis import (
    calculate_average,
    calculate_median,
    calculate_best_case,
    calculate_worst_case,
    calculate_percentile,
    calculate_probability_of_goal,
    calculate_probability_of_loss
)


def test_average():
    results = [10, 20, 30]
    assert calculate_average(results) == 20


def test_median_odd():
    results = [10, 20, 30]
    assert calculate_median(results) == 20


def test_median_even():
    results = [10, 20, 30, 40]
    assert calculate_median(results) == 25


def test_best_case():
    results = [10, 20, 30]
    assert calculate_best_case(results) == 30


def test_worst_case():
    results = [10, 20, 30]
    assert calculate_worst_case(results) == 10


def test_percentile():
    results = [10, 20, 30, 40, 50]
    assert calculate_percentile(results, 50) == 30


def test_probability_of_goal():
    results = [5000, 10000, 15000, 20000]
    probability = calculate_probability_of_goal(results, 15000)

    assert probability == 50


def test_probability_of_loss():
    results = [5000, 9000, 11000, 15000]
    probability = calculate_probability_of_loss(results, 10000)

    assert probability == 50