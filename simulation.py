import random


def simulate_investment(starting_amount, yearly_return, volatility, years, simulations):
    results = []

    for _ in range(simulations):
        value = starting_amount

        for _ in range(years):
            yearly_change = random.gauss(yearly_return, volatility)
            value *= (1 + yearly_change)

        results.append(value)

    return results


def generate_sample_paths(starting_amount, yearly_return, volatility, years, path_count=5):
    paths = []

    for _ in range(path_count):
        value = starting_amount
        path = [starting_amount]

        for _ in range(years):
            yearly_change = random.gauss(yearly_return, volatility)
            value *= (1 + yearly_change)
            path.append(value)

        paths.append(path)

    return paths