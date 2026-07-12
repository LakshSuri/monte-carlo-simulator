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