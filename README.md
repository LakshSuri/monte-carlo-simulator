# Monte Carlo Investment Simulator

**[Coding Journey — Portfolio Hub](https://github.com/LakshSuri/coding-journey)**

A Python project that simulates thousands of possible investment outcomes using Monte Carlo methods.

I built this project to learn more about probability, risk, financial modeling, and how simulations can be used to explore different investment scenarios.

## Features

- Runs thousands of simulated investment outcomes
- Uses expected return and volatility assumptions
- Calculates average and median ending values
- Calculates 10th and 90th percentile outcomes
- Calculates best-case and worst-case results
- Estimates the probability of reaching a financial goal
- Estimates the probability of ending below the starting investment
- Shows a histogram of simulated ending values
- Shows sample investment growth paths
- Compares conservative, moderate, and aggressive scenarios
- Creates a scenario comparison chart
- Includes automated tests

## Project Structure

```text
monte-carlo-simulator
│
├── main.py
│   └── User interface and input handling
│
├── simulation.py
│   └── Monte Carlo simulation engine
│
├── analysis.py
│   └── Statistical and risk analysis
│
├── visualization.py
│   └── Charts and data visualization
│
├── tests/
│   ├── test_analysis.py
│   └── test_simulation.py
│
├── README.md
└── .gitignore
```

## Built With

- Python
- Matplotlib
- Pytest
- Git
- GitHub

## How to Run

Run the program with:

```bash
python3 main.py
```

## Testing

Run the automated tests with:

```bash
pytest
```

The test suite checks the analysis functions and core simulation behavior.

## Example Simulation

Example inputs:

```text
Starting investment: $10,000
Expected yearly return: 7%
Volatility: 15%
Years: 20
Simulations: 10,000
Goal: $50,000
```

The simulator produces results such as:

```text
Average ending value
Median ending value
10th percentile
90th percentile
Best case
Worst case
Chance of reaching goal
Probability of loss
```

Because the model uses random simulations, exact results change each time the program is run.

## Scenario Comparison

The program also compares three example investment assumptions:

```text
Conservative
Expected return: 4%
Volatility: 8%

Moderate
Expected return: 7%
Volatility: 15%

Aggressive
Expected return: 10%
Volatility: 22%
```

These are example assumptions used to demonstrate differences in risk and potential outcomes. They are not predictions or investment recommendations.

## What I Learned

Through this project, I practiced:

- Python programming
- Monte Carlo simulation
- Probability and statistics
- Financial risk modeling
- Percentile analysis
- Data visualization
- Automated testing
- Git and version control
- Organizing a multi-file software project

## Limitations

This simulator is an educational model.

Real financial markets are more complicated than the assumptions used here. Returns are not guaranteed to follow a normal distribution, and historical or assumed returns do not guarantee future performance.

Created by:

Laksh Suri
