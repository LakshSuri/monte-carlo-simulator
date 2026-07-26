import simulation
import analysis


def get_number(prompt):
    while True:
        try:
            return float(input(prompt))
        except ValueError:
            print("Please enter a valid number.")


def get_years(prompt):
    while True:
        try:
            years = int(input(prompt))
            if years > 0:
                return years
            print("Please enter a number greater than 0.")
        except ValueError:
            print("Please enter a valid whole number.")


def get_simulations(prompt):
    while True:
        try:
            simulations = int(input(prompt))
            if simulations > 0:
                return simulations
            print("Please enter a number greater than 0.")
        except ValueError:
            print("Please enter a valid whole number.")


while True:
    print()
    print("====================================")
    print("   Monte Carlo Investment Simulator")
    print("====================================")
    print()
    print("[1] Run investment simulation")
    print("[2] Exit")

    choice = input("\nChoose an option: ")

    if choice == "1":
        starting_amount = get_number("Starting investment amount: ")
        expected_return = get_number("Expected yearly return (%): ") / 100
        volatility = get_number("Market volatility (%): ") / 100
        years = get_years("Number of years: ")
        simulations = get_simulations("Number of simulations: ")
        goal_amount = get_number("Goal amount: ")

        results = simulation.simulate_investment(
            starting_amount,
            expected_return,
            volatility,
            years,
            simulations
        )

        average = analysis.calculate_average(results)
        best_case = analysis.calculate_best_case(results)
        worst_case = analysis.calculate_worst_case(results)
        goal_probability = analysis.calculate_probability_of_goal(results, goal_amount)

        print()
        print("Simulation Results")
        print("------------------")
        print(f"Average ending value: ${average:,.2f}")
        print(f"Best case: ${best_case:,.2f}")
        print(f"Worst case: ${worst_case:,.2f}")
        print(f"Chance of reaching goal: {goal_probability:.2f}%")

    elif choice == "2":
        print("Thanks for using the Monte Carlo Investment Simulator!")
        break

    else:
        print("Please choose a valid option.")