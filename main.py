import simulation
import analysis
import visualization


last_results = None
last_sample_paths = None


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
    print("[2] Show outcome histogram")
    print("[3] Show sample growth paths")
    print("[4] Exit")

    choice = input("\nChoose an option: ")

    if choice == "1":
        starting_amount = get_number("Starting investment amount: ")
        expected_return = get_number("Expected yearly return (%): ") / 100
        volatility = get_number("Market volatility (%): ") / 100
        years = get_years("Number of years: ")
        simulations = get_simulations("Number of simulations: ")
        goal_amount = get_number("Goal amount: ")

        last_results = simulation.simulate_investment(
            starting_amount,
            expected_return,
            volatility,
            years,
            simulations
        )

        last_sample_paths = simulation.generate_sample_paths(
            starting_amount,
            expected_return,
            volatility,
            years,
            path_count=5
        )

        average = analysis.calculate_average(last_results)
        median = analysis.calculate_median(last_results)
        percentile_10 = analysis.calculate_percentile(last_results, 10)
        percentile_90 = analysis.calculate_percentile(last_results, 90)
        best_case = analysis.calculate_best_case(last_results)
        worst_case = analysis.calculate_worst_case(last_results)

        goal_probability = analysis.calculate_probability_of_goal(
            last_results,
            goal_amount
        )

        loss_probability = analysis.calculate_probability_of_loss(
            last_results,
            starting_amount
        )

        print()
        print("Simulation Results")
        print("------------------")
        print(f"Average ending value:    ${average:,.2f}")
        print(f"Median ending value:     ${median:,.2f}")
        print(f"10th percentile:         ${percentile_10:,.2f}")
        print(f"90th percentile:         ${percentile_90:,.2f}")
        print(f"Best case:               ${best_case:,.2f}")
        print(f"Worst case:              ${worst_case:,.2f}")
        print(f"Chance of reaching goal: {goal_probability:.2f}%")
        print(f"Probability of loss:     {loss_probability:.2f}%")

    elif choice == "2":
        if last_results is None:
            print("Run a simulation first before showing the chart.")
        else:
            visualization.create_outcome_histogram(last_results)

    elif choice == "3":
        if last_sample_paths is None:
            print("Run a simulation first before showing the chart.")
        else:
            visualization.create_sample_paths_chart(last_sample_paths)

    elif choice == "4":
        print("Thanks for using the Monte Carlo Investment Simulator!")
        break

    else:
        print("Please choose a valid option.")