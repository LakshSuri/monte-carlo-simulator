import simulation
import analysis
import visualization


last_results = None
last_sample_paths = None
last_scenario_summaries = None


def get_positive_number(prompt):
    while True:
        try:
            value = float(input(prompt))

            if value > 0:
                return value

            print("Please enter a number greater than 0.")

        except ValueError:
            print("Please enter a valid number.")


def get_nonnegative_number(prompt):
    while True:
        try:
            value = float(input(prompt))

            if value >= 0:
                return value

            print("Please enter a number that is 0 or greater.")

        except ValueError:
            print("Please enter a valid number.")


def get_positive_integer(prompt):
    while True:
        try:
            value = int(input(prompt))

            if value > 0:
                return value

            print("Please enter a whole number greater than 0.")

        except ValueError:
            print("Please enter a valid whole number.")


def print_summary(summary):
    print(f"Average ending value:    ${summary['average']:,.2f}")
    print(f"Median ending value:     ${summary['median']:,.2f}")
    print(f"10th percentile:         ${summary['percentile_10']:,.2f}")
    print(f"90th percentile:         ${summary['percentile_90']:,.2f}")
    print(f"Best case:               ${summary['best_case']:,.2f}")
    print(f"Worst case:              ${summary['worst_case']:,.2f}")
    print(f"Chance of reaching goal: {summary['goal_probability']:.2f}%")
    print(f"Probability of loss:     {summary['loss_probability']:.2f}%")


while True:
    print()
    print("====================================")
    print("   Monte Carlo Investment Simulator")
    print("====================================")
    print()
    print("[1] Run investment simulation")
    print("[2] Show outcome histogram")
    print("[3] Show sample growth paths")
    print("[4] Compare investment scenarios")
    print("[5] Show scenario comparison chart")
    print("[6] Exit")

    choice = input("\nChoose an option: ")

    if choice == "1":
        starting_amount = get_positive_number("Starting investment amount: ")
        expected_return = get_nonnegative_number(
            "Expected yearly return (%): "
        ) / 100
        volatility = get_nonnegative_number(
            "Market volatility (%): "
        ) / 100
        years = get_positive_integer("Number of years: ")
        simulations = get_positive_integer("Number of simulations: ")
        goal_amount = get_positive_number("Goal amount: ")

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

        summary = analysis.summarize_results(
            last_results,
            starting_amount,
            goal_amount
        )

        print()
        print("Simulation Results")
        print("------------------")
        print_summary(summary)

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
        starting_amount = get_positive_number("Starting investment amount: ")
        years = get_positive_integer("Number of years: ")
        simulations = get_positive_integer(
            "Number of simulations per scenario: "
        )
        goal_amount = get_positive_number("Goal amount: ")

        scenarios = [
            ("Conservative", 0.04, 0.08),
            ("Moderate", 0.07, 0.15),
            ("Aggressive", 0.10, 0.22)
        ]

        last_scenario_summaries = []

        print()
        print("Scenario Comparison")
        print("-------------------")

        for name, expected_return, volatility in scenarios:
            results = simulation.simulate_investment(
                starting_amount,
                expected_return,
                volatility,
                years,
                simulations
            )

            summary = analysis.summarize_results(
                results,
                starting_amount,
                goal_amount
            )

            summary["name"] = name
            summary["expected_return"] = expected_return
            summary["volatility"] = volatility

            last_scenario_summaries.append(summary)

            print()
            print(name)
            print("-" * len(name))
            print(f"Expected return: {expected_return * 100:.0f}%")
            print(f"Volatility:      {volatility * 100:.0f}%")
            print(f"Median value:    ${summary['median']:,.2f}")
            print(f"10th percentile: ${summary['percentile_10']:,.2f}")
            print(f"90th percentile: ${summary['percentile_90']:,.2f}")
            print(f"Goal probability: {summary['goal_probability']:.2f}%")
            print(f"Loss probability: {summary['loss_probability']:.2f}%")

    elif choice == "5":
        if last_scenario_summaries is None:
            print("Compare investment scenarios first before showing the chart.")
        else:
            visualization.create_scenario_comparison_chart(
                last_scenario_summaries
            )

    elif choice == "6":
        print("Thanks for using the Monte Carlo Investment Simulator!")
        break

    else:
        print("Please choose a valid option.")