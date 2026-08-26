import matplotlib.pyplot as plt


def create_outcome_histogram(results):
    plt.hist(results, bins=30)

    plt.title("Distribution of Simulated Outcomes")
    plt.xlabel("Ending Value ($)")
    plt.ylabel("Frequency")

    plt.grid(True)
    plt.show()


def create_sample_paths_chart(paths):
    for path in paths:
        plt.plot(path)

    plt.title("Sample Investment Paths")
    plt.xlabel("Years")
    plt.ylabel("Investment Value ($)")

    plt.grid(True)
    plt.show()


def create_scenario_comparison_chart(scenario_summaries):
    names = []
    medians = []

    for scenario in scenario_summaries:
        names.append(scenario["name"])
        medians.append(scenario["median"])

    plt.bar(names, medians)

    plt.title("Scenario Median Ending Value Comparison")
    plt.xlabel("Investment Scenario")
    plt.ylabel("Median Ending Value ($)")

    plt.grid(True, axis="y")
    plt.show()