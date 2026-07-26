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