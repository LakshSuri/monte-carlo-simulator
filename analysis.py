def calculate_average(results):
    return sum(results) / len(results)


def calculate_median(results):
    sorted_results = sorted(results)
    middle = len(sorted_results) // 2

    if len(sorted_results) % 2 == 0:
        return (sorted_results[middle - 1] + sorted_results[middle]) / 2

    return sorted_results[middle]


def calculate_best_case(results):
    return max(results)


def calculate_worst_case(results):
    return min(results)


def calculate_percentile(results, percentile):
    sorted_results = sorted(results)
    index = int((percentile / 100) * (len(sorted_results) - 1))
    return sorted_results[index]


def calculate_probability_of_goal(results, goal_amount):
    count = 0

    for result in results:
        if result >= goal_amount:
            count += 1

    return (count / len(results)) * 100


def calculate_probability_of_loss(results, starting_amount):
    count = 0

    for result in results:
        if result < starting_amount:
            count += 1

    return (count / len(results)) * 100


def summarize_results(results, starting_amount, goal_amount):
    return {
        "average": calculate_average(results),
        "median": calculate_median(results),
        "percentile_10": calculate_percentile(results, 10),
        "percentile_90": calculate_percentile(results, 90),
        "best_case": calculate_best_case(results),
        "worst_case": calculate_worst_case(results),
        "goal_probability": calculate_probability_of_goal(results, goal_amount),
        "loss_probability": calculate_probability_of_loss(results, starting_amount)
    }