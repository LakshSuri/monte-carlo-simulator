def calculate_average(results):
    return sum(results) / len(results)


def calculate_best_case(results):
    return max(results)


def calculate_worst_case(results):
    return min(results)


def calculate_probability_of_goal(results, goal_amount):
    count = 0

    for result in results:
        if result >= goal_amount:
            count += 1

    return (count / len(results)) * 100