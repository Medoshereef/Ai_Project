
from environment import validate_allocation


def hill_climb(individual, tasks, servers, fitness_fn, max_steps=50):
    current = individual.copy()
    current_fit = fitness_fn(current)

    for _ in range(max_steps):
        best = current
        best_fit = current_fit

        for i in range(len(current)):
            for s in range(len(servers)):
                if current[i] == s:
                    continue

                candidate = current.copy()
                candidate[i] = s

                if validate_allocation(tasks, servers, candidate):
                    score = fitness_fn(candidate)
                    if score < best_fit:
                        best, best_fit = candidate, score

        for i in range(len(current)):
            for j in range(i + 1, len(current)):
                if current[i] == current[j]:
                    continue

                candidate = current.copy()
                candidate[i], candidate[j] = candidate[j], candidate[i]

                if validate_allocation(tasks, servers, candidate):
                    score = fitness_fn(candidate)
                    if score < best_fit:
                        best, best_fit = candidate, score

        if best_fit >= current_fit:
            break

        current, current_fit = best, best_fit

    return current
