"""GA operators for task-to-server allocation chromosomes."""
import random

from environment import can_run, get_feasible_servers


SELECTION_METHODS = {"tournament", "roulette", "rank"}
CROSSOVER_METHODS = {"uniform", "one_point", "two_point"}
MUTATION_METHODS = {"random", "swap"}
SURVIVOR_METHODS = {"generational", "plus"}


def random_individual(tasks, servers, rng: random.Random) -> list[int]:
    return [
        rng.choice(feasible) if (feasible := get_feasible_servers(task, servers)) else -1
        for task in tasks
    ]


def tournament_selection(population, fitnesses, k, rng):
    if not population or len(population) != len(fitnesses):
        raise ValueError("Population and fitness values must be non-empty and equal in length.")
    if not 1 <= k <= len(population):
        raise ValueError("Tournament size must be between 1 and the population size.")
    winner = min(rng.sample(range(len(population)), k), key=fitnesses.__getitem__)
    return population[winner]


def select_parent(population, fitnesses, method, tournament_k, rng):
    """Select one parent for a minimization objective."""
    if not population or len(population) != len(fitnesses):
        raise ValueError("Population and fitness values must be non-empty and equal in length.")
    if method == "tournament":
        return tournament_selection(population, fitnesses, min(tournament_k, len(population)), rng)
    if method == "rank":
        ranked = sorted(range(len(population)), key=fitnesses.__getitem__)
        weights = [0.0] * len(population)
        for rank, index in enumerate(ranked):
            weights[index] = len(population) - rank
        chosen = rng.choices(range(len(population)), weights=weights, k=1)[0]
        return population[chosen]
    if method == "roulette":
        finite = [value for value in fitnesses if value < float("inf")]
        if len(finite) != len(fitnesses):
            return population[rng.randrange(len(population))]
        best, worst = min(finite), max(finite)
        span = worst - best
        if span <= 1e-15:
            return population[rng.randrange(len(population))]
        # Lower objective values receive larger roulette-wheel weights.
        weights = [(worst - value) / span + 1e-12 for value in fitnesses]
        chosen = rng.choices(range(len(population)), weights=weights, k=1)[0]
        return population[chosen]
    raise ValueError(f"Unknown parent selection method: {method}")


def crossover(parent_a, parent_b, rng, method="uniform"):
    if len(parent_a) != len(parent_b):
        raise ValueError("Parent chromosomes must have the same length.")
    if method == "uniform":
        return [rng.choice(genes) for genes in zip(parent_a, parent_b)]
    if method == "one_point":
        return one_point_crossover(parent_a, parent_b, rng)
    if method == "two_point":
        return two_point_crossover(parent_a, parent_b, rng)
    raise ValueError(f"Unknown crossover method: {method}")


def one_point_crossover(parent_a, parent_b, rng):
    if len(parent_a) != len(parent_b):
        raise ValueError("Parent chromosomes must have the same length.")
    n = len(parent_a)
    if n < 2:
        return list(parent_a)
    cut = rng.randrange(1, n)
    return list(parent_a[:cut]) + list(parent_b[cut:])


def two_point_crossover(parent_a, parent_b, rng):
    if len(parent_a) != len(parent_b):
        raise ValueError("Parent chromosomes must have the same length.")
    n = len(parent_a)
    if n < 2:
        return list(parent_a)
    i, j = sorted(rng.sample(range(n + 1), 2))
    return list(parent_a[:i]) + list(parent_b[i:j]) + list(parent_a[j:])


def mutate(individual, tasks, servers, rate, rng, method="random"):
    child = list(individual)
    if method == "random":
        for i, task in enumerate(tasks):
            if rng.random() >= rate:
                continue
            feasible = get_feasible_servers(task, servers)
            options = [s for s in feasible if s != child[i]] or feasible
            child[i] = rng.choice(options) if options else -1
    elif method == "swap":
        if len(child) > 1:
            for i in range(len(child)):
                if rng.random() >= rate:
                    continue
                j = rng.randrange(len(child) - 1)
                if j >= i:
                    j += 1
                if can_run(tasks[i], servers[child[j]]) and can_run(tasks[j], servers[child[i]]):
                    child[i], child[j] = child[j], child[i]
    else:
        raise ValueError(f"Unknown mutation method: {method}")
    return child


def repair(individual, tasks, servers, rng):
    """Preserve valid task-server genes and only repair unallocated or infeasible ones."""
    n_servers = len(servers)
    child = list(individual)
    if len(child) != len(tasks):
        raise ValueError("Chromosome length must match the number of tasks.")
    for i, (task, s) in enumerate(zip(tasks, child)):
        if isinstance(s, int) and 0 <= s < n_servers and can_run(task, servers[s]):
            continue
        feasible = get_feasible_servers(task, servers)
        child[i] = rng.choice(feasible) if feasible else -1
    return child
