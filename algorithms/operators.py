"""GA operators. An individual is `list[int]`: allocation[i] = server index for task i (-1 = unallocated)."""
import random
from environment import can_run, get_feasible_servers


def random_individual(tasks, servers, rng: random.Random) -> list[int]:
    return [
        rng.choice(feasible) if (feasible := get_feasible_servers(task, servers)) else -1
        for task in tasks
    ]


def tournament_selection(population, fitnesses, k, rng):
    winner = min(rng.sample(range(len(population)), k), key=fitnesses.__getitem__)
    return population[winner]


def crossover(parent_a, parent_b, rng):
    return [rng.choice(genes) for genes in zip(parent_a, parent_b)]


def two_point_crossover(parent_a, parent_b, rng):
    n = len(parent_a)
    if n < 2:
        return list(parent_a)
    i, j = sorted(rng.sample(range(n), 2))
    return list(parent_a[:i]) + list(parent_b[i:j]) + list(parent_a[j:])


def mutate(individual, tasks, servers, rate, rng):
    child = list(individual)
    for i, task in enumerate(tasks):
        if rng.random() >= rate:
            continue
        feasible = get_feasible_servers(task, servers)
        options = [s for s in feasible if s != child[i]] or feasible
        child[i] = rng.choice(options) if options else -1
    return child


def repair(individual, tasks, servers, rng):
    """Preserve valid task-server genes and only repair unallocated or infeasible ones."""
    n_servers = len(servers)
    child = list(individual)
    for i, (task, s) in enumerate(zip(tasks, child)):
        if 0 <= s < n_servers and can_run(task, servers[s]):
            continue
        feasible = get_feasible_servers(task, servers)
        child[i] = rng.choice(feasible) if feasible else -1
    return child
