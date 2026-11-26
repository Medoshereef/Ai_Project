
import random
import time
from dataclasses import dataclass
from environment import fitness
from .ga import GAConfig
from .local_search import hill_climb
from .operators import random_individual, tournament_selection, crossover, mutate, repair


@dataclass
class MAConfig(GAConfig):
    local_search_rate: float = 0.2
    local_search_steps: int = 10


def run_ma(tasks, servers, config: GAConfig, time_ref: float, cost_ref: float) -> dict:
    start = time.perf_counter()
    rng = random.Random(config.seed)
    n = config.population_size

    rate = getattr(config, "local_search_rate", 0.2)
    steps = getattr(config, "local_search_steps", 10)

    if not 0 <= rate <= 1:
        raise ValueError("Invalid local search rate")

    if steps < 0:
        raise ValueError("Invalid local search steps")

    def evaluate(individual):
        return fitness(tasks, servers, individual, time_ref, cost_ref, config.alpha)

    population = [random_individual(tasks, servers, rng) for _ in range(n)]
    fitnesses = [evaluate(ind) for ind in population]

    idx = min(range(n), key=fitnesses.__getitem__)
    best = population[idx].copy()
    best_fit = fitnesses[idx]
    history = [best_fit]

    for _ in range(config.generations):
        ranked = sorted(range(n), key=fitnesses.__getitem__)
        offspring = [population[i].copy() for i in ranked[:config.elitism]]

        while len(offspring) < n:
            p1 = tournament_selection(population, fitnesses, config.tournament_k, rng)
            p2 = tournament_selection(population, fitnesses, config.tournament_k, rng)

            if rng.random() < config.crossover_rate:
                child = crossover(p1, p2, rng)
            else:
                child = p1.copy()

            child = repair(child, tasks, servers, rng)
            child = mutate(child, tasks, servers, config.mutation_rate, rng)

            if rate > 0 and steps > 0 and rng.random() < rate:
                child = hill_climb(child, tasks, servers, evaluate, steps)

            offspring.append(child)

        population = offspring
        fitnesses = [evaluate(ind) for ind in population]

        idx = min(range(n), key=fitnesses.__getitem__)

        if fitnesses[idx] < best_fit:
            best_fit = fitnesses[idx]
            best = population[idx].copy()

        history.append(best_fit)

    return {
        "best_allocation": best,
        "best_fitness": best_fit,
        "history": history,
        "runtime": time.perf_counter() - start
    }
