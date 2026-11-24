import random
import time
from dataclasses import dataclass
from environment.simulator import generate_tasks, get_servers, simulate
from operators import random_individual, tournament_selection, crossover, mutate, repair
from environment import fitness

@dataclass
class GAConfig:
    population_size: int = 50
    generations: int = 200
    crossover_rate: float = 0.8
    mutation_rate: float = 0.05
    tournament_k: int = 3
    elitism: int = 2
    alpha: float = 0.5       # time vs cost weight in fitness()
    seed: int | None = None

def _best(population, fitnesses):
    return min(zip(fitnesses, population), key=lambda pair: pair[0])

def run_ga(tasks, servers, config: GAConfig, time_ref: float, cost_ref: float) -> dict:
    start = time.perf_counter()
    rng = random.Random(config.seed)
    n = config.population_size
    evaluate = lambda pop: [fitness(tasks, servers, ind, time_ref, cost_ref, config.alpha) for ind in pop]

    population = [random_individual(tasks, servers, rng) for _ in range(n)]
    fitnesses = evaluate(population)
    best_fit, best = _best(population, fitnesses)
    history = [best_fit]

    for _ in range(config.generations):
        ranked = sorted(range(n), key=fitnesses.__getitem__)
        offspring = [population[i] for i in ranked[:config.elitism]]      # elitism
        while len(offspring) < n:
            a = tournament_selection(population, fitnesses, config.tournament_k, rng)
            b = tournament_selection(population, fitnesses, config.tournament_k, rng)
            child = crossover(a, b, rng) if rng.random() < config.crossover_rate else a
            child = repair(child, tasks, servers, rng)
            offspring.append(mutate(child, tasks, servers, config.mutation_rate, rng))
        population, fitnesses = offspring, evaluate(offspring)
        gen_fit, gen_best = _best(population, fitnesses)
        if gen_fit < best_fit:
            best_fit, best = gen_fit, gen_best
        history.append(best_fit)

    return {"best_allocation": best, "best_fitness": best_fit,
            "history": history, "runtime": time.perf_counter() - start}

