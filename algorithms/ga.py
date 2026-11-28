import random
import time
from dataclasses import dataclass
from .operators import random_individual, tournament_selection, crossover, mutate, repair
from environment import fitness

@dataclass
class GAConfig:
    population_size: int = 40
    generations: int = 120
    crossover_rate: float = 0.8
    mutation_rate: float = 0.05
    tournament_k: int = 3
    elitism: int = 2
    alpha: float = 0.5       # time vs cost weight in fitness()
    seed: int | None = None
    max_evaluations: int | None = None
    max_runtime: float | None = None

def _best(population, fitnesses):
    return min(zip(fitnesses, population), key=lambda pair: pair[0])

def run_ga(tasks, servers, config: GAConfig, time_ref: float, cost_ref: float) -> dict:
    start = time.perf_counter()
    deadline = (start + config.max_runtime) if config.max_runtime is not None else None
    rng = random.Random(config.seed)
    n = config.population_size
    max_evals = config.max_evaluations
    evaluate = lambda pop: [fitness(tasks, servers, ind, time_ref, cost_ref, config.alpha) for ind in pop]

    population = [random_individual(tasks, servers, rng) for _ in range(n)]
    if max_evals is not None and max_evals < n:
        population = population[:max_evals]
        n = len(population)
    fitnesses = evaluate(population)
    evals = len(population)
    best_fit, best = _best(population, fitnesses)
    history = [best_fit]

    for _ in range(config.generations):
        if (max_evals is not None and evals >= max_evals) or (deadline is not None and time.perf_counter() >= deadline):
            break
        ranked = sorted(range(n), key=fitnesses.__getitem__)
        elitism = min(config.elitism, n)
        offspring = [population[i] for i in ranked[:elitism]]      # elitism
        elite_fitnesses = [fitnesses[i] for i in ranked[:elitism]]
        while len(offspring) < n:
            a = tournament_selection(population, fitnesses, min(config.tournament_k, n), rng)
            b = tournament_selection(population, fitnesses, min(config.tournament_k, n), rng)
            child = crossover(a, b, rng) if rng.random() < config.crossover_rate else a
            child = repair(child, tasks, servers, rng)
            offspring.append(mutate(child, tasks, servers, config.mutation_rate, rng))

        to_eval = offspring[elitism:]
        if max_evals is not None:
            remaining = max_evals - evals
            if remaining <= 0:
                break
            if len(to_eval) > remaining:
                to_eval = to_eval[:remaining]
                offspring = offspring[:elitism] + to_eval

        if deadline is not None:
            new_fitnesses = []
            for ind in to_eval:
                if time.perf_counter() >= deadline:
                    break
                new_fitnesses.append(fitness(tasks, servers, ind, time_ref, cost_ref, config.alpha))
            evals += len(new_fitnesses)
            if len(new_fitnesses) < len(to_eval) or len(offspring) < n:
                for ind, fit in zip(to_eval[:len(new_fitnesses)], new_fitnesses):
                    if fit < best_fit:
                        best_fit, best = fit, ind
                history.append(best_fit)
                break
        else:
            new_fitnesses = evaluate(to_eval)
            evals += len(to_eval)
            if len(offspring) < n:
                for ind, fit in zip(to_eval, new_fitnesses):
                    if fit < best_fit:
                        best_fit, best = fit, ind
                history.append(best_fit)
                break

        population = offspring
        fitnesses = elite_fitnesses + new_fitnesses
        gen_fit, gen_best = _best(population, fitnesses)
        if gen_fit < best_fit:
            best_fit, best = gen_fit, gen_best
        history.append(best_fit)

    return {
        "best_allocation": best,
        "best_fitness": best_fit,
        "history": history,
        "runtime": time.perf_counter() - start,
        "evaluations": evals,
    }

