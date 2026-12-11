import random
import time
from dataclasses import dataclass
from math import isfinite

from environment import fitness
from .ga import GAConfig, validate_config
from .local_search import hill_climb
from .operators import crossover, mutate, random_individual, repair, select_parent


@dataclass
class MAConfig(GAConfig):
    local_search_rate: float = 0.2
    local_search_steps: int = 5


def run_ma(tasks, servers, config: MAConfig, time_ref: float, cost_ref: float) -> dict:
    validate_config(config)
    if not isfinite(config.local_search_rate) or not 0 <= config.local_search_rate <= 1:
        raise ValueError("local_search_rate must be between zero and one.")
    if isinstance(config.local_search_steps, bool) or not isinstance(config.local_search_steps, int) or config.local_search_steps < 0:
        raise ValueError("local_search_steps must be a non-negative integer.")

    start = time.perf_counter()
    deadline = start + config.max_runtime if config.max_runtime is not None else None
    rng = random.Random(config.seed)
    max_evals = config.max_evaluations
    rate, steps = config.local_search_rate, config.local_search_steps
    n = min(config.population_size, max_evals) if max_evals is not None else config.population_size

    def evaluate(ind):
        return fitness(tasks, servers, ind, time_ref, cost_ref, config.alpha)

    def stop():
        return (max_evals is not None and evals >= max_evals) or (
            deadline is not None and time.perf_counter() >= deadline
        )

    population = [random_individual(tasks, servers, rng) for _ in range(n)]
    fitnesses = [evaluate(ind) for ind in population]
    evals = len(population)
    best_fit, best = min(zip(fitnesses, population), key=lambda pair: pair[0])
    best = best.copy()
    history = [best_fit]

    for _ in range(config.generations):
        if stop():
            break

        ranked = sorted(range(n), key=fitnesses.__getitem__)
        generational = config.survivor_method == "generational"
        elite_count = min(config.elitism, n) if generational else 0
        elites = [population[i].copy() for i in ranked[:elite_count]]
        elite_fitnesses = [fitnesses[i] for i in ranked[:elite_count]]
        target_children = n - elite_count if generational else n
        if target_children == 0:
            break

        children, child_fitnesses = [], []
        tournament_k = min(config.tournament_k, n)
        while len(children) < target_children and not stop():
            p1 = select_parent(population, fitnesses, config.selection_method, tournament_k, rng)
            p2 = select_parent(population, fitnesses, config.selection_method, tournament_k, rng)
            child = crossover(p1, p2, rng, config.crossover_method) if rng.random() < config.crossover_rate else list(p1)
            child = mutate(repair(child, tasks, servers, rng), tasks, servers, config.mutation_rate, rng, config.mutation_method)
            child_fit = evaluate(child)
            evals += 1
            children.append(child)
            child_fitnesses.append(child_fit)
            if child_fit < best_fit:
                best_fit, best = child_fit, child.copy()

        if len(children) < target_children:
            history.append(best_fit)
            break

        if rate > 0 and steps > 0 and children:
            local_search_count = max(1, round(rate * len(children)))
            chosen = sorted(range(len(children)), key=child_fitnesses.__getitem__)[:local_search_count]
            for child_index in chosen:
                if stop():
                    break
                # The child fitness was already counted; local search counts only its new moves.
                remaining = max_evals - evals + 1 if max_evals is not None else None
                improved, improved_fit, hill_evals = hill_climb(
                    children[child_index], tasks, servers, evaluate, steps,
                    time_ref=time_ref, cost_ref=cost_ref, alpha=config.alpha,
                    max_evals=remaining, rng=rng, deadline=deadline, return_stats=True,
                )
                evals += max(0, hill_evals - 1)
                if improved_fit < child_fitnesses[child_index]:
                    children[child_index] = improved
                    child_fitnesses[child_index] = improved_fit
                    if improved_fit < best_fit:
                        best_fit, best = improved_fit, improved.copy()

        if generational:
            population = elites + children
            fitnesses = elite_fitnesses + child_fitnesses
        else:
            combined = list(zip(fitnesses, population)) + list(zip(child_fitnesses, children))
            combined.sort(key=lambda pair: pair[0])
            fitnesses = [fit for fit, _ in combined[:n]]
            population = [ind.copy() for _, ind in combined[:n]]

        gen_fit, gen_best = min(zip(fitnesses, population), key=lambda pair: pair[0])
        if gen_fit < best_fit:
            best_fit, best = gen_fit, gen_best.copy()
        history.append(best_fit)

    return {
        "best_allocation": best,
        "best_fitness": best_fit,
        "history": history,
        "runtime": time.perf_counter() - start,
        "evaluations": evals,
    }
