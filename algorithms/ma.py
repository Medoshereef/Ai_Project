import random
import time
from dataclasses import dataclass

from environment import fitness
from .ga import GAConfig
from .local_search import hill_climb
from .operators import crossover, mutate, random_individual, repair, tournament_selection


@dataclass
class MAConfig(GAConfig):
    local_search_rate: float = 0.2
    local_search_steps: int = 5


def run_ma(tasks, servers, config: MAConfig, time_ref: float, cost_ref: float) -> dict:
    start = time.perf_counter()
    deadline = start + config.max_runtime if config.max_runtime is not None else None
    rng = random.Random(config.seed)
    max_evals = config.max_evaluations
    rate, steps = config.local_search_rate, config.local_search_steps

    if not 0 <= rate <= 1:
        raise ValueError("Invalid local search rate")
    if steps < 0:
        raise ValueError("Invalid local search steps")

    def evaluate(ind):
        return fitness(tasks, servers, ind, time_ref, cost_ref, config.alpha)

    def stop():
        return (max_evals is not None and evals >= max_evals) or (
            deadline is not None and time.perf_counter() >= deadline
        )

    n = min(config.population_size, max_evals) if max_evals is not None else config.population_size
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
        elitism = min(config.elitism, n)
        elite = [population[i].copy() for i in ranked[:elitism]]
        elite_fit = [fitnesses[i] for i in ranked[:elitism]]

        children, child_fit = [], []
        k_tourn = min(config.tournament_k, n)

        while len(elite) + len(children) < n and not stop():
            p1 = tournament_selection(population, fitnesses, k_tourn, rng)
            p2 = tournament_selection(population, fitnesses, k_tourn, rng)
            child = crossover(p1, p2, rng) if rng.random() < config.crossover_rate else p1.copy()
            child = mutate(repair(child, tasks, servers, rng), tasks, servers, config.mutation_rate, rng)
            fit = evaluate(child)
            evals += 1
            children.append(child)
            child_fit.append(fit)
            if fit < best_fit:
                best_fit, best = fit, child.copy()

        if len(elite) + len(children) < n:
            history.append(best_fit)
            break

        if rate > 0 and steps > 0 and children:
            top_k = max(1, round(rate * len(children)))
            for c_idx in sorted(range(len(children)), key=child_fit.__getitem__)[:top_k]:
                if stop():
                    break
                rem = (max_evals - evals + 1) if max_evals is not None else None
                imp, imp_fit, hc_evals = hill_climb(
                    children[c_idx], tasks, servers, evaluate, steps,
                    time_ref=time_ref, cost_ref=cost_ref, alpha=config.alpha,
                    max_evals=rem, rng=rng, deadline=deadline, return_stats=True,
                )
                evals += max(0, hc_evals - 1)
                if imp_fit < child_fit[c_idx]:
                    children[c_idx], child_fit[c_idx] = imp, imp_fit
                    if imp_fit < best_fit:
                        best_fit, best = imp_fit, imp.copy()

        population = elite + children
        fitnesses = elite_fit + child_fit
        history.append(best_fit)

    return {
        "best_allocation": best,
        "best_fitness": best_fit,
        "history": history,
        "runtime": time.perf_counter() - start,
        "evaluations": evals,
    }
