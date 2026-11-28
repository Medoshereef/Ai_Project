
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
    local_search_steps: int = 5


def run_ma(tasks, servers, config: MAConfig, time_ref: float, cost_ref: float) -> dict:
    start = time.perf_counter()
    deadline = (start + config.max_runtime) if config.max_runtime is not None else None
    rng = random.Random(config.seed)
    n = config.population_size
    max_evals = config.max_evaluations

    rate = config.local_search_rate
    steps = config.local_search_steps

    if not 0 <= rate <= 1:
        raise ValueError("Invalid local search rate")

    if steps < 0:
        raise ValueError("Invalid local search steps")

    def evaluate(individual):
        return fitness(tasks, servers, individual, time_ref, cost_ref, config.alpha)

    population = [random_individual(tasks, servers, rng) for _ in range(n)]
    if max_evals is not None and max_evals < n:
        population = population[:max_evals]
        n = len(population)
    fitnesses = [evaluate(ind) for ind in population]
    evals = len(population)

    idx = min(range(n), key=fitnesses.__getitem__)
    best = population[idx].copy()
    best_fit = fitnesses[idx]
    history = [best_fit]

    for _ in range(config.generations):
        if (max_evals is not None and evals >= max_evals) or (deadline is not None and time.perf_counter() >= deadline):
            break
        ranked = sorted(range(n), key=fitnesses.__getitem__)
        elitism = min(config.elitism, n)
        elite = [population[i].copy() for i in ranked[:elitism]]
        elite_fitnesses = [fitnesses[i] for i in ranked[:elitism]]

        new_children = []
        new_fitnesses = []
        aborted = False

        while len(elite) + len(new_children) < n:
            if (max_evals is not None and evals >= max_evals) or (deadline is not None and time.perf_counter() >= deadline):
                aborted = True
                break
            p1 = tournament_selection(population, fitnesses, min(config.tournament_k, n), rng)
            p2 = tournament_selection(population, fitnesses, min(config.tournament_k, n), rng)

            if rng.random() < config.crossover_rate:
                child = crossover(p1, p2, rng)
            else:
                child = p1.copy()

            child = repair(child, tasks, servers, rng)
            child = mutate(child, tasks, servers, config.mutation_rate, rng)
            child_fit = evaluate(child)
            evals += 1

            new_children.append(child)
            new_fitnesses.append(child_fit)
            if child_fit < best_fit:
                best_fit = child_fit
                best = child.copy()

        # Apply local search ONLY to the best few children this generation.
        if not aborted and rate > 0 and steps > 0 and new_children:
            top_k = max(1, round(rate * len(new_children)))
            best_child_indices = sorted(range(len(new_children)), key=new_fitnesses.__getitem__)[:top_k]
            for c_idx in best_child_indices:
                if (max_evals is not None and evals >= max_evals) or (deadline is not None and time.perf_counter() >= deadline):
                    break
                remaining = (max_evals - evals + 1) if max_evals is not None else None
                improved_child, improved_fit, hc_evals = hill_climb(
                    new_children[c_idx],
                    tasks,
                    servers,
                    evaluate,
                    steps,
                    time_ref=time_ref,
                    cost_ref=cost_ref,
                    alpha=config.alpha,
                    max_evals=remaining,
                    rng=rng,
                    deadline=deadline,
                    return_stats=True,
                )
                # hill_climb counts 1 initial eval internally; avoid double-counting against child_fit.
                evals += max(0, hc_evals - 1)
                if improved_fit < new_fitnesses[c_idx]:
                    new_children[c_idx] = improved_child
                    new_fitnesses[c_idx] = improved_fit
                    if improved_fit < best_fit:
                        best_fit = improved_fit
                        best = improved_child.copy()

        if aborted:
            history.append(best_fit)
            break

        population = elite + new_children
        fitnesses = elite_fitnesses + new_fitnesses
        history.append(best_fit)

    return {
        "best_allocation": best,
        "best_fitness": best_fit,
        "history": history,
        "runtime": time.perf_counter() - start,
        "evaluations": evals,
    }
