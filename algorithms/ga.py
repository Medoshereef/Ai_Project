import random
import time
from dataclasses import dataclass
from math import isfinite

from .operators import (
    CROSSOVER_METHODS,
    MUTATION_METHODS,
    SELECTION_METHODS,
    SURVIVOR_METHODS,
    crossover,
    mutate,
    random_individual,
    repair,
    select_parent,
)
from environment import fitness


@dataclass
class GAConfig:
    population_size: int = 40
    generations: int = 120
    crossover_rate: float = 0.8
    mutation_rate: float = 0.05
    tournament_k: int = 3
    elitism: int = 2
    alpha: float = 0.5
    seed: int | None = None
    max_evaluations: int | None = None
    max_runtime: float | None = None
    selection_method: str = "tournament"
    crossover_method: str = "uniform"
    mutation_method: str = "random"
    survivor_method: str = "generational"


def validate_config(config: GAConfig) -> None:
    """Reject invalid settings before starting an optimization run."""
    integer_fields = {
        "population_size": config.population_size,
        "generations": config.generations,
        "tournament_k": config.tournament_k,
        "elitism": config.elitism,
    }
    for name, value in integer_fields.items():
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer.")
    if config.population_size < 1 or config.generations < 0:
        raise ValueError("Population size must be positive and generations cannot be negative.")
    if config.tournament_k < 1:
        raise ValueError("Tournament size must be positive.")
    if not 0 <= config.elitism <= config.population_size:
        raise ValueError("Elitism must be between zero and the population size.")
    for name in ("crossover_rate", "mutation_rate", "alpha"):
        value = getattr(config, name)
        if not isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be between zero and one.")
    if config.max_evaluations is not None:
        if isinstance(config.max_evaluations, bool) or not isinstance(config.max_evaluations, int) or config.max_evaluations < 1:
            raise ValueError("max_evaluations must be a positive integer when provided.")
    if config.max_runtime is not None and (not isfinite(config.max_runtime) or config.max_runtime <= 0):
        raise ValueError("max_runtime must be positive and finite when provided.")
    if config.selection_method not in SELECTION_METHODS:
        raise ValueError(f"Unknown selection method: {config.selection_method}")
    if config.crossover_method not in CROSSOVER_METHODS:
        raise ValueError(f"Unknown crossover method: {config.crossover_method}")
    if config.mutation_method not in MUTATION_METHODS:
        raise ValueError(f"Unknown mutation method: {config.mutation_method}")
    if config.survivor_method not in SURVIVOR_METHODS:
        raise ValueError(f"Unknown survivor method: {config.survivor_method}")


def _best(population, fitnesses):
    return min(zip(fitnesses, population), key=lambda pair: pair[0])


def run_ga(tasks, servers, config: GAConfig, time_ref: float, cost_ref: float) -> dict:
    validate_config(config)
    start = time.perf_counter()
    deadline = start + config.max_runtime if config.max_runtime is not None else None
    rng = random.Random(config.seed)
    max_evals = config.max_evaluations
    n = min(config.population_size, max_evals) if max_evals is not None else config.population_size

    population = [random_individual(tasks, servers, rng) for _ in range(n)]
    fitnesses = [fitness(tasks, servers, ind, time_ref, cost_ref, config.alpha) for ind in population]
    evals = len(population)
    best_fit, best = _best(population, fitnesses)
    best = best.copy()
    history = [best_fit]

    for _ in range(config.generations):
        if (max_evals is not None and evals >= max_evals) or (
            deadline is not None and time.perf_counter() >= deadline
        ):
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
        while len(children) < target_children:
            if (max_evals is not None and evals >= max_evals) or (
                deadline is not None and time.perf_counter() >= deadline
            ):
                break
            a = select_parent(population, fitnesses, config.selection_method, config.tournament_k, rng)
            b = select_parent(population, fitnesses, config.selection_method, config.tournament_k, rng)
            child = crossover(a, b, rng, config.crossover_method) if rng.random() < config.crossover_rate else list(a)
            child = repair(child, tasks, servers, rng)
            child = mutate(child, tasks, servers, config.mutation_rate, rng, config.mutation_method)
            child_fit = fitness(tasks, servers, child, time_ref, cost_ref, config.alpha)
            children.append(child)
            child_fitnesses.append(child_fit)
            evals += 1
            if child_fit < best_fit:
                best_fit, best = child_fit, child.copy()

        if len(children) < target_children:
            history.append(best_fit)
            break

        if generational:
            population = elites + children
            fitnesses = elite_fitnesses + child_fitnesses
        else:
            combined = list(zip(fitnesses, population)) + list(zip(child_fitnesses, children))
            combined.sort(key=lambda pair: pair[0])
            fitnesses = [fit for fit, _ in combined[:n]]
            population = [ind.copy() for _, ind in combined[:n]]

        gen_fit, gen_best = _best(population, fitnesses)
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
