"""Genetic Algorithm for cloud resource allocation."""
from dataclasses import dataclass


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


def run_ga(tasks, servers, config: GAConfig, time_ref: float, cost_ref: float) -> dict:
    """TODO. Return {'best_allocation', 'best_fitness', 'history': [best fitness per generation], 'runtime'}."""
    raise NotImplementedError
