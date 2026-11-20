"""GA operators. An individual is `list[int]`: allocation[i] = server index for task i (-1 = unallocated)."""
import random


def random_individual(tasks, servers, rng: random.Random) -> list[int]:
    """TODO: build a random *feasible* allocation (use get_feasible_servers with running used_cpu/used_ram)."""
    raise NotImplementedError


def tournament_selection(population, fitnesses, k, rng):
    """TODO"""
    raise NotImplementedError


def crossover(parent_a, parent_b, rng):
    """TODO: one-point / uniform crossover, then repair if infeasible."""
    raise NotImplementedError


def mutate(individual, tasks, servers, rate, rng):
    """TODO: reassign a task to another feasible server."""
    raise NotImplementedError


def repair(individual, tasks, servers):
    """TODO: fix capacity violations (move tasks to feasible servers)."""
    raise NotImplementedError
