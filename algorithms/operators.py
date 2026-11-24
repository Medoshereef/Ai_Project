"""GA operators. An individual is `list[int]`: allocation[i] = server index for task i (-1 = unallocated)."""
import random
from environment import get_feasible_servers
from environment.simulator import _resource_totals

def random_individual(tasks, servers, rng: random.Random) -> list[int]:
    return repair([-1] * len(tasks), tasks, servers, rng)



def tournament_selection(population, fitnesses, k, rng):
    winner = min(rng.sample(range(len(population)), k), key=fitnesses.__getitem__)
    return population[winner]


def crossover(parent_a, parent_b, rng):
    return [rng.choice(genes) for genes in zip(parent_a, parent_b)]


def mutate(individual, tasks, servers, rate, rng):
    child = list(individual)
    used_cpu, used_ram = _resource_totals(tasks, servers, child)
    for i, task in enumerate(tasks):
        if rng.random() >= rate:
            continue
        if child[i] != -1:                        # release the current reservation first
            used_cpu[child[i]] -= task.cpu_required
            used_ram[child[i]] -= task.ram_required
        feasible = get_feasible_servers(task, servers, used_cpu, used_ram)
        options = [s for s in feasible if s != child[i]] or feasible
        child[i] = rng.choice(options) if options else -1
        if child[i] != -1:
            used_cpu[child[i]] += task.cpu_required
            used_ram[child[i]] += task.ram_required
    return child


def repair(individual, tasks, servers, rng):
    child = [-1] * len(tasks)
    used_cpu, used_ram = [0] * len(servers), [0.0] * len(servers)
    order = rng.sample(range(len(tasks)), len(tasks))
    for keep_genes in (True, False):
        for i in order:
            if child[i] != -1 or (keep_genes and individual[i] == -1):
                continue
            feasible = get_feasible_servers(tasks[i], servers, used_cpu, used_ram)
            if keep_genes:
                feasible = [s for s in feasible if s == individual[i]]
            if feasible:
                child[i] = rng.choice(feasible)
                used_cpu[child[i]] += tasks[i].cpu_required
                used_ram[child[i]] += tasks[i].ram_required
    return child
