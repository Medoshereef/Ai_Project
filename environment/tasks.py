from dataclasses import dataclass
import random


@dataclass(frozen=True)
class Task:
    task_id: int
    cpu_required: int
    ram_required: float
    workload: float

    def __post_init__(self):
        if self.cpu_required <= 0:
            raise ValueError("cpu_required must be positive.")

        if self.ram_required <= 0:
            raise ValueError("ram_required must be positive.")

        if self.workload <= 0:
            raise ValueError("workload must be positive.")



def generate_tasks(n: int, seed=None) -> list[Task]:
    if n < 0:
        raise ValueError("Number of tasks cannot be negative")

    rng = random.Random(seed)
    tasks = []

    for i in range(n):
        task = Task(
            task_id=i,
            cpu_required=rng.choice([1, 2, 4, 8]),
            ram_required=rng.choice([1, 2, 4, 8, 16]),
            workload=rng.randint(500, 20000)
        )

        tasks.append(task)

    return tasks
