from dataclasses import dataclass
import random


@dataclass(frozen=True)
class Server:
    server_id: int
    cpu_capacity: int
    ram_capacity: float
    processing_speed: float
    cost_per_second: float

    def __post_init__(self):
        if self.cpu_capacity <= 0:
            raise ValueError("cpu_capacity must be positive.")

        if self.ram_capacity <= 0:
            raise ValueError("ram_capacity must be positive.")

        if self.processing_speed <= 0:
            raise ValueError("processing_speed must be positive.")

        if self.cost_per_second < 0:
            raise ValueError("cost_per_second cannot be negative.")




def get_servers() -> list[Server]:
    servers = [
        Server(
            server_id=0,
            cpu_capacity=2,
            ram_capacity=4,
            processing_speed=500,
            cost_per_second=0.01
        ),
        Server(
            server_id=1,
            cpu_capacity=4,
            ram_capacity=8,
            processing_speed=1000,
            cost_per_second=0.025
        ),
        Server(
            server_id=2,
            cpu_capacity=8,
            ram_capacity=16,
            processing_speed=2000,
            cost_per_second=0.06
        ),
        Server(
            server_id=3,
            cpu_capacity=12,
            ram_capacity=24,
            processing_speed=3000,
            cost_per_second=0.10
        ),
        Server(
            server_id=4,
            cpu_capacity=16,
            ram_capacity=32,
            processing_speed=4000,
            cost_per_second=0.15
        )
    ]

    return servers
