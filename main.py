"""Entry point / quick demo."""
from environment import generate_tasks, get_servers

if __name__ == "__main__":
    tasks, servers = generate_tasks(10, seed=42), get_servers()
    print(f"{len(tasks)} tasks, {len(servers)} servers")
    # TODO: call baselines / run_ga / run_ma and print results
