"""Desktop interface for comparing cloud allocation baselines, GA, and MA."""

from __future__ import annotations

import csv
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from algorithms.ga import GAConfig, run_ga
from algorithms.ma import MAConfig, run_ma
from baselines.heuristics import run_all_baselines
from environment import generate_tasks, get_servers, simulate


class AllocationApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Cloud Resource Allocation | GA and Memetic Algorithm")
        self.root.geometry("1280x820")
        self.root.minsize(1050, 700)
        self.root.configure(bg="#f3f6fa")

        self.events: queue.Queue = queue.Queue()
        self.run_button: ttk.Button | None = None
        self.progress: ttk.Progressbar | None = None
        self.status = tk.StringVar(value="Ready. Configure a workload, then compare GA and MA.")
        self.selected_algorithm = tk.StringVar(value="MA")
        self.inputs: dict[str, tk.StringVar] = {}
        self.results: dict[str, dict] = {}
        self.tasks = []
        self.servers = []
        self.performance_rows: list[dict] = []
        self._build_ui()
        self.root.after(100, self._poll_events)

    def _build_ui(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TFrame", background="#f3f6fa")
        style.configure("Panel.TFrame", background="#ffffff")
        style.configure("Title.TLabel", background="#f3f6fa", foreground="#183153", font=("Segoe UI", 19, "bold"))
        style.configure("Sub.TLabel", background="#f3f6fa", foreground="#52647a", font=("Segoe UI", 10))
        style.configure("PanelTitle.TLabel", background="#ffffff", foreground="#183153", font=("Segoe UI", 12, "bold"))
        style.configure("TLabel", background="#ffffff", foreground="#34445a", font=("Segoe UI", 9))
        style.configure("TButton", font=("Segoe UI", 9, "bold"), padding=(10, 7))
        style.configure("Treeview", rowheight=27, font=("Segoe UI", 9), background="#ffffff", fieldbackground="#ffffff")
        style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"), background="#e7eef7", foreground="#183153")
        style.map("Treeview", background=[("selected", "#dcecff")], foreground=[("selected", "#183153")])

        header = ttk.Frame(self.root, padding=(22, 18, 22, 12))
        header.pack(fill="x")
        ttk.Label(header, text="Cloud Resource Allocation", style="Title.TLabel").pack(anchor="w")
        ttk.Label(header, text="Compare cost and response-time tradeoffs using a Genetic Algorithm and a Memetic Algorithm.", style="Sub.TLabel").pack(anchor="w", pady=(3, 0))

        body = ttk.Frame(self.root, padding=(18, 0, 18, 14))
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=0, minsize=280)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        controls = ttk.Frame(body, style="Panel.TFrame", padding=16)
        controls.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        controls.columnconfigure(1, weight=1)
        ttk.Label(controls, text="Experiment inputs", style="PanelTitle.TLabel").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 12))

        fields = [
            ("Task count", "tasks", "100"),
            ("Random seed", "seed", "0"),
            ("Time weight α", "alpha", "0.5"),
            ("Population size", "population", "40"),
            ("Max generations", "generations", "10000"),
            ("Fitness evaluations", "evaluations", "3000"),
            ("Crossover rate", "crossover", "0.8"),
            ("Mutation rate", "mutation", "0.02"),
            ("MA local search rate", "local_rate", "0.1"),
            ("MA local search steps", "local_steps", "3"),
        ]
        for row, (label, key, value) in enumerate(fields, start=1):
            self.inputs[key] = tk.StringVar(value=value)
            ttk.Label(controls, text=label).grid(row=row, column=0, sticky="w", pady=4, padx=(0, 8))
            ttk.Entry(controls, textvariable=self.inputs[key], width=13).grid(row=row, column=1, sticky="ew", pady=4)

        ttk.Label(controls, text="α = 0 emphasizes cost; α = 1 emphasizes makespan.", wraplength=245).grid(row=11, column=0, columnspan=2, sticky="w", pady=(8, 12))
        self.run_button = ttk.Button(controls, text="Run GA and MA comparison", command=self._start_run)
        self.run_button.grid(row=12, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        self.progress = ttk.Progressbar(controls, mode="indeterminate", length=220)
        self.progress.grid(row=13, column=0, columnspan=2, sticky="ew", pady=(0, 10))
        ttk.Button(controls, text="Export comparison as CSV", command=self._export_csv).grid(row=14, column=0, columnspan=2, sticky="ew")
        ttk.Label(controls, text="Task generation and server capacities are documented in the project report.", wraplength=245).grid(row=15, column=0, columnspan=2, sticky="w", pady=(16, 0))

        outputs = ttk.Frame(body, style="Panel.TFrame", padding=14)
        outputs.grid(row=0, column=1, sticky="nsew")
        outputs.columnconfigure(0, weight=1)
        outputs.rowconfigure(1, weight=1)
        ttk.Label(outputs, text="Results", style="PanelTitle.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 8))

        self.notebook = ttk.Notebook(outputs)
        self.notebook.grid(row=1, column=0, sticky="nsew")
        self._build_performance_tab()
        self._build_convergence_tab()
        self._build_allocation_tab()

        footer = ttk.Frame(self.root, padding=(22, 0, 22, 12))
        footer.pack(fill="x")
        ttk.Label(footer, textvariable=self.status, background="#f3f6fa", foreground="#52647a").pack(anchor="w")

    def _build_performance_tab(self):
        tab = ttk.Frame(self.notebook, padding=10)
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(0, weight=1)
        self.notebook.add(tab, text="Performance")
        columns = ("algorithm", "fitness", "makespan", "cost", "cpu", "ram", "runtime", "evaluations", "unallocated")
        labels = {
            "algorithm": "Algorithm", "fitness": "Fitness ↓", "makespan": "Makespan ↓",
            "cost": "Total cost ↓", "cpu": "CPU use", "ram": "RAM use",
            "runtime": "Runtime (s)", "evaluations": "Evaluations", "unallocated": "Unallocated",
        }
        widths = {"algorithm": 104, "fitness": 90, "makespan": 110, "cost": 100, "cpu": 82, "ram": 82, "runtime": 100, "evaluations": 98, "unallocated": 96}
        self.table = ttk.Treeview(tab, columns=columns, show="headings", height=11)
        for key in columns:
            self.table.heading(key, text=labels[key])
            self.table.column(key, width=widths[key], anchor="center", stretch=True)
        self.table.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(tab, orient="vertical", command=self.table.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.table.configure(yscrollcommand=scroll.set)

    def _build_convergence_tab(self):
        tab = ttk.Frame(self.notebook, padding=8)
        tab.rowconfigure(0, weight=1)
        tab.columnconfigure(0, weight=1)
        self.notebook.add(tab, text="Convergence")
        self.figure = Figure(figsize=(8, 4.8), dpi=100, facecolor="white")
        self.axes = self.figure.add_subplot(111)
        self.axes.set_title("Run a comparison to see best fitness by generation")
        self.axes.set_xlabel("Generation")
        self.axes.set_ylabel("Best fitness (lower is better)")
        self.axes.grid(alpha=0.25)
        self.canvas = FigureCanvasTkAgg(self.figure, master=tab)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")

    def _build_allocation_tab(self):
        tab = ttk.Frame(self.notebook, padding=10)
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(1, weight=1)
        self.notebook.add(tab, text="Allocation")
        top = ttk.Frame(tab)
        top.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        ttk.Label(top, text="Show assignment for").pack(side="left", padx=(0, 8))
        self.algorithm_picker = ttk.Combobox(top, textvariable=self.selected_algorithm, state="readonly", values=("MA", "GA", "Min time", "Min cost"), width=14)
        self.algorithm_picker.pack(side="left")
        self.algorithm_picker.bind("<<ComboboxSelected>>", lambda _event: self._show_allocation())
        self.allocation_text = tk.Text(tab, wrap="none", font=("Consolas", 9), background="#fbfcfe", foreground="#26364b", relief="flat", padx=9, pady=8)
        self.allocation_text.grid(row=1, column=0, sticky="nsew")
        self.allocation_text.insert("1.0", "Run a comparison to display task-to-server assignments.")
        self.allocation_text.configure(state="disabled")
        yscroll = ttk.Scrollbar(tab, orient="vertical", command=self.allocation_text.yview)
        yscroll.grid(row=1, column=1, sticky="ns")
        self.allocation_text.configure(yscrollcommand=yscroll.set)

    def _read_inputs(self):
        def integer(key, label, minimum, maximum):
            try:
                value = int(self.inputs[key].get())
            except ValueError as exc:
                raise ValueError(f"{label} must be a whole number.") from exc
            if not minimum <= value <= maximum:
                raise ValueError(f"{label} must be between {minimum} and {maximum}.")
            return value

        def number(key, label, minimum, maximum):
            try:
                value = float(self.inputs[key].get())
            except ValueError as exc:
                raise ValueError(f"{label} must be a number.") from exc
            if not minimum <= value <= maximum:
                raise ValueError(f"{label} must be between {minimum} and {maximum}.")
            return value

        return {
            "tasks": integer("tasks", "Task count", 1, 1000),
            "seed": integer("seed", "Random seed", -2**31, 2**31 - 1),
            "alpha": number("alpha", "Time weight α", 0.0, 1.0),
            "population": integer("population", "Population size", 2, 300),
            "generations": integer("generations", "Max generations", 1, 100000),
            "evaluations": integer("evaluations", "Fitness evaluations", 2, 100000),
            "crossover": number("crossover", "Crossover rate", 0.0, 1.0),
            "mutation": number("mutation", "Mutation rate", 0.0, 1.0),
            "local_rate": number("local_rate", "MA local search rate", 0.0, 1.0),
            "local_steps": integer("local_steps", "MA local search steps", 0, 100),
        }

    def _start_run(self):
        try:
            settings = self._read_inputs()
        except ValueError as exc:
            messagebox.showerror("Check the inputs", str(exc), parent=self.root)
            return
        self.run_button.configure(state="disabled")
        self.progress.start(12)
        self.status.set("Preparing the workload and running the optimizers…")
        threading.Thread(target=self._run_comparison, args=(settings,), daemon=True).start()

    def _run_comparison(self, settings):
        try:
            tasks = generate_tasks(settings["tasks"], seed=settings["seed"])
            servers = get_servers()
            baselines = run_all_baselines(tasks, servers)
            time_ref = max(simulate(tasks, servers, baselines["min_time"]["best_allocation"])["makespan"], 1e-9)
            cost_ref = max(simulate(tasks, servers, baselines["min_cost"]["best_allocation"])["total_cost"], 1e-9)

            shared = {
                "population_size": settings["population"],
                "generations": settings["generations"],
                "crossover_rate": settings["crossover"],
                "mutation_rate": settings["mutation"],
                "alpha": settings["alpha"],
                "seed": settings["seed"],
                "max_evaluations": settings["evaluations"],
            }
            results = {
                "min_cost": baselines["min_cost"],
                "min_time": baselines["min_time"],
                "GA": run_ga(tasks, servers, GAConfig(**shared), time_ref, cost_ref),
                "MA": run_ma(
                    tasks, servers,
                    MAConfig(**shared, local_search_rate=settings["local_rate"], local_search_steps=settings["local_steps"]),
                    time_ref, cost_ref,
                ),
            }
            rows = []
            for name, result in results.items():
                sim = simulate(tasks, servers, result["best_allocation"])
                schedule = sim["schedule"]
                rows.append({
                    "algorithm": name,
                    "fitness": result["best_fitness"],
                    "makespan": sim["makespan"],
                    "total_cost": sim["total_cost"],
                    "cpu_utilization": sim["cpu_utilization"],
                    "ram_utilization": sim["ram_utilization"],
                    "runtime": result["runtime"],
                    "evaluations": result.get("evaluations", 1),
                    "unallocated": sim["unallocated"],
                    "avg_completion_time": sum(s["finish_time"] for s in schedule) / len(schedule) if schedule else 0.0,
                    "avg_waiting_time": sum(s["waiting_time"] for s in schedule) / len(schedule) if schedule else 0.0,
                })
            self.events.put(("done", settings, tasks, servers, results, rows))
        except Exception as exc:
            self.events.put(("error", str(exc)))

    def _poll_events(self):
        try:
            while True:
                event = self.events.get_nowait()
                if event[0] == "error":
                    self.status.set("The run stopped because an error occurred.")
                    messagebox.showerror("Run failed", event[1], parent=self.root)
                else:
                    _, settings, self.tasks, self.servers, self.results, self.performance_rows = event
                    self._render_results(settings)
                    self.status.set(f"Completed for {settings['tasks']} tasks (seed {settings['seed']}, α={settings['alpha']}).")
                self.run_button.configure(state="normal")
                self.progress.stop()
        except queue.Empty:
            pass
        self.root.after(100, self._poll_events)

    def _render_results(self, settings):
        for item in self.table.get_children():
            self.table.delete(item)
        display_names = {"min_cost": "Min cost", "min_time": "Min time", "GA": "GA", "MA": "MA"}
        for row in self.performance_rows:
            self.table.insert("", "end", values=(
                display_names[row["algorithm"]], f"{row['fitness']:.4f}", f"{row['makespan']:.2f}",
                f"{row['total_cost']:.2f}", f"{row['cpu_utilization']:.1f}%", f"{row['ram_utilization']:.1f}%",
                f"{row['runtime']:.3f}", row["evaluations"], row["unallocated"],
            ))

        self.axes.clear()
        for name, color in (("GA", "#2369aa"), ("MA", "#d0584c")):
            history = self.results[name]["history"]
            self.axes.plot(range(len(history)), history, label=name, color=color, linewidth=2)
        self.axes.set_title(f"Best fitness across generations · α={settings['alpha']}")
        self.axes.set_xlabel("Generation")
        self.axes.set_ylabel("Best fitness (lower is better)")
        self.axes.grid(alpha=0.25)
        self.axes.legend(frameon=False)
        self.figure.tight_layout()
        self.canvas.draw_idle()
        self._show_allocation()

    def _show_allocation(self):
        name = {"Min time": "min_time", "Min cost": "min_cost"}.get(self.selected_algorithm.get(), self.selected_algorithm.get())
        if name not in self.results:
            return
        allocation = self.results[name]["best_allocation"]
        lines = [f"{self.selected_algorithm.get()} allocation · {len(allocation)} tasks", "Task ID    Server ID    CPU    RAM    Workload", "─" * 54]
        for task, server_index in zip(self.tasks, allocation):
            server_id = "Unallocated" if server_index == -1 else str(self.servers[server_index].server_id)
            lines.append(f"{task.task_id:<10} {server_id:<12} {task.cpu_required:<6} {task.ram_required:<6g} {task.workload:g}")
        self.allocation_text.configure(state="normal")
        self.allocation_text.delete("1.0", "end")
        self.allocation_text.insert("1.0", "\n".join(lines))
        self.allocation_text.configure(state="disabled")

    def _export_csv(self):
        if not self.performance_rows:
            messagebox.showinfo("No results yet", "Run a comparison before exporting.", parent=self.root)
            return
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="Export comparison results",
            defaultextension=".csv",
            filetypes=(("CSV files", "*.csv"), ("All files", "*.*")),
            initialfile="cloud_allocation_comparison.csv",
        )
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(self.performance_rows[0]))
            writer.writeheader()
            writer.writerows(self.performance_rows)
        self.status.set(f"Saved comparison metrics to {path}")


def main():
    root = tk.Tk()
    AllocationApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
