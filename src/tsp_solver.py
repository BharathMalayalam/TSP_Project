"""
TSP Solver: Hill Climbing vs Simulated Annealing
=================================================
Core algorithms for Travelling Salesman Problem optimization.
"""

import numpy as np
import math
import random
import time
from dataclasses import dataclass, field
from typing import List, Tuple, Optional


@dataclass
class SolverResult:
    algorithm: str
    best_tour: List[int]
    best_distance: float
    history: List[float]
    elapsed_time: float
    iterations: int
    improvement_pct: float = 0.0


def generate_cities(n: int = 20, seed: int = 42) -> np.ndarray:
    """Generate random city coordinates."""
    rng = np.random.default_rng(seed)
    return rng.random((n, 2)) * 100


def tour_distance(tour: List[int], cities: np.ndarray) -> float:
    """Calculate total tour distance."""
    total = 0.0
    n = len(tour)
    for i in range(n):
        a = cities[tour[i]]
        b = cities[tour[(i + 1) % n]]
        total += np.linalg.norm(a - b)
    return total


def two_opt_swap(tour: List[int], i: int, j: int) -> List[int]:
    """Perform a 2-opt swap: reverse the segment between i and j."""
    return tour[:i] + tour[i:j+1][::-1] + tour[j+1:]


def nearest_neighbor_tour(cities: np.ndarray) -> List[int]:
    """Greedy nearest-neighbor initialization (better than random)."""
    n = len(cities)
    unvisited = set(range(1, n))
    tour = [0]
    current = 0
    while unvisited:
        nearest = min(unvisited, key=lambda c: np.linalg.norm(cities[current] - cities[c]))
        tour.append(nearest)
        unvisited.remove(nearest)
        current = nearest
    return tour


# ── Hill Climbing ─────────────────────────────────────────────────────────────

def hill_climbing(
    cities: np.ndarray,
    max_iter: int = 5000,
    init_method: str = "random",
    seed: int = None
) -> SolverResult:
    """
    Hill Climbing for TSP.
    Accepts a neighbor only if it strictly improves the solution.
    Can get stuck in local optima.
    """
    if seed is not None:
        random.seed(seed)

    n = len(cities)
    if init_method == "nearest_neighbor":
        tour = nearest_neighbor_tour(cities)
    else:
        tour = list(range(n))
        random.shuffle(tour)

    best_dist = tour_distance(tour, cities)
    initial_dist = best_dist
    history = [best_dist]
    start = time.time()

    for iteration in range(max_iter):
        # Pick two random indices for 2-opt swap
        i, j = sorted(random.sample(range(n), 2))
        new_tour = two_opt_swap(tour, i, j)
        new_dist = tour_distance(new_tour, cities)

        # Only accept improvement
        if new_dist < best_dist:
            tour = new_tour
            best_dist = new_dist

        history.append(best_dist)

    elapsed = time.time() - start
    improvement = (initial_dist - best_dist) / initial_dist * 100

    return SolverResult(
        algorithm="Hill Climbing",
        best_tour=tour,
        best_distance=best_dist,
        history=history,
        elapsed_time=elapsed,
        iterations=max_iter,
        improvement_pct=improvement
    )


# ── Simulated Annealing ───────────────────────────────────────────────────────

def simulated_annealing(
    cities: np.ndarray,
    T_start: float = 500.0,
    T_end: float = 0.1,
    cooling_rate: float = 0.995,
    max_iter: int = 5000,
    init_method: str = "random",
    seed: int = None
) -> SolverResult:
    """
    Simulated Annealing for TSP.
    Accepts worse solutions with probability exp(-delta/T), escaping local optima.
    Temperature decreases over time (cooling schedule).
    """
    if seed is not None:
        random.seed(seed)

    n = len(cities)
    if init_method == "nearest_neighbor":
        tour = nearest_neighbor_tour(cities)
    else:
        tour = list(range(n))
        random.shuffle(tour)

    best_tour = tour[:]
    current_dist = tour_distance(tour, cities)
    best_dist = current_dist
    initial_dist = best_dist
    T = T_start
    history = [best_dist]
    start = time.time()
    accepted_worse = 0

    for iteration in range(max_iter):
        i, j = sorted(random.sample(range(n), 2))
        new_tour = two_opt_swap(tour, i, j)
        new_dist = tour_distance(new_tour, cities)
        delta = new_dist - current_dist

        # Metropolis acceptance criterion
        if delta < 0 or random.random() < math.exp(-delta / max(T, 1e-10)):
            tour = new_tour
            current_dist = new_dist
            if delta > 0:
                accepted_worse += 1
            if current_dist < best_dist:
                best_tour = tour[:]
                best_dist = current_dist

        # Geometric cooling
        T = max(T * cooling_rate, T_end)
        history.append(best_dist)

    elapsed = time.time() - start
    improvement = (initial_dist - best_dist) / initial_dist * 100

    return SolverResult(
        algorithm="Simulated Annealing",
        best_tour=best_tour,
        best_distance=best_dist,
        history=history,
        elapsed_time=elapsed,
        iterations=max_iter,
        improvement_pct=improvement
    )


# ── Random Restart Hill Climbing (bonus) ─────────────────────────────────────

def random_restart_hc(
    cities: np.ndarray,
    n_restarts: int = 5,
    iter_per_restart: int = 1000
) -> SolverResult:
    """Hill Climbing with multiple random restarts to escape local optima."""
    best_result = None
    all_history = []

    for restart in range(n_restarts):
        result = hill_climbing(cities, max_iter=iter_per_restart, seed=restart * 17)
        all_history.extend(result.history)
        if best_result is None or result.best_distance < best_result.best_distance:
            best_result = result

    best_result.algorithm = f"HC (x{n_restarts} restarts)"
    best_result.history = all_history
    best_result.iterations = n_restarts * iter_per_restart
    return best_result
