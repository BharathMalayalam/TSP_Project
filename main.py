"""
Main Runner — TSP + ML Project
================================
Run this file to execute the full project pipeline:
  Part 1: TSP — Hill Climbing vs Simulated Annealing
  Part 2: Scalability analysis across city counts
  Part 3: ML — Hyperparameter optimization comparison
  Part 4: ML — SA Feature Selection
  Part 5: All visualizations saved to results/

Usage:
    python main.py
    python main.py --tsp-only
    python main.py --ml-only
    python main.py --cities 30 --iters 8000
"""

import sys
import os
import argparse
import numpy as np
import random

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from tsp_solver import (
    generate_cities, hill_climbing, simulated_annealing,
    random_restart_hc, tour_distance
)
from ml_integration import run_ml_pipeline
from visualizations import (
    plot_tsp_comparison, plot_temperature_schedule,
    plot_scalability, plot_hyperparam_convergence,
    plot_feature_selection, plot_final_comparison
)


def banner(text):
    print("\n" + "=" * 60)
    print(f"  {text}")
    print("=" * 60)


def run_tsp_analysis(n_cities=20, max_iter=5000, seed=42):
    banner("PART 1: TSP — Hill Climbing vs Simulated Annealing")

    cities = generate_cities(n=n_cities, seed=seed)
    print(f"  Cities: {n_cities} | Iterations: {max_iter} | Seed: {seed}")

    print("\n  Running Hill Climbing...")
    hc = hill_climbing(cities, max_iter=max_iter, seed=seed)
    print(f"  HC → best dist: {hc.best_distance:.2f} | time: {hc.elapsed_time:.2f}s | improvement: {hc.improvement_pct:.1f}%")

    print("\n  Running Simulated Annealing...")
    sa = simulated_annealing(cities, max_iter=max_iter, seed=seed)
    print(f"  SA → best dist: {sa.best_distance:.2f} | time: {sa.elapsed_time:.2f}s | improvement: {sa.improvement_pct:.1f}%")

    winner = "SA" if sa.best_distance < hc.best_distance else "HC"
    gap = abs(hc.best_distance - sa.best_distance)
    print(f"\n  Winner: {winner}  |  Gap: {gap:.2f}  ({gap/hc.best_distance*100:.1f}%)")

    print("\n  Generating TSP tour plots...")
    plot_tsp_comparison(cities, hc, sa)
    plot_temperature_schedule(max_iter=max_iter)

    return cities, hc, sa


def run_scalability(seed=42):
    banner("PART 2: Scalability — HC vs SA Across Problem Sizes")

    city_counts = [8, 12, 16, 20, 25, 30]
    hc_dists, sa_dists = [], []

    for n in city_counts:
        cities = generate_cities(n=n, seed=seed)
        hc = hill_climbing(cities, max_iter=3000, seed=seed)
        sa = simulated_annealing(cities, max_iter=3000, seed=seed)
        hc_dists.append(hc.best_distance)
        sa_dists.append(sa.best_distance)
        gap_pct = (hc.best_distance - sa.best_distance) / hc.best_distance * 100
        print(f"  N={n:2d} | HC: {hc.best_distance:.1f}  SA: {sa.best_distance:.1f}  SA better by {gap_pct:.1f}%")

    plot_scalability(city_counts, hc_dists, sa_dists)


def run_ml_analysis():
    banner("PART 3 & 4: ML — Hyperparameter & Feature Optimization")
    results = run_ml_pipeline(verbose=True)

    print("\n  Generating ML plots...")
    plot_hyperparam_convergence(results["hc_hyper"], results["sa_hyper"])

    from sklearn.datasets import load_breast_cancer
    data = load_breast_cancer()
    plot_feature_selection(results["sa_feat"], list(data.feature_names), {})
    plot_final_comparison(results["test_scores"])

    return results


def main():
    parser = argparse.ArgumentParser(description="TSP + ML Project Runner")
    parser.add_argument("--tsp-only", action="store_true")
    parser.add_argument("--ml-only",  action="store_true")
    parser.add_argument("--cities",   type=int, default=20)
    parser.add_argument("--iters",    type=int, default=5000)
    parser.add_argument("--seed",     type=int, default=42)
    args = parser.parse_args()

    print("\n" + "█" * 60)
    print("  TSP LOCAL SEARCH + ML INTEGRATION PROJECT")
    print("  Hill Climbing vs Simulated Annealing in Python")
    print("█" * 60)

    if not args.ml_only:
        run_tsp_analysis(n_cities=args.cities, max_iter=args.iters, seed=args.seed)
        run_scalability(seed=args.seed)

    if not args.tsp_only:
        run_ml_analysis()

    banner("ALL DONE — Check results/ folder for plots")
    print("  results/tsp_comparison.png      — Tour maps + convergence")
    print("  results/sa_temperature.png      — Cooling schedule")
    print("  results/tsp_scalability.png     — Performance vs city count")
    print("  results/hyperparam_convergence.png — ML hyperopt comparison")
    print("  results/feature_selection.png   — Feature selection results")
    print("  results/final_comparison.png    — Test accuracy bar chart\n")


if __name__ == "__main__":
    main()
