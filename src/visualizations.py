"""
Visualization Module
====================
Generates all plots for TSP and ML comparisons.
Saves to results/ directory.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import os

COLORS = {
    "hc":     "#3B8BD4",
    "sa":     "#E85D24",
    "hc_rr":  "#1D9E75",
    "baseline": "#888780",
}

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def save(fig, name):
    path = os.path.join(RESULTS_DIR, name)
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")
    print(f"  Saved: {path}")
    plt.close(fig)


# ── TSP Visualizations ────────────────────────────────────────────────────────

def plot_tsp_comparison(cities, hc_result, sa_result):
    """Side-by-side tour maps + convergence chart."""
    fig = plt.figure(figsize=(15, 5))
    gs = GridSpec(1, 3, figure=fig, wspace=0.35)

    def draw_tour(ax, tour, dist, color, label):
        ax.set_facecolor("#F8F8F6")
        n = len(tour)
        xs = [cities[tour[i]][0] for i in range(n)] + [cities[tour[0]][0]]
        ys = [cities[tour[i]][1] for i in range(n)] + [cities[tour[0]][1]]
        ax.plot(xs, ys, '-', color=color, linewidth=1.6, alpha=0.75)
        ax.scatter(cities[:, 0], cities[:, 1], c=color, s=55, zorder=5, edgecolors='white', linewidths=0.8)
        ax.scatter(cities[tour[0]][0], cities[tour[0]][1], c='black', s=90, zorder=6, marker='*')
        ax.set_title(f"{label}\nDistance: {dist:.1f}", fontsize=12, fontweight='bold', color=color)
        ax.set_xlim(-5, 105); ax.set_ylim(-5, 105)
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color('#CCCCCC')

    ax1 = fig.add_subplot(gs[0])
    draw_tour(ax1, hc_result.best_tour, hc_result.best_distance, COLORS["hc"], "Hill Climbing")

    ax2 = fig.add_subplot(gs[1])
    draw_tour(ax2, sa_result.best_tour, sa_result.best_distance, COLORS["sa"], "Simulated Annealing")

    # Convergence
    ax3 = fig.add_subplot(gs[2])
    ax3.set_facecolor("#F8F8F6")
    ax3.plot(hc_result.history, color=COLORS["hc"], linewidth=1.5, alpha=0.85, label=f"HC  (final: {hc_result.best_distance:.1f})")
    ax3.plot(sa_result.history, color=COLORS["sa"], linewidth=1.5, alpha=0.85, label=f"SA  (final: {sa_result.best_distance:.1f})")
    ax3.set_xlabel("Iteration", fontsize=10)
    ax3.set_ylabel("Tour Distance", fontsize=10)
    ax3.set_title("Convergence", fontsize=12, fontweight='bold')
    ax3.legend(fontsize=9)
    ax3.spines['top'].set_visible(False); ax3.spines['right'].set_visible(False)
    ax3.grid(True, alpha=0.3, linestyle='--')

    fig.suptitle("TSP: Hill Climbing vs Simulated Annealing", fontsize=14, fontweight='bold', y=1.02)
    save(fig, "tsp_comparison.png")


def plot_temperature_schedule(max_iter=5000, T_start=500, T_end=0.1, cooling=0.995):
    """Show how SA temperature and acceptance probability evolve."""
    import math
    iters = range(max_iter)
    T = [max(T_start * (cooling ** i), T_end) for i in iters]
    acceptance_small = [math.exp(-10 / max(t, 1e-10)) for t in T]
    acceptance_large = [math.exp(-100 / max(t, 1e-10)) for t in T]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(iters, T, color=COLORS["sa"], linewidth=2)
    ax1.set_xlabel("Iteration"); ax1.set_ylabel("Temperature")
    ax1.set_title("Cooling Schedule", fontweight='bold')
    ax1.fill_between(iters, T, alpha=0.15, color=COLORS["sa"])
    ax1.spines['top'].set_visible(False); ax1.spines['right'].set_visible(False)

    ax2.plot(iters, acceptance_small, color=COLORS["hc"], linewidth=2, label="ΔCost = 10 (small worsening)")
    ax2.plot(iters, acceptance_large, color=COLORS["sa"], linewidth=2, label="ΔCost = 100 (large worsening)")
    ax2.set_xlabel("Iteration"); ax2.set_ylabel("P(accept worse move)")
    ax2.set_title("Acceptance Probability", fontweight='bold')
    ax2.legend(fontsize=9); ax2.set_ylim(0, 1)
    ax2.spines['top'].set_visible(False); ax2.spines['right'].set_visible(False)
    ax2.grid(True, alpha=0.3, linestyle='--')

    fig.suptitle("Simulated Annealing: Temperature & Acceptance Dynamics", fontweight='bold')
    plt.tight_layout()
    save(fig, "sa_temperature.png")


def plot_scalability(cities_counts, hc_dists, sa_dists):
    """Show how HC vs SA perform across different problem sizes."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(cities_counts, hc_dists, 'o-', color=COLORS["hc"], linewidth=2, label="Hill Climbing")
    ax1.plot(cities_counts, sa_dists, 's-', color=COLORS["sa"], linewidth=2, label="Simulated Annealing")
    ax1.set_xlabel("Number of Cities"); ax1.set_ylabel("Best Tour Distance")
    ax1.set_title("Solution Quality vs Problem Size", fontweight='bold')
    ax1.legend(); ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.spines['top'].set_visible(False); ax1.spines['right'].set_visible(False)

    gaps = [(h - s) / h * 100 for h, s in zip(hc_dists, sa_dists)]
    bars = ax2.bar(cities_counts, gaps, color=COLORS["sa"], alpha=0.8, edgecolor='white')
    ax2.set_xlabel("Number of Cities"); ax2.set_ylabel("SA improvement over HC (%)")
    ax2.set_title("SA Advantage Grows with Problem Size", fontweight='bold')
    ax2.spines['top'].set_visible(False); ax2.spines['right'].set_visible(False)
    for bar, gap in zip(bars, gaps):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2, f"{gap:.1f}%",
                 ha='center', va='bottom', fontsize=9, fontweight='bold')

    plt.tight_layout()
    save(fig, "tsp_scalability.png")


# ── ML Visualizations ─────────────────────────────────────────────────────────

def plot_hyperparam_convergence(hc_result, sa_result):
    """Show hyperparameter optimization convergence curves."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    ax1 = axes[0]
    ax1.plot(hc_result.history_scores, color=COLORS["hc"], linewidth=2, label=f"HC (best: {hc_result.best_score:.4f})")
    ax1.plot(sa_result.history_scores, color=COLORS["sa"], linewidth=2, label=f"SA (best: {sa_result.best_score:.4f})")
    ax1.set_xlabel("Iteration"); ax1.set_ylabel("Cross-Val Accuracy")
    ax1.set_title("Hyperparameter Search Convergence", fontweight='bold')
    ax1.legend(); ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.spines['top'].set_visible(False); ax1.spines['right'].set_visible(False)
    ax1.set_ylim(0.8, 1.0)

    ax2 = axes[1]
    if sa_result.history_temps:
        color_sa = COLORS["sa"]
        ax2.plot(sa_result.history_temps, color=color_sa, linewidth=2)
        ax2.set_xlabel("Iteration"); ax2.set_ylabel("Temperature")
        ax2.set_title("SA Temperature Schedule (Hyperopt)", fontweight='bold')
        ax2.set_yscale('log')
        ax2.spines['top'].set_visible(False); ax2.spines['right'].set_visible(False)
        ax2.fill_between(range(len(sa_result.history_temps)), sa_result.history_temps, alpha=0.15, color=color_sa)
        ax2.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    save(fig, "hyperparam_convergence.png")


def plot_feature_selection(sa_feat_result, feature_names, all_scores):
    """Visualize selected features and their importance."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Feature selection mask
    ax1 = axes[0]
    n = len(feature_names)
    mask = [1 if i in sa_feat_result.selected_features else 0 for i in range(n)]
    colors_bar = [COLORS["sa"] if m else "#D3D1C7" for m in mask]
    short_names = [name[:18] for name in feature_names]
    bars = ax1.barh(range(n), mask, color=colors_bar, edgecolor='white')
    ax1.set_yticks(range(n)); ax1.set_yticklabels(short_names, fontsize=7)
    ax1.set_xlabel("Selected (1) / Excluded (0)")
    ax1.set_title(f"SA Feature Selection\n{sa_feat_result.n_features_selected}/{n} features kept", fontweight='bold')
    ax1.spines['top'].set_visible(False); ax1.spines['right'].set_visible(False)
    selected_patch = mpatches.Patch(color=COLORS["sa"], label='Selected')
    excluded_patch = mpatches.Patch(color="#D3D1C7", label='Excluded')
    ax1.legend(handles=[selected_patch, excluded_patch], fontsize=9)

    # Score history
    ax2 = axes[1]
    ax2.plot(sa_feat_result.history_scores, color=COLORS["sa"], linewidth=2)
    ax2.set_xlabel("Iteration"); ax2.set_ylabel("CV Accuracy (penalised)")
    ax2.set_title("Feature Selection Convergence", fontweight='bold')
    ax2.fill_between(range(len(sa_feat_result.history_scores)), sa_feat_result.history_scores, alpha=0.15, color=COLORS["sa"])
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.spines['top'].set_visible(False); ax2.spines['right'].set_visible(False)

    plt.tight_layout()
    save(fig, "feature_selection.png")


def plot_final_comparison(test_scores):
    """Bar chart of final test accuracy for all methods."""
    fig, ax = plt.subplots(figsize=(9, 4))
    names = list(test_scores.keys())
    scores = [test_scores[n] for n in names]
    bar_colors = [COLORS["hc"], COLORS["sa"], COLORS["hc_rr"], COLORS["baseline"]][:len(names)]

    bars = ax.bar(range(len(names)), [s * 100 for s in scores], color=bar_colors, edgecolor='white', width=0.6)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n.replace(" ", "\n") for n in names], fontsize=9)
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("Final Model Comparison — Test Set", fontweight='bold')
    ax.set_ylim(85, 100)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')

    for bar, score in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f"{score*100:.1f}%", ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.tight_layout()
    save(fig, "final_comparison.png")
