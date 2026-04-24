# TSP Local Search + ML Integration
## Hill Climbing vs Simulated Annealing — Complete Python Project

---

## Project Overview

This project implements and compares two **local search algorithms** for the
Travelling Salesman Problem (TSP), then shows how the same ideas power
real **Machine Learning** tasks like hyperparameter tuning and feature selection.

```
tsp_project/
├── main.py                   ← Run everything from here
├── requirements.txt
├── src/
│   ├── tsp_solver.py         ← Core HC & SA algorithms for TSP
│   ├── ml_integration.py     ← SA/HC applied to ML (hyperopt, feature selection)
│   └── visualizations.py     ← All plot generation
└── results/                  ← Auto-generated plots saved here
```

---

## Setup Instructions

### Step 1 — Clone / copy the project folder

```
tsp_project/
```

### Step 2 — Install dependencies

```bash
pip install -r requirements.txt
```

Requirements: `numpy`, `matplotlib`, `scikit-learn`

### Step 3 — Run the full project

```bash
python main.py
```

### Or run specific parts:

```bash
# TSP only (fast, ~5 seconds)
python main.py --tsp-only

# ML only (slower, ~60–90 seconds due to cross-validation)
python main.py --ml-only

# Custom city count and iterations
python main.py --cities 30 --iters 8000

# Different random seed
python main.py --seed 7
```

---

## What Each Module Does

### `src/tsp_solver.py`

| Function | Description |
|---|---|
| `generate_cities(n, seed)` | Random city coordinates |
| `tour_distance(tour, cities)` | Total route length |
| `two_opt_swap(tour, i, j)` | Reverse a segment (neighbour move) |
| `hill_climbing(...)` | Greedy: only accepts improvements |
| `simulated_annealing(...)` | Accepts worse moves with prob. exp(-Δ/T) |
| `random_restart_hc(...)` | HC with multiple restarts (bonus) |
| `nearest_neighbor_tour(...)` | Greedy init (better than random) |

### `src/ml_integration.py`

| Function | Description |
|---|---|
| `sa_hyperparameter_search(...)` | SA to find best model hyperparams |
| `hc_hyperparameter_search(...)` | Greedy hyperparameter search |
| `sa_feature_selection(...)` | SA to pick best feature subset |
| `run_ml_pipeline()` | Full pipeline on breast cancer dataset |

### `src/visualizations.py`

| Function | Output file |
|---|---|
| `plot_tsp_comparison(...)` | `results/tsp_comparison.png` |
| `plot_temperature_schedule(...)` | `results/sa_temperature.png` |
| `plot_scalability(...)` | `results/tsp_scalability.png` |
| `plot_hyperparam_convergence(...)` | `results/hyperparam_convergence.png` |
| `plot_feature_selection(...)` | `results/feature_selection.png` |
| `plot_final_comparison(...)` | `results/final_comparison.png` |

---

## Algorithm Explanations

### Hill Climbing

```
1. Start with a random tour
2. Generate a neighbour (2-opt swap of two cities)
3. If neighbour is BETTER → accept it
4. Else → reject it (stay)
5. Repeat until no improvement found
```

**Problem:** Gets trapped in local optima — can't escape a "valley" in the
search space once it's found one.

### Simulated Annealing

```
1. Start with a random tour + high temperature T
2. Generate a neighbour (2-opt swap)
3. If neighbour is BETTER → accept it
4. If neighbour is WORSE  → accept with probability exp(-ΔCost / T)
5. Slowly decrease T (cooling schedule)
6. Repeat
```

**Key insight:** By occasionally accepting worse solutions (especially early
when T is high), SA can "jump out" of local optima and explore the search
space more broadly.

**Acceptance probability:**
```
P(accept worse) = exp(-ΔCost / T)

When T is HIGH: exp(small) ≈ 1 → almost always accepts (exploration)
When T is LOW:  exp(-large) ≈ 0 → rarely accepts (exploitation)
```

---

## Connection to Machine Learning

| TSP Concept | ML Equivalent |
|---|---|
| City tour | Hyperparameter configuration |
| Tour distance (cost) | Validation loss / 1 - accuracy |
| 2-opt swap (neighbour) | Change one hyperparameter value |
| Hill Climbing | Greedy coordinate descent |
| Simulated Annealing | SA-based AutoML / NAS |
| Binary city inclusion | Feature selection mask |

### Use Case 1: Hyperparameter Optimization

Treat each hyperparameter setting as a "city configuration". Use SA to
search the space instead of exhaustive grid search.

```python
from src.ml_integration import sa_hyperparameter_search
from sklearn.ensemble import RandomForestClassifier

result = sa_hyperparameter_search(
    model_class=RandomForestClassifier,
    param_space={
        "n_estimators": [50, 100, 200],
        "max_depth":    [None, 5, 10],
    },
    X=X_train, y=y_train,
    max_iter=50
)
print(result.best_params, result.best_score)
```

### Use Case 2: Feature Selection

Use SA to find the best subset of features (binary inclusion mask).
Avoids the combinatorial explosion of trying all 2^N subsets.

```python
from src.ml_integration import sa_feature_selection

result = sa_feature_selection(
    X=X_train, y=y_train,
    feature_names=feature_names,
    max_iter=80
)
print(f"Selected {result.n_features_selected} features: {result.feature_names}")
```

---

## Results Interpretation

After running `python main.py`, the `results/` folder contains 6 plots:

| Plot | What to look for |
|---|---|
| `tsp_comparison.png` | SA tour should be equal or shorter than HC |
| `sa_temperature.png` | Temp drops from 500 → 0.1; acceptance falls too |
| `tsp_scalability.png` | SA advantage grows as N (city count) increases |
| `hyperparam_convergence.png` | SA explores more; HC plateaus earlier |
| `feature_selection.png` | SA selects ~13/30 features with minimal accuracy loss |
| `final_comparison.png` | Test accuracy across all methods |

---

## Key Takeaways

1. **Hill Climbing is fast but fragile** — great for easy problems, fails on
   complex multi-modal landscapes.

2. **SA trades time for quality** — the temperature parameter controls the
   exploration-exploitation balance.

3. **The same principle generalizes** — anywhere you have a search space
   with a cost function (loss, accuracy, tour length), SA/HC applies.

4. **Real AutoML tools use SA** — `hyperopt`, neural architecture search (NAS),
   and even some clustering initializations use SA or similar meta-heuristics.

---

## Extending the Project

- **Add 3-opt moves** for better TSP neighbours
- **Try adaptive cooling** (reheat when stuck)
- **Add Tabu Search** as a third algorithm
- **Apply to neural architecture search** (swap layers instead of cities)
- **Benchmark on TSPLIB** standard datasets
