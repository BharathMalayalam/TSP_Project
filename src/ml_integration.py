"""
ML Integration: Applying SA & HC Concepts to Machine Learning
=============================================================
Demonstrates how TSP local search ideas map to real ML tasks:
  1. SA-based Hyperparameter Optimization
  2. SA-based Feature Selection
  3. Comparison with sklearn's GridSearchCV
"""

import numpy as np
import random
import math
import time
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from dataclasses import dataclass, field
from typing import Dict, Any, List, Tuple, Callable


# ── Hyperparameter Space Definition ──────────────────────────────────────────

RF_PARAM_SPACE = {
    "n_estimators":    [10, 25, 50, 100, 150, 200],
    "max_depth":       [None, 3, 5, 7, 10, 15],
    "min_samples_split": [2, 4, 6, 8, 10],
    "min_samples_leaf":  [1, 2, 3, 4, 5],
    "max_features":    ["sqrt", "log2", None],
}

LR_PARAM_SPACE = {
    "C":               [0.001, 0.01, 0.1, 1.0, 5.0, 10.0, 50.0],
    "max_iter":        [100, 200, 500],
    "solver":          ["lbfgs", "liblinear"],
}


def sample_random_params(param_space: Dict) -> Dict:
    """Sample a random configuration from the parameter space."""
    return {k: random.choice(v) for k, v in param_space.items()}


def perturb_params(current: Dict, param_space: Dict, n_changes: int = 1) -> Dict:
    """Perturb current parameters (neighbour generation)."""
    new_params = current.copy()
    keys = random.sample(list(param_space.keys()), min(n_changes, len(param_space)))
    for key in keys:
        new_params[key] = random.choice(param_space[key])
    return new_params


def evaluate_model(params: Dict, model_class, X, y, cv: int = 3) -> float:
    """Evaluate a model config using cross-validation accuracy."""
    try:
        model = model_class(**params)
        scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
        return scores.mean()
    except Exception:
        return 0.0


# ── SA Hyperparameter Optimizer ───────────────────────────────────────────────

@dataclass
class HyperOptResult:
    best_params: Dict
    best_score: float
    history_scores: List[float]
    history_temps: List[float]
    method: str
    elapsed: float
    n_evaluations: int


def sa_hyperparameter_search(
    model_class,
    param_space: Dict,
    X, y,
    T_start: float = 1.0,
    T_end: float = 0.001,
    cooling: float = 0.92,
    max_iter: int = 60,
    cv: int = 3,
    verbose: bool = True
) -> HyperOptResult:
    """
    Simulated Annealing for hyperparameter optimization.
    Treats each hyperparameter config as a 'city' in the search space.
    Accepts worse configs early (exploration), converges to best (exploitation).
    """
    current_params = sample_random_params(param_space)
    current_score = evaluate_model(current_params, model_class, X, y, cv)
    best_params = current_params.copy()
    best_score = current_score

    T = T_start
    history_scores = [best_score]
    history_temps = [T]
    n_eval = 1
    start = time.time()

    if verbose:
        print(f"  SA Hyperparam Search | init score: {current_score:.4f}")

    for i in range(max_iter):
        n_changes = 2 if T > T_start * 0.5 else 1
        new_params = perturb_params(current_params, param_space, n_changes)
        new_score = evaluate_model(new_params, model_class, X, y, cv)
        n_eval += 1

        delta = current_score - new_score  # positive = new is worse
        if delta < 0 or random.random() < math.exp(-delta / max(T, 1e-10)):
            current_params = new_params
            current_score = new_score
            if current_score > best_score:
                best_score = current_score
                best_params = current_params.copy()

        T = max(T * cooling, T_end)
        history_scores.append(best_score)
        history_temps.append(T)

        if verbose and (i + 1) % 10 == 0:
            print(f"  iter {i+1:3d}/{max_iter} | best: {best_score:.4f} | T={T:.5f}")

    elapsed = time.time() - start
    return HyperOptResult(best_params, best_score, history_scores, history_temps,
                          "SA Hyperparameter Search", elapsed, n_eval)


def hc_hyperparameter_search(
    model_class,
    param_space: Dict,
    X, y,
    max_iter: int = 60,
    cv: int = 3,
    verbose: bool = True
) -> HyperOptResult:
    """
    Hill Climbing for hyperparameter optimization (greedy, no backtracking).
    Compare this to SA to see the local optima problem.
    """
    current_params = sample_random_params(param_space)
    current_score = evaluate_model(current_params, model_class, X, y, cv)
    best_params = current_params.copy()
    best_score = current_score

    history_scores = [best_score]
    n_eval = 1
    start = time.time()

    if verbose:
        print(f"  HC Hyperparam Search | init score: {current_score:.4f}")

    for i in range(max_iter):
        new_params = perturb_params(current_params, param_space)
        new_score = evaluate_model(new_params, model_class, X, y, cv)
        n_eval += 1

        if new_score > current_score:
            current_params = new_params
            current_score = new_score
            best_params = current_params.copy()
            best_score = current_score

        history_scores.append(best_score)

        if verbose and (i + 1) % 10 == 0:
            print(f"  iter {i+1:3d}/{max_iter} | best: {best_score:.4f}")

    elapsed = time.time() - start
    return HyperOptResult(best_params, best_score, history_scores, [],
                          "HC Hyperparameter Search", elapsed, n_eval)


# ── SA Feature Selector ───────────────────────────────────────────────────────

@dataclass
class FeatureSelResult:
    selected_features: List[int]
    feature_names: List[str]
    best_score: float
    n_features_selected: int
    history_scores: List[float]
    method: str
    elapsed: float


def sa_feature_selection(
    X, y,
    feature_names: List[str] = None,
    model_class=LogisticRegression,
    model_params: Dict = None,
    T_start: float = 0.5,
    T_end: float = 0.001,
    cooling: float = 0.95,
    max_iter: int = 80,
    min_features: int = 1,
    cv: int = 3,
    verbose: bool = True
) -> FeatureSelResult:
    """
    SA-based Feature Selection.
    Each 'solution' is a binary mask over features (include/exclude).
    Penalises solutions using too many features.
    """
    if model_params is None:
        model_params = {"max_iter": 500, "random_state": 42}
    if feature_names is None:
        feature_names = [f"feature_{i}" for i in range(X.shape[1])]

    n_feat = X.shape[1]

    def score_mask(mask):
        cols = [i for i, m in enumerate(mask) if m]
        if len(cols) < min_features:
            return 0.0
        try:
            model = model_class(**model_params)
            s = cross_val_score(model, X[:, cols], y, cv=cv, scoring="accuracy").mean()
            # Mild penalty for too many features (regularization)
            penalty = 0.001 * len(cols) / n_feat
            return s - penalty
        except Exception:
            return 0.0

    # Start: random mask with ~50% features
    mask = [random.random() > 0.5 for _ in range(n_feat)]
    if sum(mask) < min_features:
        mask[0] = True

    current_score = score_mask(mask)
    best_mask = mask[:]
    best_score = current_score
    T = T_start
    history = [best_score]
    start = time.time()

    if verbose:
        print(f"  SA Feature Selection | n_features={n_feat} | init score: {current_score:.4f}")

    for i in range(max_iter):
        new_mask = mask[:]
        # Flip 1-2 features
        for _ in range(random.choice([1, 2])):
            idx = random.randint(0, n_feat - 1)
            new_mask[idx] = not new_mask[idx]
        if sum(new_mask) < min_features:
            new_mask[random.randint(0, n_feat - 1)] = True

        new_score = score_mask(new_mask)
        delta = current_score - new_score

        if delta < 0 or random.random() < math.exp(-delta / max(T, 1e-10)):
            mask = new_mask
            current_score = new_score
            if current_score > best_score:
                best_score = current_score
                best_mask = mask[:]

        T = max(T * cooling, T_end)
        history.append(best_score)

        if verbose and (i + 1) % 20 == 0:
            n_sel = sum(best_mask)
            print(f"  iter {i+1:3d}/{max_iter} | best: {best_score:.4f} | features: {n_sel}")

    elapsed = time.time() - start
    selected = [i for i, m in enumerate(best_mask) if m]
    selected_names = [feature_names[i] for i in selected]

    return FeatureSelResult(selected, selected_names, best_score,
                            len(selected), history, "SA Feature Selection", elapsed)


# ── Full Pipeline Runner ──────────────────────────────────────────────────────

def run_ml_pipeline(verbose: bool = True) -> Dict:
    """
    Complete ML pipeline demonstrating SA/HC concepts in practice.
    Uses breast cancer dataset (real-world classification task).
    """
    print("=" * 60)
    print("ML PIPELINE: SA vs HC — Hyperparameter & Feature Selection")
    print("=" * 60)

    # 1. Load and prepare data
    data = load_breast_cancer()
    X, y = data.data, data.target
    feature_names = list(data.feature_names)
    X = StandardScaler().fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nDataset: {data.target_names} | {X.shape[0]} samples, {X.shape[1]} features")

    results = {}

    # 2. HC Hyperparameter Search
    print("\n[1/4] Hill Climbing — Hyperparameter Optimization (RandomForest)")
    hc_hyper = hc_hyperparameter_search(
        RandomForestClassifier, RF_PARAM_SPACE, X_train, y_train,
        max_iter=40, cv=3, verbose=verbose
    )
    results["hc_hyper"] = hc_hyper

    # 3. SA Hyperparameter Search
    print("\n[2/4] Simulated Annealing — Hyperparameter Optimization (RandomForest)")
    sa_hyper = sa_hyperparameter_search(
        RandomForestClassifier, RF_PARAM_SPACE, X_train, y_train,
        T_start=1.0, T_end=0.001, cooling=0.90, max_iter=40, cv=3, verbose=verbose
    )
    results["sa_hyper"] = sa_hyper

    # 4. SA Feature Selection
    print("\n[3/4] Simulated Annealing — Feature Selection (LogisticRegression)")
    sa_feat = sa_feature_selection(
        X_train, y_train, feature_names=feature_names,
        model_class=LogisticRegression,
        model_params={"max_iter": 500, "random_state": 42},
        T_start=0.3, cooling=0.94, max_iter=60, verbose=verbose
    )
    results["sa_feat"] = sa_feat

    # 5. Final evaluation on test set
    print("\n[4/4] Final Test Set Evaluation")
    models = {
        "HC Hyperparams (RF)": RandomForestClassifier(**hc_hyper.best_params),
        "SA Hyperparams (RF)": RandomForestClassifier(**sa_hyper.best_params),
        "SA Features (LR)":    LogisticRegression(max_iter=500, random_state=42),
        "Baseline (RF default)": RandomForestClassifier(random_state=42),
    }

    test_scores = {}
    for name, model in models.items():
        if name == "SA Features (LR)":
            X_tr_sel = X_train[:, sa_feat.selected_features]
            X_te_sel = X_test[:, sa_feat.selected_features]
            model.fit(X_tr_sel, y_train)
            acc = accuracy_score(y_test, model.predict(X_te_sel))
        else:
            model.fit(X_train, y_train)
            acc = accuracy_score(y_test, model.predict(X_test))
        test_scores[name] = acc
        print(f"  {name:30s}: {acc:.4f} ({acc*100:.1f}%)")

    results["test_scores"] = test_scores
    results["feature_names"] = feature_names
    results["sa_feat_selected"] = sa_feat.selected_features
    results["sa_feat_names"] = sa_feat.selected_features

    print("\n" + "=" * 60)
    print("SUMMARY")
    print(f"  HC best CV score  : {hc_hyper.best_score:.4f}")
    print(f"  SA best CV score  : {sa_hyper.best_score:.4f}")
    print(f"  SA feat selected  : {sa_feat.n_features_selected}/{len(feature_names)} features")
    print(f"  SA feat CV score  : {sa_feat.best_score:.4f}")
    print("=" * 60)

    return results


if __name__ == "__main__":
    run_ml_pipeline()
