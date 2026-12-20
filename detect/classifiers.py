"""Reproduced binary energy-attack detector baselines (Phase 2, Part 1).

REPRODUCED BASELINES:
  - ASVM: Binary RBF-kernel SVM over 52 sliding-window (V, I) features,
    reproducing the published ASVM-style attack/no-attack detector as closely
    as public descriptions allow (exact fidelity to the original is not claimed).
  - Regular_SVM: Linear-kernel binary SVM comparator.
  - kNN: k-Nearest Neighbors (k=5) comparator.
  - IsolationForest: Unsupervised anomaly detector trained on benign windows.
"""

from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
import numpy as np


def build_binary_baselines(seed: int = 42) -> dict[str, object]:
    """Return a dict of named reproduced binary baseline models."""
    return {
        "ASVM": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=seed)),
        ]),
        "Regular_SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="linear", C=1.0, probability=True, random_state=seed)),
        ]),
        "kNN": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=5)),
        ]),
        "IsolationForest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", IsolationForest(contamination=0.10, random_state=seed)),
        ]),
    }


def fit_binary_model(name: str, model: object, x_train: np.ndarray, y_train: np.ndarray) -> None:
    """Fit a binary baseline (IsolationForest trains on benign y==0 only)."""
    if name == "IsolationForest":
        x_benign = x_train[y_train == 0]
        model.fit(x_benign)
    else:
        model.fit(x_train, y_train)


def predict_binary_model(name: str, model: object, x_test: np.ndarray) -> np.ndarray:
    """Return binary predictions: 1 = attack, 0 = benign."""
    raw = model.predict(x_test)
    if name == "IsolationForest":
        # IsolationForest returns -1 for outlier (attack), +1 for inlier (benign)
        return np.where(raw == -1, 1, 0)
    return raw.astype(int)


def build_4class_classifiers(seed: int = 42) -> dict[str, object]:
    """Return our 4-class classifiers (benign, livelock, threshold_induction, mitigation_induction)."""
    return {
        "Ours_DecisionTree": DecisionTreeClassifier(max_depth=5, random_state=seed),
        "Ours_Linear": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
        ]),
        "Ours_RF10": RandomForestClassifier(n_estimators=10, max_depth=6, random_state=seed),
    }


def estimate_ondevice_energy_uJ(
    model_name: str,
    n_features: int = 15,
    f_cpu_hz: float = 8.0e6,
    v_nom: float = 3.0,
    i_active: float = 1.0e-3,
) -> dict[str, float]:
    """Estimate MSP430FR5969 on-device inference cycles, latency, and energy (uJ).

    Assumes 8 MHz clock, ~10 cycles per fixed-point comparison/MAC (conservative
    for 16-bit/32-bit MSP430 without hardware FPU).
    """
    if model_name == "Ours_DecisionTree":
        ops = 5  # max_depth=5 -> at most 5 threshold comparisons
        cycles = ops * 12
    elif model_name == "Ours_Linear":
        # 4 classes x n_features MACs + 4 argmax comparisons
        ops = 4 * n_features + 4
        cycles = ops * 15
    elif model_name == "Ours_RF10":
        ops = 10 * 6  # 10 trees x depth 6
        cycles = ops * 12
    else:
        # 52-feature RBF SVM (e.g. ~100 support vectors x 52 dims)
        ops = 100 * 52
        cycles = ops * 20

    time_s = cycles / f_cpu_hz
    energy_uj = v_nom * i_active * time_s * 1e6
    return {
        "est_ops": float(ops),
        "est_cycles": float(cycles),
        "est_latency_us": time_s * 1e6,
        "est_energy_uJ": energy_uj,
    }
