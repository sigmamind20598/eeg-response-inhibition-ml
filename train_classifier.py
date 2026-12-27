"""
EEG Response Inhibition Classifier (Proactive vs. Reactive Stopping)
==================================================================
Inspired by cognitive neuroscience research on cross-paradigm generalizability
of response inhibition (Stop-Signal Task, Stop-Change Task, Simulated Driving).

- Supports loading your own extracted EEG band-power CSV (`--data features.csv`).
- Defaults to a reproducible synthetic dataset modeling frontal theta (4-8 Hz),
  alpha (8-12 Hz), and right-frontal/pre-SMA beta (13-30 Hz) power plus
  sensorimotor mu/beta ERD across Go, Reactive Stop, and Proactive Stop trials.
- Evaluates Logistic Regression, RBF SVM, and Random Forest with 5-fold
  Stratified Cross-Validation and prints ROC-AUC, F1, and feature importances.
"""

import argparse
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


FEATURE_NAMES = [
    "frontal_theta_4_8hz",
    "frontal_alpha_8_12hz",
    "rIFG_beta_13_30hz",
    "preSMA_beta_13_30hz",
    "sensorimotor_mu_erd",
    "sensorimotor_beta_erd",
    "parietal_p300_amp",
    "post_cue_latency_ms",
]


def make_synthetic_eeg(n_trials: int = 600, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray]:
    """Generate reproducible trial-level EEG features (0 = Reactive Stop, 1 = Proactive Stop)."""
    rng = np.random.default_rng(seed)
    n_half = n_trials // 2
    y = np.array([0] * n_half + [1] * (n_trials - n_half))

    # Reactive stop (20% stop prob): sharp late beta burst, higher post-cue latency
    reactive = rng.normal(
        loc=[1.15, 0.90, 1.30, 1.20, -0.55, -0.45, 4.2, 235.0],
        scale=[0.35, 0.30, 0.40, 0.38, 0.25, 0.25, 1.1, 28.0],
        size=(n_half, len(FEATURE_NAMES)),
    )

    # Proactive stop (40% stop prob): elevated pre-cue theta/alpha, sustained beta, faster latency
    proactive = rng.normal(
        loc=[1.55, 1.25, 1.55, 1.48, -0.80, -0.72, 4.9, 214.0],
        scale=[0.35, 0.30, 0.40, 0.38, 0.25, 0.25, 1.1, 26.0],
        size=(n_trials - n_half, len(FEATURE_NAMES)),
    )

    X = np.vstack([reactive, proactive])
    df = pd.DataFrame(X, columns=FEATURE_NAMES)
    return df, y


def main():
    parser = argparse.ArgumentParser(description="Train Proactive vs. Reactive EEG Stop Classifier")
    parser.add_argument("--data", type=str, default=None, help="Optional path to CSV with 'label' column")
    args = parser.parse_args()

    if args.data:
        df = pd.read_csv(args.data)
        y = df.pop("label").to_numpy()
        X = df
        print(f"Loaded custom dataset: {X.shape[0]} trials, {X.shape[1]} features")
    else:
        X, y = make_synthetic_eeg(n_trials=600, seed=42)
        print(f"Using synthetic SST/SCT/SDT EEG dataset: {X.shape[0]} trials, {X.shape[1]} features")

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "SVM (RBF Kernel)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", probability=True, random_state=42)),
        ]),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    print("\n=== 5-Fold Stratified Cross-Validation Results ===")
    for name, model in models.items():
        probs = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
        preds = (probs >= 0.5).astype(int)
        auc = roc_auc_score(y, probs)
        print(f"\n--- {name} (ROC-AUC: {auc:.3f}) ---")
        print(classification_report(y, preds, target_names=["Reactive", "Proactive"], digits=3))

    # Feature importance from Random Forest fitted on full data
    rf = models["Random Forest"].fit(X, y)
    importances = sorted(zip(X.columns, rf.feature_importances_), key=lambda t: t[1], reverse=True)
    print("=== Top Spectral / Temporal Features (Random Forest) ===")
    for feat, imp in importances:
        print(f"  {feat:<24s}: {imp:.3f}")


if __name__ == "__main__":
    main()
