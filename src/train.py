"""
src/train.py - Step 4: Training pipeline.
Loads features from DB, trains scaler->selector->RF pipeline,
logs session, saves model & metrics.
"""

import os
import sys
import json
import warnings
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.feature_extractor import FEATURE_NAMES


MOOD_MAP = {"happy": 0, "angry": 1, "fearful": 2, "sad": 3}
MOOD_LABELS = {v: k.capitalize() for k, v in MOOD_MAP.items()}


def train(db, model_dir="models", reports_dir="reports"):
    """Full training pipeline. Returns the trained model."""
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.feature_selection import SelectKBest, f_classif
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold, cross_validate
    from sklearn.metrics import accuracy_score, f1_score
    import joblib

    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    # ── Load data from DB ───────────────────────────────────────────────
    X_dicts, y_str = db.get_features_for_training()
    if len(X_dicts) == 0:
        print("  [ERR] No training data in database. Run ingest+extract first.")
        return None

    # Convert to arrays in canonical feature order
    X = np.array([[d.get(fn, 0.0) for fn in FEATURE_NAMES] for d in X_dicts],
                 dtype=np.float64)
    y = np.array([MOOD_MAP.get(lbl.lower(), -1) for lbl in y_str])
    if (y == -1).any():
        bad = set(np.array(y_str)[y == -1])
        print(f"  [WARN] Unknown mood labels removed: {bad}")
        mask = y != -1
        X, y = X[mask], y[mask]

    print(f"  Training data: {X.shape[0]} samples, {X.shape[1]} features, "
          f"{len(np.unique(y))} classes")

    # ── Build pipeline (do NOT modify classifier hyper-params) ──────────
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("selector", SelectKBest(f_classif, k=min(20, X.shape[1]))),
        ("rf", RandomForestClassifier(
            n_estimators=150, max_depth=12, min_samples_split=5,
            class_weight="balanced", n_jobs=-1, random_state=42)),
    ])

    # ── Stratified cross-validation ─────────────────────────────────────
    counts = np.bincount(y)
    min_class_count = int(min(counts[counts > 0]))  # ignore absent classes
    if min_class_count >= 2:
        n_splits = min(5, min_class_count)
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cv_results = cross_validate(
                pipeline, X, y, cv=cv,
                scoring=["accuracy", "f1_weighted"],
                return_train_score=False)
        cv_acc = cv_results["test_accuracy"]
        cv_f1 = cv_results["test_f1_weighted"]
        mean_acc = float(np.mean(cv_acc))
        mean_f1 = float(np.mean(cv_f1))
        print(f"  CV Accuracy : {mean_acc:.4f} (+/- {np.std(cv_acc):.4f})")
        print(f"  CV F1       : {mean_f1:.4f} (+/- {np.std(cv_f1):.4f})")
    else:
        print(f"  [WARN] Too few samples per class ({min_class_count}) for CV. "
              f"Skipping cross-validation.")
        cv_acc = np.array([0.0])
        cv_f1 = np.array([0.0])
        mean_acc, mean_f1 = 0.0, 0.0

    # ── Train final model on all data ───────────────────────────────────
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipeline.fit(X, y)

    # ── Save model ──────────────────────────────────────────────────────
    model_path = os.path.join(model_dir, "classifier.pkl")
    joblib.dump(pipeline, model_path)
    print(f"  Model saved -> {model_path}")

    # ── Feature importance ──────────────────────────────────────────────
    selector = pipeline.named_steps["selector"]
    support = selector.get_support()
    selected_names = [FEATURE_NAMES[i] for i in range(len(FEATURE_NAMES))
                      if support[i]]
    rf = pipeline.named_steps["rf"]
    importances_list = list(zip(selected_names, rf.feature_importances_.tolist()))

    # ── Log to database ─────────────────────────────────────────────────
    session_id = db.log_training_session(
        model_path=model_path,
        accuracy=mean_acc,
        f1_score=mean_f1,
        num_samples=X.shape[0],
        num_features=X.shape[1],
        cv_scores=cv_acc.tolist(),
        params=pipeline.get_params())
    db.save_feature_importance(session_id, importances_list)
    print(f"  Logged training session id={session_id}")

    # ── Export metrics ──────────────────────────────────────────────────
    metrics = {
        "session_id": session_id,
        "accuracy_mean": mean_acc,
        "accuracy_std": float(np.std(cv_acc)),
        "f1_mean": mean_f1,
        "f1_std": float(np.std(cv_f1)),
        "cv_scores": cv_acc.tolist(),
        "num_samples": int(X.shape[0]),
        "num_features": int(X.shape[1]),
        "feature_importance": {n: round(v, 6) for n, v in importances_list},
    }
    metrics_path = os.path.join(reports_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    print(f"  Metrics exported -> {metrics_path}")

    return pipeline
