"""High-score binary classification: Decision Tree and Logistic Regression."""
from __future__ import annotations

import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def _metrics(y_true, proba, thr):
    pred = (proba >= thr).astype(int)
    out = {
        'threshold': float(thr),
        'f1': float(f1_score(y_true, pred, zero_division=0)),
        'precision': float(precision_score(y_true, pred, zero_division=0)),
        'recall': float(recall_score(y_true, pred, zero_division=0)),
        'pr_auc': float(average_precision_score(y_true, proba)) if len(np.unique(y_true)) > 1 else None,
        'roc_auc': float(roc_auc_score(y_true, proba)) if len(np.unique(y_true)) > 1 else None,
        'positive_rate': float(np.mean(y_true)),
        'n': int(len(y_true)),
    }
    return out


def _best_threshold(y_true, proba):
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.2, 0.8, 25):
        f1 = f1_score(y_true, (proba >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def train_classifiers(X_train, y_train, X_valid, y_valid, X_test, y_test):
    results = {}

    # Decision Tree — no scaling
    t0 = time.perf_counter()
    dt = DecisionTreeClassifier(
        max_depth=12,
        min_samples_leaf=80,
        random_state=42,
        class_weight='balanced',
    )
    dt.fit(X_train, y_train)
    train_sec = time.perf_counter() - t0
    proba_v = dt.predict_proba(X_valid)[:, 1]
    thr = _best_threshold(y_valid, proba_v)
    proba_t = dt.predict_proba(X_test)[:, 1]
    results['decision_tree'] = {
        'algo': 'decision_tree',
        'display_name': '决策树',
        'model': dt,
        'scaler': None,
        'params': {'max_depth': 12, 'min_samples_leaf': 80, 'class_weight': 'balanced'},
        'threshold': thr,
        'metrics_validation': _metrics(y_valid, proba_v, thr),
        'metrics_test': _metrics(y_test, proba_t, thr),
        'train_seconds': round(train_sec, 3),
    }

    # Logistic Regression — scale numeric-ish features (all columns scaled; OK for one-hots)
    t0 = time.perf_counter()
    pipe = Pipeline([
        ('scaler', StandardScaler(with_mean=True)),
        ('clf', LogisticRegression(
            max_iter=400,
            C=1.0,
            class_weight='balanced',
            solver='lbfgs',
            random_state=42,
        )),
    ])
    pipe.fit(X_train, y_train)
    train_sec = time.perf_counter() - t0
    proba_v = pipe.predict_proba(X_valid)[:, 1]
    thr = _best_threshold(y_valid, proba_v)
    proba_t = pipe.predict_proba(X_test)[:, 1]
    results['logistic_regression'] = {
        'algo': 'logistic_regression',
        'display_name': '逻辑回归',
        'model': pipe,
        'scaler': None,
        'params': {'C': 1.0, 'class_weight': 'balanced', 'solver': 'lbfgs', 'max_iter': 400},
        'threshold': thr,
        'metrics_validation': _metrics(y_valid, proba_v, thr),
        'metrics_test': _metrics(y_test, proba_t, thr),
        'train_seconds': round(train_sec, 3),
    }
    return results


def predict_one(entry, x: np.ndarray):
    model = entry['model']
    proba = float(model.predict_proba(x.reshape(1, -1))[0, 1])
    thr = float(entry['threshold'])
    label = int(proba >= thr)
    return {
        'algo': entry['algo'],
        'display_name': entry['display_name'],
        'predicted_label': label,
        'predicted_class': '高分(>=4)' if label == 1 else '非高分(<4)',
        'positive_probability': round(proba, 6),
        'threshold': thr,
        'params': entry['params'],
        'metrics_validation': entry['metrics_validation'],
        'model_version': entry.get('model_version'),
    }
