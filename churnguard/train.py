"""Steps 3-6 - preprocess, train and test three classifiers, then write the results back to PostgreSQL.

Reads features with SQL, trains Logistic Regression, Random Forest and kNN, measures them on a
held-out 20 % test set, stores every run in churn.model_runs, marks the best one (highest F1) as
champion, and writes a churn probability + risk segment for every customer into churn.predictions.

Usage:  python -m churnguard.train [--source relational|jsonb]
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
from psycopg2.extras import execute_values
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from churnguard.db import connect
from churnguard.features import FEATURES, clean, fetch, preprocessor

SEED = 42
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
HIGH, MEDIUM = 0.60, 0.30          # risk segment cut-offs on churn probability


def segment(p: float) -> str:
    return "High" if p >= HIGH else "Medium" if p >= MEDIUM else "Low"


def candidates():
    return {
        "Logistic Regression": (LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0),
                                {"C": 1.0, "class_weight": "balanced", "max_iter": 2000}),
        "Random Forest": (RandomForestClassifier(n_estimators=400, max_depth=10, min_samples_leaf=5,
                                                 class_weight="balanced", random_state=SEED, n_jobs=-1),
                          {"n_estimators": 400, "max_depth": 10, "min_samples_leaf": 5,
                           "class_weight": "balanced"}),
        "k-Nearest Neighbors": (KNeighborsClassifier(n_neighbors=25, weights="distance"),
                                {"n_neighbors": 25, "weights": "distance"}),
    }


def main(source: str) -> dict:
    with connect() as conn:
        raw, fetch_ms = fetch(conn, source)
    df = clean(raw)
    X, y = df[FEATURES], df["churned"].astype(int)
    X_tr, X_te, y_tr, y_te, id_tr, id_te = train_test_split(
        X, y, df["customer_id"], test_size=0.20, stratify=y, random_state=SEED)
    print(f"[{source}] fetched {len(df)} rows in {fetch_ms:.1f} ms | train {len(X_tr)} / test {len(X_te)} "
          f"| churn rate {y.mean():.3f}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results = []
    for name, (est, params) in candidates().items():
        pipe = Pipeline([("prep", preprocessor()), ("model", est)])
        cv_f1 = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="f1")
        t0 = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        train_ms = (time.perf_counter() - t0) * 1000
        proba = pipe.predict_proba(X_te)[:, 1]
        pred = (proba >= 0.5).astype(int)
        m = {
            "model": name, "pipe": pipe, "params": params,
            "accuracy": accuracy_score(y_te, pred), "precision": precision_score(y_te, pred),
            "recall": recall_score(y_te, pred), "f1": f1_score(y_te, pred),
            "roc_auc": roc_auc_score(y_te, proba), "cv_f1_mean": cv_f1.mean(), "cv_f1_std": cv_f1.std(),
            "train_ms": train_ms, "confusion": confusion_matrix(y_te, pred).tolist(),
        }
        results.append(m)
        print(f"  {name:22s} acc {m['accuracy']:.3f} prec {m['precision']:.3f} rec {m['recall']:.3f} "
              f"f1 {m['f1']:.3f} auc {m['roc_auc']:.3f} | cv-f1 {m['cv_f1_mean']:.3f}±{m['cv_f1_std']:.3f} "
              f"| fit {train_ms:.0f} ms")

    champion = max(results, key=lambda r: r["f1"])
    test_ids = set(id_te)

    # ---------- write-back: model_runs + predictions for every customer ----------
    t0 = time.perf_counter()
    with connect() as conn, conn.cursor() as cur:
        cur.execute("UPDATE churn.model_runs SET is_champion = FALSE WHERE is_champion")
        for r in results:
            is_champ = r is champion
            cur.execute(
                """INSERT INTO churn.model_runs (model_name, algorithm, hyperparams, data_source, train_rows,
                   test_rows, accuracy, precision_score, recall, f1, roc_auc, fetch_ms, train_ms, is_champion)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING run_id""",
                (f"churn-{r['model'].lower().replace(' ', '-')}", r["model"], json.dumps(r["params"]), source,
                 len(X_tr), len(X_te), r["accuracy"], r["precision"], r["recall"], r["f1"], r["roc_auc"],
                 fetch_ms, r["train_ms"], is_champ))
            run_id = cur.fetchone()[0]
            r["run_id"] = run_id
            proba_all = r["pipe"].predict_proba(X)[:, 1]
            rows = [(run_id, cid, round(float(p), 4), bool(p >= 0.5), segment(p), cid in test_ids)
                    for cid, p in zip(df["customer_id"], proba_all)]
            execute_values(cur, """INSERT INTO churn.predictions (run_id, customer_id, churn_probability,
                                   predicted_churn, risk_segment, in_test_set) VALUES %s""", rows, page_size=2000)
    write_ms = (time.perf_counter() - t0) * 1000
    print(f"Champion: {champion['model']} (run {champion['run_id']}); wrote {len(results) * len(df)} "
          f"predictions in {write_ms:.0f} ms")

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"pipe": champion["pipe"], "run_id": champion["run_id"], "model": champion["model"]},
                MODEL_DIR / "champion.joblib")

    # Feature importance of the champion (for the report)
    importances = None
    model = champion["pipe"].named_steps["model"]
    names = champion["pipe"].named_steps["prep"].get_feature_names_out()
    if hasattr(model, "feature_importances_"):
        importances = sorted(zip(names, model.feature_importances_), key=lambda t: -t[1])[:10]
    elif hasattr(model, "coef_"):
        importances = sorted(zip(names, model.coef_[0]), key=lambda t: -abs(t[1]))[:10]

    summary = {"source": source, "fetch_ms": fetch_ms, "write_ms": write_ms, "rows": len(df),
               "churn_rate": float(y.mean()), "champion": champion["model"],
               "importances": [(n, float(v)) for n, v in importances] if importances else None,
               "results": [{k: v for k, v in r.items() if k != "pipe"} for r in results]}
    Path("results").mkdir(exist_ok=True)
    Path(f"results/train_{source}.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["relational", "jsonb"], default="relational")
    main(ap.parse_args().source)
