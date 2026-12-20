"""Compare the relational (3NF) structure with the JSONB document structure.

Measures query time (median of N runs) for the full feature fetch, a single-customer lookup and a
filtered segment query, the on-disk size of each structure, and whether model quality changes.
Reads only; writes results/benchmark.json.

Usage:  python -m churnguard.benchmark [--repeats 30]
"""
import argparse
import json
import statistics
import time
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from churnguard.db import connect
from churnguard.features import FEATURES, clean, fetch, preprocessor

FILTER_SQL = {
    "relational": """SELECT c.customer_id FROM churn.customers c
                     JOIN churn.billing_accounts b ON b.customer_id = c.customer_id
                     JOIN churn.contract_types ct ON ct.contract_type_id = b.contract_type_id
                     JOIN churn.subscriptions s ON s.customer_id = c.customer_id
                     JOIN churn.internet_types it ON it.internet_type_id = s.internet_type_id
                     WHERE ct.name = 'Month-to-month' AND it.name = 'Fiber optic'""",
    "jsonb": """SELECT customer_id FROM churn.customer_documents
                WHERE doc @> '{"billing":{"contract":"Month-to-month"},"services":{"internet":"Fiber optic"}}'""",
}
SIZE_SQL = {
    "relational": """SELECT sum(pg_total_relation_size(('churn.' || t)::regclass)) FROM unnest(ARRAY[
                     'customers','subscriptions','billing_accounts','churn_labels',
                     'contract_types','payment_methods','internet_types']) t""",
    "jsonb": "SELECT pg_total_relation_size('churn.customer_documents')",
}


def timed(cur, sql, params=None):
    t0 = time.perf_counter()
    cur.execute(sql, params)
    rows = cur.fetchall()
    return (time.perf_counter() - t0) * 1000, len(rows)


def main(repeats: int) -> dict:
    out = {}
    with connect() as conn:
        some_id = fetch(conn, "relational")[0]["customer_id"].iloc[1234]
        for src in ("relational", "jsonb"):
            fetch(conn, src)  # warm cache
            full = [fetch(conn, src)[1] for _ in range(repeats)]
            one = [fetch(conn, src, some_id)[1] for _ in range(repeats)]
            with conn.cursor() as cur:
                filt = [timed(cur, FILTER_SQL[src]) for _ in range(repeats)]
                cur.execute(SIZE_SQL[src])
                size = int(cur.fetchone()[0])
            df = clean(fetch(conn, src)[0])
            X, y = df[FEATURES], df["churned"].astype(int)
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
            pipe = Pipeline([("prep", preprocessor()), ("model", RandomForestClassifier(
                n_estimators=400, max_depth=10, min_samples_leaf=5, class_weight="balanced",
                random_state=42, n_jobs=-1))])
            pipe.fit(X_tr, y_tr)
            p = pipe.predict_proba(X_te)[:, 1]
            out[src] = {
                "full_fetch_ms_median": statistics.median(full),
                "full_fetch_ms_p90": sorted(full)[int(0.9 * repeats) - 1],
                "single_lookup_ms_median": statistics.median(one),
                "filter_ms_median": statistics.median(t for t, _ in filt),
                "filter_rows": filt[0][1],
                "storage_kb": size / 1024,
                "rf_f1": f1_score(y_te, (p >= 0.5).astype(int)),
                "rf_auc": roc_auc_score(y_te, p),
            }
            print(src, {k: round(v, 3) if isinstance(v, float) else v for k, v in out[src].items()})
        with conn.cursor() as cur:
            cur.execute("EXPLAIN ANALYZE " + FILTER_SQL["jsonb"])
            out["jsonb_filter_plan"] = [r[0] for r in cur.fetchall()]
            cur.execute("EXPLAIN ANALYZE " + FILTER_SQL["relational"])
            out["relational_filter_plan"] = [r[0] for r in cur.fetchall()]
    out["repeats"] = repeats
    Path("results").mkdir(exist_ok=True)
    Path("results/benchmark.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=30)
    main(ap.parse_args().repeats)
