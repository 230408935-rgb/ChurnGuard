"""Step 1 - import the Kaggle Telco Customer Churn CSV into PostgreSQL.

This is the only place a CSV file is touched. It is loaded into the normalized
tables and, in parallel, into a JSONB document table for the structure comparison.
Every later step reads from the database, never from the CSV.

Usage:  python -m churnguard.load_data data/Telco-Customer-Churn.csv
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd
from psycopg2.extras import execute_values

from churnguard.db import connect

SCHEMA = Path(__file__).resolve().parent.parent / "db" / "schema.sql"

CONTRACTS = {"Month-to-month": 1, "One year": 2, "Two year": 3}
PAYMENTS = {
    "Electronic check": (1, False),
    "Mailed check": (2, False),
    "Bank transfer (automatic)": (3, True),
    "Credit card (automatic)": (4, True),
}
INTERNET = {"DSL": 1, "Fiber optic": 2, "No": 3}


def yes_no(v):
    """'Yes'->True, 'No'->False, 'No phone/internet service'->None (not applicable)."""
    if v == "Yes":
        return True
    if v == "No":
        return False
    return None


def main(csv_path: str) -> None:
    t0 = time.perf_counter()
    df = pd.read_csv(csv_path, dtype=str)
    df.columns = [c.strip() for c in df.columns]
    # TotalCharges is blank for customers with tenure 0 -> store NULL, not 0 or ''
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip(), errors="coerce")
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"])
    df["tenure"] = df["tenure"].astype(int)
    df = df.drop_duplicates(subset="customerID")

    customers, subs, bills, labels, docs = [], [], [], [], []
    for r in df.itertuples(index=False):
        cid = r.customerID
        customers.append((cid, r.gender, r.SeniorCitizen == "1", r.Partner == "Yes",
                          r.Dependents == "Yes", r.tenure))
        subs.append((cid, r.PhoneService == "Yes", yes_no(r.MultipleLines), INTERNET[r.InternetService],
                     yes_no(r.OnlineSecurity), yes_no(r.OnlineBackup), yes_no(r.DeviceProtection),
                     yes_no(r.TechSupport), yes_no(r.StreamingTV), yes_no(r.StreamingMovies)))
        total = None if pd.isna(r.TotalCharges) else float(r.TotalCharges)
        bills.append((cid, CONTRACTS[r.Contract], PAYMENTS[r.PaymentMethod][0], r.PaperlessBilling == "Yes",
                      float(r.MonthlyCharges), total))
        labels.append((cid, r.Churn == "Yes"))
        # Same customer as one nested JSON document (MongoDB-style design)
        doc = {
            "profile": {"gender": r.gender, "senior_citizen": r.SeniorCitizen == "1",
                        "partner": r.Partner == "Yes", "dependents": r.Dependents == "Yes",
                        "tenure_months": r.tenure},
            "services": {"phone": r.PhoneService == "Yes", "multiple_lines": yes_no(r.MultipleLines),
                         "internet": r.InternetService, "online_security": yes_no(r.OnlineSecurity),
                         "online_backup": yes_no(r.OnlineBackup), "device_protection": yes_no(r.DeviceProtection),
                         "tech_support": yes_no(r.TechSupport), "streaming_tv": yes_no(r.StreamingTV),
                         "streaming_movies": yes_no(r.StreamingMovies)},
            "billing": {"contract": r.Contract, "payment_method": r.PaymentMethod,
                        "auto_payment": PAYMENTS[r.PaymentMethod][1],
                        "paperless": r.PaperlessBilling == "Yes",
                        "monthly_charges": float(r.MonthlyCharges), "total_charges": total},
            "churned": r.Churn == "Yes",
        }
        docs.append((cid, json.dumps(doc)))

    with connect() as conn, conn.cursor() as cur:
        cur.execute(SCHEMA.read_text())
        cur.execute("SET search_path TO churn")
        execute_values(cur, "INSERT INTO contract_types VALUES %s", [(v, k) for k, v in CONTRACTS.items()])
        execute_values(cur, "INSERT INTO payment_methods VALUES %s", [(v[0], k, v[1]) for k, v in PAYMENTS.items()])
        execute_values(cur, "INSERT INTO internet_types VALUES %s", [(v, k) for k, v in INTERNET.items()])
        execute_values(cur, "INSERT INTO customers (customer_id, gender, senior_citizen, has_partner, "
                            "has_dependents, tenure_months) VALUES %s", customers, page_size=1000)
        execute_values(cur, "INSERT INTO subscriptions VALUES %s", subs, page_size=1000)
        execute_values(cur, "INSERT INTO billing_accounts VALUES %s", bills, page_size=1000)
        execute_values(cur, "INSERT INTO churn_labels VALUES %s", labels, page_size=1000)
        execute_values(cur, "INSERT INTO customer_documents VALUES %s", docs,
                       template="(%s, %s::jsonb)", page_size=1000)
        cur.execute("ANALYZE")
    print(f"Loaded {len(customers)} customers into PostgreSQL in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/Telco-Customer-Churn.csv")
