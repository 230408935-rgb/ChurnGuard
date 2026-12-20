"""Step 2 - retrieve model data directly from PostgreSQL (no CSV export) and define preprocessing."""
import time

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Relational path: one SQL query over the 3NF tables (joins done by the view)
RELATIONAL_SQL = """
SELECT customer_id, gender, senior_citizen, has_partner, has_dependents, tenure_months,
       phone_service, multiple_lines, internet_service, online_security, online_backup,
       device_protection, tech_support, streaming_tv, streaming_movies,
       contract, payment_method, auto_payment, paperless_billing,
       monthly_charges::float8 AS monthly_charges, total_charges::float8 AS total_charges, churned
FROM churn.v_customer_features
{where}
ORDER BY customer_id
"""

# Document path: the same features extracted from nested JSONB documents
JSONB_SQL = """
SELECT customer_id,
       doc->'profile'->>'gender'                          AS gender,
       (doc->'profile'->>'senior_citizen')::boolean       AS senior_citizen,
       (doc->'profile'->>'partner')::boolean              AS has_partner,
       (doc->'profile'->>'dependents')::boolean           AS has_dependents,
       (doc->'profile'->>'tenure_months')::int            AS tenure_months,
       (doc->'services'->>'phone')::boolean               AS phone_service,
       (doc->'services'->>'multiple_lines')::boolean      AS multiple_lines,
       doc->'services'->>'internet'                       AS internet_service,
       (doc->'services'->>'online_security')::boolean     AS online_security,
       (doc->'services'->>'online_backup')::boolean       AS online_backup,
       (doc->'services'->>'device_protection')::boolean   AS device_protection,
       (doc->'services'->>'tech_support')::boolean        AS tech_support,
       (doc->'services'->>'streaming_tv')::boolean        AS streaming_tv,
       (doc->'services'->>'streaming_movies')::boolean    AS streaming_movies,
       doc->'billing'->>'contract'                        AS contract,
       doc->'billing'->>'payment_method'                  AS payment_method,
       (doc->'billing'->>'auto_payment')::boolean         AS auto_payment,
       (doc->'billing'->>'paperless')::boolean            AS paperless_billing,
       (doc->'billing'->>'monthly_charges')::float8       AS monthly_charges,
       (doc->'billing'->>'total_charges')::float8         AS total_charges,
       (doc->>'churned')::boolean                         AS churned
FROM churn.customer_documents
{where}
ORDER BY customer_id
"""

BOOL_COLS = ["senior_citizen", "has_partner", "has_dependents", "phone_service", "multiple_lines",
             "online_security", "online_backup", "device_protection", "tech_support",
             "streaming_tv", "streaming_movies", "auto_payment", "paperless_billing"]
CAT_COLS = ["gender", "internet_service", "contract", "payment_method"]
NUM_COLS = ["tenure_months", "monthly_charges", "total_charges", "avg_monthly_spend", "n_services"]
SERVICE_COLS = ["phone_service", "online_security", "online_backup", "device_protection",
                "tech_support", "streaming_tv", "streaming_movies"]


def fetch(conn, source: str = "relational", customer_id: str | None = None):
    """Run the SQL for one data source; returns (DataFrame, elapsed milliseconds)."""
    sql = RELATIONAL_SQL if source == "relational" else JSONB_SQL
    params = None
    if customer_id:
        sql, params = sql.format(where="WHERE customer_id = %s"), (customer_id,)
    else:
        sql = sql.format(where="")
    t0 = time.perf_counter()
    with conn.cursor() as cur:
        cur.execute(sql, params)
        cols = [d[0] for d in cur.description]
        rows = cur.fetchall()
    ms = (time.perf_counter() - t0) * 1000
    return pd.DataFrame(rows, columns=cols), ms


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Data preprocessing: types, not-applicable flags, missing values, derived features."""
    df = df.copy()
    # NULL booleans mean "service not applicable" (no phone / no internet) -> treat as 0 (does not have it)
    for c in BOOL_COLS:
        df[c] = df[c].fillna(False).astype(int)
    # total_charges is NULL for tenure 0 customers -> they have paid nothing yet
    df["total_charges"] = df["total_charges"].fillna(0.0)
    df["avg_monthly_spend"] = df["total_charges"] / df["tenure_months"].clip(lower=1)
    df["n_services"] = df[SERVICE_COLS].sum(axis=1) + (df["internet_service"] != "No").astype(int)
    return df


def preprocessor() -> ColumnTransformer:
    """Scaling for numbers (z-score), one-hot for categories, booleans passed through as 0/1."""
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ("bool", "passthrough", BOOL_COLS),
    ])


FEATURES = NUM_COLS + CAT_COLS + BOOL_COLS
