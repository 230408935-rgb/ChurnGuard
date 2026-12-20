"""Step 6 - show model outputs from the database and score customers on demand (FastAPI).

Every number on the dashboard is read from PostgreSQL (churn.model_runs, churn.v_latest_risk).
POST /api/customers/{id}/score pulls that customer's features with SQL, scores them with the
champion model and UPSERTs the result into churn.predictions - the live two-way loop.

Run:  uvicorn churnguard.api:app --host 0.0.0.0 --port 8000
"""
import html
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi import Form

from churnguard.db import connect
from churnguard.features import FEATURES, clean, fetch
from churnguard.train import segment

app = FastAPI(title="ChurnGuard API", version="1.0")
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "champion.joblib"
_model = None


def model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise HTTPException(503, "No trained model. Run: python -m churnguard.train")
        _model = joblib.load(MODEL_PATH)
    return _model


def query(sql, params=None):
    with connect() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]


@app.get("/api/runs")
def runs():
    return query("""SELECT run_id, algorithm, data_source, accuracy, precision_score, recall, f1, roc_auc,
                    is_champion, trained_at FROM churn.model_runs ORDER BY run_id DESC""")


@app.get("/api/high-risk")
def high_risk(limit: int = 25):
    return query("""SELECT customer_id, churn_probability, risk_segment, contract, tenure_months,
                    monthly_charges, internet_service, payment_method
                    FROM churn.v_latest_risk WHERE risk_segment = 'High'
                    ORDER BY churn_probability DESC, customer_id LIMIT %s""", (limit,))


@app.get("/api/customers/{customer_id}/risk")
def customer_risk(customer_id: str):
    rows = query("SELECT * FROM churn.v_latest_risk WHERE customer_id = %s", (customer_id,))
    if not rows:
        raise HTTPException(404, "Customer not found")
    return rows[0]


@app.post("/api/customers/{customer_id}/score")
def score(customer_id: str):
    m = model()
    with connect() as conn:
        raw, _ = fetch(conn, "relational", customer_id)          # features straight from PostgreSQL
        if raw.empty:
            raise HTTPException(404, "Customer not found")
        p = float(m["pipe"].predict_proba(clean(raw)[FEATURES])[0, 1])
        with conn.cursor() as cur:                                 # write the result back
            cur.execute("""INSERT INTO churn.predictions (run_id, customer_id, churn_probability,
                           predicted_churn, risk_segment, in_test_set) VALUES (%s,%s,%s,%s,%s,FALSE)
                           ON CONFLICT (run_id, customer_id) DO UPDATE SET
                             churn_probability = EXCLUDED.churn_probability,
                             predicted_churn = EXCLUDED.predicted_churn,
                             risk_segment = EXCLUDED.risk_segment, predicted_at = now()""",
                        (m["run_id"], customer_id, round(p, 4), p >= 0.5, segment(p)))
    return {"customer_id": customer_id, "churn_probability": round(p, 4), "risk_segment": segment(p),
            "model": m["model"], "run_id": m["run_id"]}


def _table(rows, cols):
    head = "".join(f"<th>{html.escape(c)}</th>" for c in cols)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(r[c]))}</td>" for c in cols) + "</tr>" for r in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


@app.post("/score")
def score_form(customer_id: str = Form(...)):
    score(customer_id.strip())
    return RedirectResponse(f"/?scored={customer_id.strip()}", status_code=303)


@app.get("/", response_class=HTMLResponse)
def dashboard(scored: str | None = None):
    seg = query("""SELECT risk_segment, count(*) AS customers,
                   round(100.0 * avg(churned::int) FILTER (WHERE in_test_set), 1) AS test_set_churn_pct,
                   round(avg(churn_probability), 3) AS avg_probability
                   FROM churn.v_latest_risk GROUP BY 1
                   ORDER BY array_position(ARRAY['High','Medium','Low']::varchar[], risk_segment)""")
    runs_ = runs()
    for r in runs_:
        r["champion"] = "yes" if r.pop("is_champion") else ""
        r["trained_at"] = r["trained_at"].strftime("%Y-%m-%d %H:%M")
    hr = high_risk(25)
    scored_html = ""
    if scored:
        c = customer_risk(scored)
        scored_html = (f"<p class='ok'>Scored <b>{html.escape(scored)}</b>: probability "
                       f"{c['churn_probability']} &rarr; <b>{c['risk_segment']}</b> risk (saved to PostgreSQL)</p>")
    return f"""<!doctype html><html><head><meta charset='utf-8'><title>ChurnGuard</title>
<style>body{{font-family:system-ui,sans-serif;margin:32px;color:#1f2328;max-width:1100px}}
h1{{margin-bottom:4px}} .sub{{color:#57606a;margin-top:0}} table{{border-collapse:collapse;margin:8px 0 24px;width:100%}}
th,td{{border-bottom:1px solid #d0d7de;padding:6px 10px;text-align:left;font-size:14px}} th{{background:#f6f8fa}}
.ok{{background:#dafbe1;padding:8px 12px;border-radius:6px}} input,button{{font-size:14px;padding:6px 10px}}</style></head>
<body><h1>ChurnGuard</h1><p class='sub'>Customer churn risk, read live from PostgreSQL</p>
<h2>Score a customer</h2><form method='post' action='/score'><input name='customer_id' placeholder='e.g. 7590-VHVEG'>
<button>Score and save</button></form>{scored_html}
<h2>Risk segments (champion model)</h2>{_table(seg, ['risk_segment','customers','test_set_churn_pct','avg_probability'])}
<h2>Model runs</h2>{_table(runs_, ['run_id','algorithm','data_source','accuracy','precision_score','recall','f1','roc_auc','champion','trained_at'])}
<h2>Top 25 high-risk customers</h2>{_table(hr, ['customer_id','churn_probability','contract','tenure_months','monthly_charges','internet_service','payment_method'])}
</body></html>"""
