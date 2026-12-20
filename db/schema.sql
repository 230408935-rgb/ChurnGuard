-- ChurnGuard schema (PostgreSQL 16)
-- Relational (3NF) model + a JSONB document table used for the data-structure comparison.

DROP SCHEMA IF EXISTS churn CASCADE;
CREATE SCHEMA churn;
SET search_path TO churn;

-- ---------- Lookup tables (remove repeated text values; enforce valid categories) ----------
CREATE TABLE contract_types (
    contract_type_id SMALLINT PRIMARY KEY,
    name             VARCHAR(20) NOT NULL UNIQUE          -- Month-to-month, One year, Two year
);

CREATE TABLE payment_methods (
    payment_method_id SMALLINT PRIMARY KEY,
    name              VARCHAR(40) NOT NULL UNIQUE,
    is_automatic      BOOLEAN NOT NULL
);

CREATE TABLE internet_types (
    internet_type_id SMALLINT PRIMARY KEY,
    name             VARCHAR(20) NOT NULL UNIQUE           -- DSL, Fiber optic, No
);

-- ---------- Core entity ----------
CREATE TABLE customers (
    customer_id     VARCHAR(12) PRIMARY KEY,               -- e.g. 7590-VHVEG
    gender          VARCHAR(6)  NOT NULL CHECK (gender IN ('Male','Female')),
    senior_citizen  BOOLEAN     NOT NULL,
    has_partner     BOOLEAN     NOT NULL,
    has_dependents  BOOLEAN     NOT NULL,
    tenure_months   SMALLINT    NOT NULL CHECK (tenure_months >= 0),
    loaded_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 1:1 with customers: the services a customer subscribes to
CREATE TABLE subscriptions (
    customer_id        VARCHAR(12) PRIMARY KEY REFERENCES customers(customer_id) ON DELETE CASCADE,
    phone_service      BOOLEAN  NOT NULL,
    multiple_lines     BOOLEAN,                            -- NULL = no phone service
    internet_type_id   SMALLINT NOT NULL REFERENCES internet_types(internet_type_id),
    online_security    BOOLEAN,                            -- NULL = no internet service
    online_backup      BOOLEAN,
    device_protection  BOOLEAN,
    tech_support       BOOLEAN,
    streaming_tv       BOOLEAN,
    streaming_movies   BOOLEAN
);

-- 1:1 with customers: contract and billing
CREATE TABLE billing_accounts (
    customer_id        VARCHAR(12) PRIMARY KEY REFERENCES customers(customer_id) ON DELETE CASCADE,
    contract_type_id   SMALLINT NOT NULL REFERENCES contract_types(contract_type_id),
    payment_method_id  SMALLINT NOT NULL REFERENCES payment_methods(payment_method_id),
    paperless_billing  BOOLEAN  NOT NULL,
    monthly_charges    NUMERIC(8,2)  NOT NULL CHECK (monthly_charges >= 0),
    total_charges      NUMERIC(10,2)                       -- NULL for brand-new customers
);

-- Ground truth label kept apart from features (label is the target, not an attribute)
CREATE TABLE churn_labels (
    customer_id  VARCHAR(12) PRIMARY KEY REFERENCES customers(customer_id) ON DELETE CASCADE,
    churned      BOOLEAN NOT NULL
);

-- ---------- ML output tables (the "write-back" side of the two-way flow) ----------
CREATE TABLE model_runs (
    run_id          SERIAL PRIMARY KEY,
    model_name      VARCHAR(60)  NOT NULL,
    algorithm       VARCHAR(60)  NOT NULL,
    hyperparams     JSONB        NOT NULL DEFAULT '{}'::jsonb,
    data_source     VARCHAR(20)  NOT NULL,                 -- 'relational' or 'jsonb'
    train_rows      INT NOT NULL,
    test_rows       INT NOT NULL,
    accuracy        NUMERIC(6,4),
    precision_score NUMERIC(6,4),
    recall          NUMERIC(6,4),
    f1              NUMERIC(6,4),
    roc_auc         NUMERIC(6,4),
    fetch_ms        NUMERIC(10,2),
    train_ms        NUMERIC(10,2),
    is_champion     BOOLEAN NOT NULL DEFAULT FALSE,
    trained_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
-- at most one champion model at a time
CREATE UNIQUE INDEX ux_model_runs_one_champion ON model_runs (is_champion) WHERE is_champion;

CREATE TABLE predictions (
    prediction_id      BIGSERIAL PRIMARY KEY,
    run_id             INT NOT NULL REFERENCES model_runs(run_id) ON DELETE CASCADE,
    customer_id        VARCHAR(12) NOT NULL REFERENCES customers(customer_id) ON DELETE CASCADE,
    churn_probability  NUMERIC(5,4) NOT NULL CHECK (churn_probability BETWEEN 0 AND 1),
    predicted_churn    BOOLEAN NOT NULL,
    risk_segment       VARCHAR(6) NOT NULL CHECK (risk_segment IN ('Low','Medium','High')),
    in_test_set        BOOLEAN NOT NULL,
    predicted_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (run_id, customer_id)
);
CREATE INDEX ix_predictions_run_segment ON predictions (run_id, risk_segment, churn_probability DESC);
CREATE INDEX ix_predictions_customer    ON predictions (customer_id);

-- ---------- Document (JSONB) alternative used for comparison ----------
CREATE TABLE customer_documents (
    customer_id VARCHAR(12) PRIMARY KEY,
    doc         JSONB NOT NULL
);
CREATE INDEX ix_customer_documents_gin ON customer_documents USING GIN (doc jsonb_path_ops);

-- ---------- Feature view: the single SQL entry point the model reads ----------
CREATE VIEW v_customer_features AS
SELECT c.customer_id,
       c.gender, c.senior_citizen, c.has_partner, c.has_dependents, c.tenure_months,
       s.phone_service, s.multiple_lines, it.name AS internet_service,
       s.online_security, s.online_backup, s.device_protection, s.tech_support,
       s.streaming_tv, s.streaming_movies,
       ct.name AS contract, pm.name AS payment_method, pm.is_automatic AS auto_payment,
       b.paperless_billing, b.monthly_charges, b.total_charges,
       l.churned
FROM customers c
JOIN subscriptions    s  ON s.customer_id = c.customer_id
JOIN billing_accounts b  ON b.customer_id = c.customer_id
JOIN internet_types   it ON it.internet_type_id = s.internet_type_id
JOIN contract_types   ct ON ct.contract_type_id = b.contract_type_id
JOIN payment_methods  pm ON pm.payment_method_id = b.payment_method_id
LEFT JOIN churn_labels l ON l.customer_id = c.customer_id;

-- Dashboard view: latest champion prediction per customer
CREATE VIEW v_latest_risk AS
SELECT p.customer_id, p.churn_probability, p.predicted_churn, p.risk_segment, p.in_test_set,
       p.predicted_at, r.run_id, r.model_name,
       f.contract, f.tenure_months, f.monthly_charges, f.internet_service, f.payment_method, f.churned
FROM predictions p
JOIN model_runs r ON r.run_id = p.run_id AND r.is_champion
JOIN v_customer_features f ON f.customer_id = p.customer_id;
