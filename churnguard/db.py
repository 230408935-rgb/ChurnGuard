"""Database connection helper. All settings come from environment variables (see .env.example)."""
import os
from contextlib import contextmanager

import psycopg2


def dsn() -> str:
    return (
        f"host={os.getenv('PGHOST', 'localhost')} "
        f"port={os.getenv('PGPORT', '5432')} "
        f"dbname={os.getenv('PGDATABASE', 'churndb')} "
        f"user={os.getenv('PGUSER', 'postgres')} "
        f"password={os.getenv('PGPASSWORD', 'postgres')}"
    )


@contextmanager
def connect():
    conn = psycopg2.connect(dsn(), options="-c search_path=churn")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
