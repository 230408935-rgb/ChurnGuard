FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8000
# Load data -> train + write back -> serve dashboard
CMD ["sh", "-c", "python -m churnguard.load_data data/Telco-Customer-Churn.csv && python -m churnguard.train && python -m churnguard.benchmark && echo \"\n>>> ChurnGuard is ready: open http://localhost:8000 in your browser <<<\n\" && uvicorn churnguard.api:app --host 0.0.0.0 --port 8000 --log-level warning"]