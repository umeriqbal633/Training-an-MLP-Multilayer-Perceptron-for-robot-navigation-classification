FROM python:3.10-slim

WORKDIR /app/dashboard

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# models mounted at /app/models, data at /app/data via compose volumes
# utils.py resolves them as ../models and ../data relative to this WORKDIR

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0"]
