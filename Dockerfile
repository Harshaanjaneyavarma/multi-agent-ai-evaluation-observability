FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd -m runner && mkdir /data && chown runner /data
COPY . .
USER runner
ENV TRACE_DB=/data/traces.db PYTHONDONTWRITEBYTECODE=1
CMD ["python","-m","uvicorn","api:app","--host","0.0.0.0","--port","8000"]
