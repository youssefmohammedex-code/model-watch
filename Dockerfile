# The API, the worker and the demo page in one image. docker-compose.yml runs them with PostgreSQL.
#   docker build -t model-watch .
#   docker run -p 8000:8000 model-watch        # on its own: the demo, with a SQLite database inside the container
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 DATABASE_URL=sqlite:////data/modelwatch.db

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY modelwatch/ modelwatch/
COPY migrations/ migrations/
COPY web/ web/
COPY models/ models/

RUN useradd --create-home --uid 1000 app && mkdir /data && chown app /data
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import os, urllib.request as r; r.urlopen(f'http://localhost:{os.environ.get(\"PORT\", 8000)}/health', timeout=4)"
CMD ["sh", "-c", "python -m modelwatch setup && exec uvicorn modelwatch.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
