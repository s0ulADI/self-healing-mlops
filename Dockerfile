FROM python:3.11-slim

# libgomp1: OpenMP runtime for XGBoost. curl: container healthchecks.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# The installed package lives in site-packages, so the project root must be set explicitly.
ENV PROJECT_ROOT=/app \
    PYTHONUNBUFFERED=1

# Dependencies only, against an empty package: this layer survives source changes.
COPY pyproject.toml ./
RUN mkdir src && touch src/__init__.py && pip install --no-cache-dir .

COPY src/ ./src/
RUN pip install --no-cache-dir --no-deps --force-reinstall .

EXPOSE 8000

# One worker: the prediction log lock and the loaded model belong to a single process.
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
