FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt \
    && addgroup --system api \
    && adduser --system --ingroup api --no-create-home api \
    && chown api:api /app

COPY main.py routes.py schemas.py ridge.py ridge_features.py database.py auth.py alembic.ini ./
COPY migrations/ ./migrations/
USER api
EXPOSE 8000

CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
