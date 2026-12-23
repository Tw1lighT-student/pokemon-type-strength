FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

# В образ попадает только код. Папка data/ подключается как volume при запуске.
COPY src/ ./src/

CMD ["python", "src/clean.py"]
