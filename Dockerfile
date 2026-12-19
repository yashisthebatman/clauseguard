FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
COPY eval ./eval
COPY frontend ./frontend
COPY data ./data
RUN pip install --no-cache-dir -e ".[pdf]"
EXPOSE 8000
CMD ["uvicorn", "clauseguard.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
