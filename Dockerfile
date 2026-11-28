# Build:  1) python -m src.export_onnx --run outputs/<run> --out model
#         2) docker build -t bird-api .
# Run:    docker run -p 8000:8000 bird-api   ->  http://localhost:8000/docs  and  /ui
FROM python:3.11-slim
WORKDIR /app
COPY requirements-deploy.txt .
RUN pip install --no-cache-dir --default-timeout=120 --retries 5 -r requirements-deploy.txt
COPY src ./src
COPY api ./api
COPY app ./app
COPY model ./model
ENV MODEL_DIR=model
EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
