FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY config ./config
COPY models/test_models ./models/test_models
EXPOSE 8000
ENV PORT=8000
CMD ["python", "-m", "app.app"]