FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Ollama runs on the host; point the container at it.
ENV OLLAMA_HOST=http://host.docker.internal:11434
CMD ["python", "run.py"]
