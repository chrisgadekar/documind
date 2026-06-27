FROM python:3.12-slim

# System libs needed by OCR (opencv via rapidocr) and PDF rendering
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY static ./static
COPY samples ./samples

EXPOSE 8000

# Override LLM via env (defaults to Ollama at OLLAMA_HOST). For a public deploy
# without a GPU, set LLM_PROVIDER=openai_compatible + OPENAI_API_KEY (e.g. Groq).
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
