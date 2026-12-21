FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app/src FASTEMBED_CACHE_PATH=/models HF_HOME=/models
WORKDIR /app
RUN pip install uv==0.9.0
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY web ./web
COPY results ./results
ENV PATH="/app/.venv/bin:$PATH" CHUNKS=/data/chunks_medium.jsonl
EXPOSE 8000
HEALTHCHECK --interval=20s --timeout=5s --retries=5 CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/health')"
USER 10001
CMD ["uvicorn", "liquorrag.api:app", "--host", "0.0.0.0", "--port", "8000"]
