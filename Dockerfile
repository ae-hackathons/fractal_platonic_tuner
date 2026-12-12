# Fractal Platonic Tuner Streamlit app for Railway. Railway builds this file when it is at the project root.
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 HF_HOME=/app/.hf HF_HUB_DISABLE_TELEMETRY=1
COPY requirements-railway.txt .
RUN pip install --no-cache-dir -r requirements-railway.txt
# Bake the language model into the image so a restart never waits on a 1.5 GB download.
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-0.6B')"
COPY .streamlit .streamlit
COPY static static
COPY streamlit_app.py mindbridge_tokens.npz ./
CMD ["sh", "-c", "streamlit run streamlit_app.py --server.port=${PORT:-8501} --server.address=0.0.0.0 --server.headless=true"]
