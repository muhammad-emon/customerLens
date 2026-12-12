# CustomerLens v2 — 1-Click Free Cloud Deployment (Hugging Face Spaces & Render)
FROM python:3.12-slim

# Create non-root user (required by Hugging Face Spaces security policy)
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /home/user/app

# Install lightweight web & ML runtime dependencies
COPY --chown=user requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
      numpy>=2.0.0 \
      pandas>=2.2.0 \
      scipy>=1.13.0 \
      scikit-learn>=1.5.0 \
      shap>=0.46.0 \
      joblib>=1.4.0 \
      fastapi>=0.115.0 \
      uvicorn>=0.30.0 \
      python-multipart>=0.0.9

# Copy application source, models, dataset, and 300-DPI figures
COPY --chown=user src ./src
COPY --chown=user app_web ./app_web
COPY --chown=user models ./models
COPY --chown=user figures ./figures
COPY --chown=user data ./data
COPY --chown=user sample_bulk_customers_test.csv ./sample_bulk_customers_test.csv

# Default port 7860 for Hugging Face Spaces; respects $PORT automatically on Render
EXPOSE 7860
CMD ["sh", "-c", "uvicorn app_web.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
