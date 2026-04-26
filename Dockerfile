# ── Base image ────────────────────────────────────────────────────────────────
FROM python:3.13-slim

# ── Environment ───────────────────────────────────────────────────────────────
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    # Set HOME to /app so an arbitrary OpenShift UID can still write files
    HOME=/app \
    JUPYTER_DATA_DIR=/app/.local/share/jupyter \
    JUPYTER_RUNTIME_DIR=/app/.local/share/jupyter/runtime

# ── System dependencies ───────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        git \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory ─────────────────────────────────────────────────────────
WORKDIR /app

# ── Python dependencies ───────────────────────────────────────────────────────
COPY pyproject.toml ./

# NOTE: PyTorch is installed as CPU-only to keep the image size manageable.
#       If you need CUDA support, remove the --index-url line and replace with
#       the appropriate CUDA wheel index (e.g. https://download.pytorch.org/whl/cu124).
RUN pip install --no-cache-dir \
        jupyterlab \
        ipykernel \
        catboost>=1.2.10 \
        lightgbm>=4.6.0 \
        matplotlib>=3.10.8 \
        numpy>=2.4.4 \
        pandas>=3.0.2 \
        scikit-learn>=1.8.0 \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        "torch>=2.11.0"

# ── Application code & notebooks ─────────────────────────────────────────────
COPY main.py ./
COPY notebooks/ /app/notebooks/

# ── OpenShift compatibility ───────────────────────────────────────────────────
# OpenShift runs containers as a random UID (non-root) but always in group 0.
# Giving group 0 the same permissions as the owner lets any assigned UID work.
RUN chown -R 1001:0 /app \
    && chmod -R g=u /app

USER 1001

# ── Expose JupyterLab port ────────────────────────────────────────────────────
EXPOSE 8888

# ── Launch JupyterLab ─────────────────────────────────────────────────────────
# SECURITY NOTE: token/password auth is disabled below, which is acceptable
# when access is controlled by OpenShift network policies / Routes.
# To enable token auth, remove the --ServerApp.token and --ServerApp.password args
# and retrieve the token with: kubectl logs <pod> | grep token=
CMD ["jupyter", "lab", \
     "--ip=0.0.0.0", \
     "--port=8888", \
     "--no-browser", \
     "--notebook-dir=/app/notebooks", \
     "--ServerApp.token=''", \
     "--ServerApp.password=''"]
