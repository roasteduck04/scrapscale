# ScrapScale: one container serving the API and the built web app.
# Works on Hugging Face Spaces (Docker), Render, Fly.io or any Docker host.
FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/app/.hf PORT=7860 TZ=Asia/Singapore
# Daily waste totals use local time: set TZ to the canteen's timezone.
RUN apt-get update && apt-get install -y --no-install-recommends tzdata && rm -rf /var/lib/apt/lists/*
# CPU-only PyTorch keeps the image small; one photo (four turns) takes about a second. Needs ~1 GB of memory.
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt ./
RUN pip install -r requirements.txt
# Bake what the models need from Hugging Face into the image, so it runs offline: the fine-tuned models
# only need their backbone's config (their weights are all in the checkpoint); the frozen-feature head,
# the last fallback, needs DINOv2-small's pretrained weights (~88 MB).
RUN python -c "from transformers import AutoConfig, AutoModel, AutoImageProcessor as P; AutoConfig.from_pretrained('facebook/dinov2-base'); AutoModel.from_pretrained('facebook/dinov2-small'); P.from_pretrained('facebook/dinov2-small')"
COPY backend/ backend/
COPY ml/ ml/
COPY models/ models/
COPY scripts/fetch_model.py scripts/
# The shipped DINOv2-base model (174 MB, a GitHub release asset; SHA-256 checked) into models/base/.
RUN python scripts/fetch_model.py
COPY --from=web /web/dist frontend/dist
RUN chmod -R a+rwX /app
EXPOSE 7860
# On start, PLATE_DEMO=1 (the default, for a public demo): a fresh copy of the Singapore menu and labelled
# simulated history ending today, so one visitor's edits and scans don't stay for the next; tray photos are
# not stored. The demo uses its own database file (data/demo.db), so even a canteen that forgets
# PLATE_DEMO=0 on a mounted volume never has its real data (data/app.db) reset. A real canteen sets PLATE_DEMO=0: the menu is added once, data is kept (mount /app/data).
ENV PLATE_DEMO=1
# The model loads in the background after start (~15 s); /api/health answers at once meanwhile.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s   CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"7860\")}/api/health', timeout=4)"
CMD ["sh", "-c", "if [ \"$PLATE_DEMO\" = 1 ]; then export PLATE_PHOTO_DAYS=0 PLATE_DB=/app/data/demo.db; python -m backend.app.seed --simulate --reset --force; else python -m backend.app.seed; fi && uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT}"]
