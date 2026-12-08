# Platewise: one container serving the API and the built web app.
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
# CPU-only PyTorch keeps the image small; one photo (four turns) takes about a second. Needs ~1.5 GB of memory.
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt ./
RUN pip install -r requirements.txt
# Bake the DINOv2 backbones into the image so the first scan isn't slow (base: the shipped model;
# small: the committed fallback and the frozen-feature head).
RUN python -c "from transformers import AutoModel, AutoImageProcessor as P; [(AutoModel.from_pretrained(m), P.from_pretrained(m)) for m in ('facebook/dinov2-base', 'facebook/dinov2-small')]"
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
# simulated history ending today, so one visitor's edits don't stay for the next; tray photos are not
# stored. A real canteen sets PLATE_DEMO=0: the menu is added once, data is kept (mount /app/data).
ENV PLATE_DEMO=1
CMD ["sh", "-c", "if [ \"$PLATE_DEMO\" = 1 ]; then export PLATE_PHOTO_DAYS=0; python -m backend.app.seed --simulate --reset; else python -m backend.app.seed; fi && uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT}"]
