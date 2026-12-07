# Platewise

Photograph returned trays at a canteen, estimate how much food was left on each plate, and show canteen
operators which dishes and portion sizes create the most waste, so they can cut it at the source.

Built for Arbiter Hacks V1 (Rethinking Waste track).

![Platewise dashboard: avoidable waste by dish, suggested portion changes, and the before/after check](docs/dashboard.png)

*The dashboard runs on labelled simulated history here (see "Run it"); the model numbers below are real.*

## Repository layout
- `ml/` – model training and evaluation (food mass estimation from a top-down photo)
- `backend/` – FastAPI service: photo upload, dish identification, leftover estimate, waste data
- `frontend/` – web app: phone capture page and operator dashboard
- `scripts/` – data download and utilities
- `data/` – downloaded datasets (not committed)

## How it works
1. **Photo in.** A phone at the tray-return point photographs the plate from above.
2. **Which dish.** A vision model (Claude) matches the plate to the canteen's menu, or staff pick it.
3. **How much is left.** Our model, a DINOv2 backbone with a regression head trained on Nutrition5k's
   weighed plates, predicts the grams of food still on the plate. The vision model's estimate is stored
   next to it for comparison. Bones and shells are subtracted, so only avoidable waste counts.
4. **What to change.** The dashboard ranks dishes by waste and suggests smaller servings where at least 15%
   of the plate routinely comes back. When a portion changes, it compares waste per tray in the two weeks
   before and after, so the canteen can see if the change worked.

## Model accuracy
Grams of food on the plate, predicted from one overhead photo, on Nutrition5k's official **test split**
(502 plates never seen in training or model selection):

| Model | Mean abs. error | Median abs. error | Within 20% of true weight |
|---|---|---|---|
| Always predict the typical plate (baseline) | 114.8 g | 97.0 g | 17% |
| Frozen DINOv2-small + ridge (laptop CPU) | **34.5 g** | 19.7 g | 64% |

Leftovers are mostly small amounts, so error by plate size matters more than the average:

| True weight | Plates | Mean abs. error | Mean bias |
|---|---|---|---|
| under 50 g | 58 | 14.2 g | +12.2 g |
| 50–100 g | 95 | 18.1 g | +8.5 g |
| 100–200 g | 138 | 24.7 g | +0.8 g |
| 200–400 g | 158 | 46.3 g | +2.4 g |
| 400 g and over | 53 | 76.7 g | −43.7 g |

The model over-estimates nearly empty plates a little and under-estimates very full ones (regression to
the mean). Full numbers: [`ml/results/metrics.json`](ml/results/metrics.json).

## Run it
```
pip install -r requirements.txt
cd frontend && npm install && npm run build && cd ..
python -m backend.app.seed --simulate     # Singapore canteen menu + labelled demo history
uvicorn backend.app.main:app --port 8000  # open http://localhost:8000
```
For frontend development, run `npm run dev` in `frontend/` (proxies `/api` to port 8000) and open
port 5173; on the same Wi-Fi a phone can open the capture page at the machine's IP.

Optional:
- **Vision model:** set `ANTHROPIC_API_KEY` (or sign in with `ant auth login` and set `PLATE_VISION_LLM=on`).
  It then identifies the dish and gives a comparison estimate. Set `PLATE_VISION_LLM=off` to disable it.
- **Admin token:** set `PLATE_ADMIN_TOKEN` on a shared deployment; editing the menu and deleting trays then
  ask for it once per device. Scanning stays open so a mounted tablet needs no login.
- **Our model:** a small trained model ships in `models/` and loads automatically. Models you train
  yourself (below) go to `data/models/` and take priority.
Without a vision model, staff pick the dish from the menu.

Simulated trays are stored with `method = 'simulated'` and the dashboard labels them as demo data.

## Deploy
The `Dockerfile` builds the web app and serves everything from one container on `$PORT` (default 7860),
with CPU-only PyTorch. It seeds the menu and labelled demo history on start. Works on Hugging Face Spaces
(Docker SDK), Render or Fly.io; add `ANTHROPIC_API_KEY` as a secret to turn on dish detection.
```
docker build -t platewise . && docker run -p 7860:7860 platewise
```
A canteen needs only one old phone or tablet on a stand above the tray return, opening the capture page.

## Train the model
```
python scripts/download_nutrition5k.py --out data/nutrition5k   # ~1.45 GB, resumable
python -m ml.prepare      # clean manifest: 2,480 train / 263 val / 502 test
python -m ml.features     # frozen DINOv2 features (~7 min on a laptop CPU, faster on GPU)
python -m ml.train        # ridge / MLP heads vs a median baseline -> ml/results/metrics.json
python -m ml.finetune     # optional, GPU: fine-tune the backbone end to end
```

**No GPU?** `notebooks/finetune_gpu.ipynb` runs the fine-tune on a free Kaggle or Colab GPU. It carries its
own copy of the code and downloads the data itself. Upload it, turn on the GPU (and Internet on Kaggle),
Run all, then:
```
python scripts/import_finetune_results.py finetune_results.zip
```
The import installs the fine-tuned model only if it beats the current one on the test split.
After changing anything in `ml/`, rebuild the notebook with `python scripts/make_gpu_notebook.py`.
Accuracy is reported on Nutrition5k's official test split. Nutrition5k is US cafeteria food, so accuracy on
Singapore dishes will be lower until the model is checked against locally weighed plates.

## Tests
```
python -m pytest backend/tests
```

## Data credit
This project uses the **Nutrition5k** dataset by Google Research, released under the
[Creative Commons Attribution 4.0 licence](https://creativecommons.org/licenses/by/4.0/).
Source: https://github.com/google-research-datasets/Nutrition5k

> Thames, Q., Karpur, A., Norris, W., Xia, F., Panait, L., Weyand, T., Sim, J. (2021).
> Nutrition5k: Towards Automatic Nutritional Understanding of Generic Food. In Proceedings of the
> IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 8903–8911.

We use the overhead RGB images and per-dish total mass (grams). No dataset files are redistributed here.
