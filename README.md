# Plate Waste Tracker

Photograph returned trays at a canteen, estimate how much food was left on each plate, and show canteen
operators which dishes and portion sizes create the most waste, so they can cut it at the source.

Built for Arbiter Hacks V1 (Rethinking Waste track). Work in progress.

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
- **Vision model:** `ant auth login` (or set `ANTHROPIC_API_KEY`). It then identifies the dish and gives a
  comparison estimate. Set `PLATE_VISION_LLM=off` to disable it.
- **Our model:** train it (below); the backend loads `data/models/` automatically on start.
Without either, staff pick the dish and enter the amount by hand.

Simulated trays are stored with `method = 'simulated'` and the dashboard labels them as demo data.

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
