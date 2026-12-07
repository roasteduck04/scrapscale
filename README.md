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
- `models/` – the trained models the app ships with: the fine-tuned network (45 MB, float16) and the
  small frozen-feature head it falls back to (plain weights, 8 KB)
- `data/` – downloaded datasets (not committed)

## How it works
1. **Photo in.** A phone at the tray-return point photographs the plate from above.
2. **Which dish.** Staff pick the dish (one tap). Optionally a vision model (Claude) matches the plate to
   the menu; that path is tested against a mock server only, as it needs an API key.
3. **How much is left.** Our model predicts the grams of food still on the plate, shown with its typical
   error. It's a DINOv2 backbone with a regression head, trained on Nutrition5k's weighed plates.
   Bones and shells are subtracted, so only avoidable waste counts.
4. **What to change.** The dashboard ranks dishes by waste. Where at least 15% of the serving routinely
   comes back, it suggests a serving that still covers 85% of diners (the rest get a free top-up). It
   counts as saved only food that would actually have been binned. Where many diners eat much less, it
   suggests adding a small serving instead. Staff can tag what is mostly left (rice, noodles, vegetables,
   meat, sides), so the advice can name the part and how much: "mostly rice comes back: serve about 30 g
   less rice by default, more on request" (half the median amount left on those plates).
5. **Did it work?** After a portion change or a new small serving, it compares waste per tray in the two
   weeks before and after against the dishes that didn't change. That way a canteen-wide shift isn't
   credited to the change.

## Model accuracy
Grams of food on the plate, predicted from one overhead photo, on Nutrition5k's official **test split**
(502 plates never used for training or model selection; 5 of the split's 507 plates fall outside the
10–1,500 g range we train on and are left out, the same filter as for training). The app predicts each photo at all four quarter
turns and averages them (so the way the phone is held doesn't matter); that is what's scored here.

| Model | Mean abs. error | Median abs. error | Within 20% of true weight |
|---|---|---|---|
| Always predict the typical plate (baseline) | 114.8 g | 97.0 g | 17% |
| Frozen DINOv2-small + ridge, single view | 33.4 g | 19.9 g | 62% |
| Same, averaged over four turns | 31.9 g | 19.7 g | 65% |
| **DINOv2-small fine-tuned end to end, four turns (what the app runs)** | **26.3 g** | 17.5 g | 75% |

The fine-tuned model was trained on a free Kaggle T4 GPU (15 epochs, about 12 minutes) and installed
because it beat the frozen model on the **validation** split (26.2 g vs 34.7 g), a rule fixed before we
saw its test score.

![Model estimate vs weighed grams on 502 test photos, and average error by plate weight](docs/model-accuracy.png)

![Eight test plates from small to large, each with its weighed and estimated grams](docs/model-examples.png)

Leftovers are smaller than full meals, so error by plate size matters more than the overall average:

| True weight | Plates | Mean abs. error | Mean bias |
|---|---|---|---|
| under 50 g | 58 | 12.8 g | +11.0 g |
| 50–100 g | 95 | 14.8 g | +9.7 g |
| 100–200 g | 138 | 21.1 g | +5.8 g |
| 200–400 g | 158 | 31.2 g | +1.8 g |
| 400 g and over | 53 | 60.4 g | −47.4 g |

(Fine-tuned model, as the app runs it. The frozen model's table is in `metrics.json`.)

- **Leftover-sized plates (under 150 g, n = 234):** 16.4 g mean error per plate (frozen model: 18.0 g).
- **What a portion decision rests on:** the dashboard works on averages per dish. Averaged over 30 such
  test plates, the error of the mean is about **9 g**. Random errors cancel, but a bias doesn't: the
  fine-tuned model over-reads small plates by about +9 g (the frozen one by +5 g, giving 6 g). So it is
  better per plate and slightly worse on averages, and the dashboard over-counts waste a little. The
  pilot's weekly scale checks measure that bias on local food, and it can then be subtracted. Same-dish
  trays also share some error, so treat these as best cases.
- **Regression to the mean:** the model over-estimates nearly empty plates and under-estimates very full
  ones. Nutrition5k has no empty plates, so an empty plate still reads as some grams. Two guards: a
  **Clean plate** button (pick the dish, one tap, no photo needed) records exactly zero, and the one-time
  calibration records what the model reads for the site's empty plate. Readings close to it get a
  "looks clean, record zero?" prompt.

Full numbers: [`ml/results/metrics.json`](ml/results/metrics.json); every test prediction:
[`ml/results/test_predictions.csv`](ml/results/test_predictions.csv) (`python scripts/make_figures.py`).

### Robustness: same plate, different photo
We re-photographed 100 test plates synthetically and measured how much the fine-tuned model's estimate
moves (mean change from the original photo's estimate; `python -m ml.robustness`). The same food should
get the same grams.

| Change to the photo | Single view | + four-turn average | + one-time camera calibration |
|---|---|---|---|
| Phone turned 90° | 6% | **0%** | 1% |
| Camera further away (plate at 0.6× size) | 52% | 52% | **2%** |
| Camera 1.5× closer (plate edges cut off) | 71% | 73% | 69% |
| Photo saved as JPEG (quality 75) | 1% | 1% | 1% |
| Lighting 20% darker | 2% | 1% | 4% |

(The frozen-feature model, before fine-tuning, moved more with JPEG (6%) and a turned phone (13%), and
calibration brought its far-camera case to 5%; see the git history of `metrics.json`.)

- **Phone orientation:** handled by design. The app averages the four turns, so a turned photo gives the
  same average by construction; the 0% is a check that this works, not a finding about the model.
- **Camera height:** handled by the one-time calibration (`scripts/calibrate_camera.py`). It scales the
  photo so the site's standard plate looks the size plates do in the training photos. In this test the
  calibration is measured the way a site does it, against the fixed training reference with no access to
  the original photos, but from the median plate across the 100 shots; one empty plate at a real site
  will be noisier. (The 1% on a turned phone is the calibration seeing a rotated, non-square photo
  slightly differently.)
- **Compression and lighting:** a JPEG upload moves the estimate about 1%, well inside the model's
  typical error. Darker lighting barely moves the model (1–2%), but the plate finder used by calibration
  sees a darker plate as a slightly different size (4%), so calibrate under the canteen's normal lighting.
- **Camera too close:** this still fails, because part of the plate is outside the photo. The setup guide
  and the calibration script both say to fit the whole plate in frame.

### An experiment that didn't work
Cropping every photo to its own plate (`--crop plate`) should remove camera distance. Instead it almost
doubled the test error (34.5 g to 64.5 g, measured on the earlier single-view model, before turn
augmentation). Plates and bowls differ in size, so how big the food looks to a
fixed camera is real information. We kept the fixed camera and calibrate it once per site instead.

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
- **Our model:** the fine-tuned model ships in `models/` (45 MB) and loads automatically (it falls back
  to the 8 KB frozen-feature head). The DINOv2-small architecture (~88 MB) downloads from Hugging Face
  on first run. Models you train yourself (below) go to `data/models/` and take priority.
Without a vision model, staff pick the dish from the menu.

Simulated trays are stored with `method = 'simulated'` and the dashboard labels them as demo data.

## Deploy
The `Dockerfile` builds the web app and serves everything from one container on `$PORT` (default 7860),
with CPU-only PyTorch. It seeds the menu and labelled demo history on start. Works on Hugging Face Spaces
(Docker SDK), Render or Fly.io; add `ANTHROPIC_API_KEY` as a secret to turn on dish detection.
```
docker build -t platewise . && docker run -p 7860:7860 platewise
```
## Setting up at a canteen
1. **Camera:** an old phone or tablet on a stand above the tray return, pointing straight down, high enough
   that a whole plate fits with a small border. Open the capture page in its browser.
2. **Calibrate once:** photograph the canteen's standard plate empty from that stand, then run
   `python scripts/calibrate_camera.py empty.jpg` and set the `PLATE_CAMERA_ZOOM` and `PLATE_EMPTY_G` it
   prints. The first matches the camera's framing to the training photos; the second is what the model
   reads for the empty plate, used to flag possible clean plates. Re-run it if the stand moves.
3. **Menu:** enter each dish's standard serving and any inedible weight (bones, shells) on the Menu page.
4. **Scan:** for each returned plate, pick the dish and tap **Analyse tray**, or **Clean plate** if nothing is
   left (recorded as exactly zero, no photo needed). Optionally tap what's mostly left.

**You don't need every tray.** Portion decisions rest on per-dish averages, and the error of an average
shrinks quickly with more trays (see *Model accuracy*). About 30 trays per dish per week is enough for a
decision, so one person can scan in quiet moments rather than at the peak. Savings on the dashboard count
scanned trays only, so with sampling the real saving is larger.

**Limits:** one dish per photo, so a tray with plates from two stalls needs two photos. Accuracy has been
measured on Nutrition5k (US cafeteria food, full plates), not yet on Singapore dishes or half-eaten plates.
A pilot should weigh about 20 plates a week on a kitchen scale to check it.

## Train the model
```
python scripts/download_nutrition5k.py --out data/nutrition5k   # ~1.45 GB, resumable
python -m ml.prepare      # clean manifest: 2,480 train / 263 val / 502 test
python -m ml.features --tta --rotations   # frozen DINOv2 features of each photo, flipped and turned
                                          # (~45 min on a laptop CPU, a few minutes on a GPU)
python -m ml.train        # ridge / MLP heads vs a median baseline -> ml/results/metrics.json
python -m ml.robustness   # same plate photographed differently: how much does the estimate move?
python -m ml.finetune     # optional, GPU: fine-tune the backbone end to end
```

**No GPU?** `notebooks/finetune_gpu.ipynb` runs the fine-tune on a free Kaggle or Colab GPU. It carries its
own copy of the code and downloads the data itself. Upload it, turn on the GPU (and Internet on Kaggle),
Run all, then:
```
python scripts/import_finetune_results.py finetune_results.zip
```
The import installs the fine-tuned model only if it beats the current one on the validation split (the
test split is only reported, never used to choose).
After changing anything in `ml/`, rebuild the notebook with `python scripts/make_gpu_notebook.py`.
Accuracy is reported on Nutrition5k's official test split. Nutrition5k is US cafeteria food, so accuracy on
Singapore dishes will be lower until the model is checked against locally weighed plates.

## Tests
```
python -m pytest -m "not slow"   # API, portion advice, calibration (47 tests, seconds)
python -m pytest                 # also runs the shipped model on a photo (downloads DINOv2 once)
```
GitHub Actions runs both, builds the web app, and builds and health-checks the Docker image on every push.

## Data credit
This project uses the **Nutrition5k** dataset by Google Research, released under the
[Creative Commons Attribution 4.0 licence](https://creativecommons.org/licenses/by/4.0/).
Source: https://github.com/google-research-datasets/Nutrition5k

> Thames, Q., Karpur, A., Norris, W., Xia, F., Panait, L., Weyand, T., Sim, J. (2021).
> Nutrition5k: Towards Automatic Nutritional Understanding of Generic Food. In Proceedings of the
> IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 8903–8911.

We use the overhead RGB images and per-dish total mass (grams). Apart from the eight example photos in
`docs/model-examples.png` and the per-dish test predictions in `ml/results/test_predictions.csv`, no
dataset files are redistributed here.
