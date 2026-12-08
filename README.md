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
| Always predict the typical plate (baseline) | 115.0 g | 96.5 g | 18% |
| Count food pixels: classic image processing, no learned features (`ml/pixel_baseline.py`) | 69.1 g | 48.7 g | 34% |
| Frozen DINOv2-small + ridge, single view | 33.4 g | 21.1 g | 64% |
| Same, averaged over four turns | 32.2 g | 20.6 g | 65% |
| **DINOv2-small fine-tuned end to end, four turns (what the app runs)** | **27.9 g** | 18.7 g | 70% |

The fine-tuned model was trained on a free Kaggle T4 GPU (15 epochs, about 13 minutes per run). Rules
fixed before looking at test scores: of three training runs (seeds), keep the one with the lowest
validation error; install it only if it beats the frozen model on validation, scored the way the app runs
it. It did (29.4 g vs 34.4 g). On test, the three runs scored 27.0, 27.4 and 28.5 g (single view); the
rule picked the 28.5 g one, and we kept it rather than choose by test score.

- **Is the gain real?** On the same 502 test plates the fine-tuned model's mean error is **4.3 g lower**
  (95% interval 1.7 to 7.0 g, paired bootstrap over plates; `python -m ml.compare`). It is closer to the
  scale on 56% of plates, so it is a modest, consistent gain, not a different class of model.
- **Validation is grouped by capture session.** Nutrition5k dish ids are timestamps, and plates were
  built one ingredient at a time, so neighbouring dishes are often the same plate with one more item. A
  random split put 86% of validation dishes within a minute of a training dish (validation looked
  easier than it is). Validation now takes whole capture sessions: 0% are that close (test: 3.8%).

![Model estimate vs weighed grams on 502 test photos, and average error by plate weight](docs/model-accuracy.png)

![Eight test plates from small to large, each with its weighed and estimated grams](docs/model-examples.png)

Leftovers are smaller than full meals, so error by plate size matters more than the overall average:

| True weight | Plates | Mean abs. error | Mean bias |
|---|---|---|---|
| under 50 g | 58 | 13.9 g | +13.0 g |
| 50–100 g | 95 | 17.0 g | +14.0 g |
| 100–200 g | 138 | 22.3 g | +13.7 g |
| 200–400 g | 158 | 34.8 g | +15.2 g |
| 400 g and over | 53 | 56.4 g | −17.5 g |

(Fine-tuned model, as the app runs it. The frozen model's table is in `metrics.json`.)

- **Can it tell more from less on the same plate?** That is the leftover question (what was served vs
  what came back). Nutrition5k photographed each plate as ingredients were added, so consecutive test
  photos are often the same plate with more on it. On 352 such pairs the fine-tuned model got the
  direction of the change right **97%** of the time (frozen: 95%), and the change in grams correlates
  0.92 with the weighed change (error on the change 25 g; median change 74 g). Food was added here, not
  eaten, so it's the same question run backwards (`python -m ml.pairs`).
- **Leftover-sized plates (under 150 g, n = 234):** 18.1 g mean error per plate, no better than the frozen
  model (18.3 g). The fine-tuned model's gain is on larger plates.
- **What a portion decision rests on:** the dashboard works on averages per dish, where random errors
  cancel and a bias doesn't. On test, the fine-tuned model over-reads plates under 400 g by about
  **+14 g** (+13 g on those under 150 g); on validation it didn't (+1 g mean, +3% median), so this is a shift between capture
  sessions, not something we could have tuned away without peeking at test. Averaged over 30
  leftover-sized plates its error is **13 g**, against **6 g** for the frozen model (bias +5 g). So: better
  per plate, worse on dish averages for this test set. We kept the rule we set in advance and report both.
- **The pilot's fix for bias: a weekly scale check.** Weigh about 20 plates, photograph them, and run
  `python scripts/check_scale.py weighed.csv`. It fits one correction factor (median of weighed ÷
  predicted) and recommends `PLATE_GRAMS_FACTOR` only when the bias is clear (its 95% interval excludes
  1.0). Simulated on the test split (`python -m ml.scale_check`: fit on 20 random plates, score the other
  482, 1,000 times), it lowers the 30-plate average error from 13 g to 10 g on average (9 g with 40
  plates). Read that as a best case: with 20 plates the bias is clear enough to act on in only 38% of
  simulated weeks (64% with 40), and the simulation fits and scores on the same kind of plates, which a
  real canteen won't match. When it acted here it never made the averages worse; on the frozen model,
  which has little bias, it rarely acts (6% of weeks). It also can't
  remove all of it: the over-read on small plates is a near-constant number of grams, not a percentage.
  Its main value is measuring the local gap; the weighed plates are then training data for a local model,
  which is the real fix.
- **What the app shows:** each estimate carries the model's typical error *at that reading* on test
  plates ("42 g ± 9 g"), and where the model tended to read high at that reading (by 6–18 g below 400 g)
  it says so. Once a site sets `PLATE_GRAMS_FACTOR`, that note is replaced by the site's own correction.
- **Regression to the mean:** the model over-estimates nearly empty plates and under-estimates very full
  ones. Nutrition5k has no empty plates, so an empty plate still reads as some grams. Two guards: a
  **Clean plate** button (pick the dish, one tap, no photo needed) records exactly zero, and the one-time
  calibration records what the model reads for the site's empty plate. Readings close to it get a
  "looks clean, record zero?" prompt.

Full numbers: [`ml/results/metrics.json`](ml/results/metrics.json); every test prediction:
[`ml/results/test_predictions.csv`](ml/results/test_predictions.csv) (`python scripts/make_figures.py`), and
both models side by side in [`ml/results/test_predictions_both.csv`](ml/results/test_predictions_both.csv)
(`python -m ml.compare`). The fine-tune log, all three runs: [`ml/results/finetune_log.txt`](ml/results/finetune_log.txt)
(its validation numbers are single view; the 29.4 g above is the four-turn score).

### Robustness: same plate, different photo
We re-photographed 100 test plates synthetically and measured how much the fine-tuned model's estimate
moves (mean change from the original photo's estimate; `python -m ml.robustness`). The same food should
get the same grams.

| Change to the photo | Single view | + four-turn average | + one-time camera calibration |
|---|---|---|---|
| Phone turned 90° | 7% | **0%** | 1% |
| Camera further away (plate at 0.6× size) | 56% | 56% | **3%** |
| Camera 1.5× closer (plate edges cut off) | 83% | 84% | 73% |
| Photo saved as JPEG (quality 75) | 1% | 1% | 2% |
| Lighting 20% darker | 2% | 1% | 5% |

(The frozen-feature model moved more with JPEG (4.5%) and a turned phone (13%), and calibration brought
its far-camera case to 5%: `robustness_frozen` in `metrics.json`.)

- **Phone orientation:** handled by design. The app averages the four turns, so a turned photo gives the
  same average by construction; the 0% is a check that this works, not a finding about the model.
- **Camera height:** the one-time calibration (`scripts/calibrate_camera.py`) scales the photo so the
  site's standard plate looks the size plates do in the training photos. Treat the 3% as an upper bound
  on how well this can work, not a field result: the "further away" photo here is a digital shrink, which
  zooming back almost exactly undoes (a real camera also changes perspective and sharpness), and the
  calibration used the median plate across the 100 shots, where a site has one empty-plate photo. (The 1% on a turned phone is the calibration seeing a rotated, non-square photo
  slightly differently.)
- **Compression and lighting:** a JPEG upload moves the estimate about 1%, well inside the model's
  typical error. Darker lighting barely moves the model (1–2%), but the plate finder used by calibration
  sees a darker plate as a slightly different size (5%), so calibrate under the canteen's normal lighting.
- **Camera too close:** this still fails, because part of the plate is outside the photo. The setup guide
  and the calibration script both say to fit the whole plate in frame.

### An experiment that didn't work
Cropping every photo to its own plate (`--crop plate`) should remove camera distance. Instead it almost
doubled the test error (34.5 g to 64.5 g, measured on the earlier single-view model, before turn
augmentation). It was just as clearly worse on validation (58.2 g vs 35.8 g), so dropping it didn't rest
on the test split. Plates and bowls differ in size, so how big the food looks to a
fixed camera is real information. We kept the fixed camera and calibrate it once per site instead.

## Run it
Needs Python 3.10+ (tested on 3.12), Node 18+ and internet access on the first run (the DINOv2
architecture, ~88 MB, downloads from Hugging Face the first time the model loads).
```
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # CPU build: avoids ~2.5 GB of CUDA wheels
pip install -r requirements.txt
cd frontend && npm install && npm run build && cd ..
python -m backend.app.seed --simulate     # demo: Singapore menu + labelled simulated history
# python -m backend.app.seed              # a real canteen: the menu only (then edit it on the Menu page)
uvicorn backend.app.main:app --port 8000  # open http://localhost:8000
```
The first scan (or `/api/health`) loads the model, which takes a few seconds. For frontend development,
run `npm run dev` in `frontend/` (proxies `/api` to port 8000) and open port 5173; on the same Wi-Fi a
phone can open the capture page at the machine's IP.

The fine-tuned model ships in `models/` (45 MB) and loads automatically (it falls back to the 8 KB
frozen-feature head). Models you train yourself (below) go to `data/models/` and take priority. Without a
vision model, staff pick the dish from the menu. Simulated trays are stored with `method = 'simulated'`
and the dashboard labels them as demo data.

### Settings (environment variables, all optional)
| Variable | Default | What it does |
|---|---|---|
| `PLATE_ADMIN_TOKEN` | unset (open) | Needed to edit the menu, delete trays, and open the tray log and its photos. Set it on any shared deployment; each device asks for it once. |
| `PLATE_SCAN_TOKEN` | unset (open) | Needed to record trays. Set up the mounted phone once by opening `/#/capture?key=<token>`. |
| `PLATE_PHOTO_DAYS` | 30 | Days tray photos are kept (to check estimates), then deleted; the grams stay. `0` = never store photos. |
| `PLATE_CAMERA_ZOOM` | 1.0 | Camera calibration, from `scripts/calibrate_camera.py`. |
| `PLATE_EMPTY_G` | unset | What the model reads for this site's empty plate (also from the calibration); readings near it offer "record as clean". |
| `PLATE_GRAMS_FACTOR` | 1.0 | Site scale correction, from `scripts/check_scale.py`. |
| `PLATE_FOOD_COST_PER_KG` | unset | Average ingredient cost per kg of cooked food; savings are then also shown in dollars. |
| `PLATE_DEMO` | 1 (Docker only) | `1`: on every start, reset to the menu plus simulated history, photos off. `0`: a real canteen, data kept. |
| `ANTHROPIC_API_KEY` | unset | Turns on the vision model (dish detection and a comparison estimate). Or `ant auth login` with `PLATE_VISION_LLM=on`. |
| `PLATE_VISION_LLM` | auto | `on` / `off` / `auto` (on when an API key is set). |
| `PLATE_VISION_SAMPLE` | 0.1 | When the dish is picked by hand, the share of trays also sent to the vision model for comparison (it takes seconds). |
| `PLATE_DB`, `PLATE_UPLOADS`, `PLATE_MODEL_DIR` | `data/…`, `models/` | Where the database, photos and model live. |
| `PLATE_CORS` | localhost:5173 | Allowed origins for the dev frontend. |

Photo links carry a per-photo signature when an admin token is set, so they work in the tray log without
exposing the token. Photos show plates, not people: mount the camera so diners' faces are out of frame.

## Deploy
The `Dockerfile` builds the web app and serves everything from one container on `$PORT` (default 7860),
with CPU-only PyTorch. Works on Hugging Face Spaces (Docker SDK), Render or Fly.io.

A public demo (resets on every start, no photos stored):
```
docker build -t platewise . && docker run -p 7860:7860 platewise
```
A real canteen (menu only, data kept in a volume, editing and scanning protected):
```
docker run -p 7860:7860 -e PLATE_DEMO=0 -e PLATE_ADMIN_TOKEN=<long random> -e PLATE_SCAN_TOKEN=<another> \
  -v platewise-data:/app/data platewise
```
Without the `-v` volume, all trays are lost when the container restarts.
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
5. **Weekly scale check:** weigh about 20 returned plates on a kitchen scale (food only), photograph each
   from the stand, list them in a CSV (`photo,weighed_g`) and run `python scripts/check_scale.py weighed.csv`.
   It shows how far off the model is at this site and, if the bias is clear, the `PLATE_GRAMS_FACTOR` to set.

**You don't need every tray.** Portion decisions rest on per-dish averages, and the error of an average
shrinks quickly with more trays, as long as the weekly scale check keeps bias in view (see *Model accuracy*).
The dashboard gives advice once a dish has 30 trays at its current serving, and the scan page shows each
dish's count for the week ("12/30"), so one person can scan in quiet moments rather than at the peak. The
scan page keeps the last dish picked, so a run of plates from one stall is: open camera, shoot, Analyse.
Savings on the dashboard count scanned trays only, so with sampling the real saving is larger.

**How the advice guards against the model's bias.** The model tends to read plates a little high (see
*Model accuracy*), which would make diners look as if they ate less and push cuts too deep. So advice is
computed as if every reading were high by the model's known over-read at that reading, and the new serving
is set from the upper end of the 85th percentile's sampling range. A cut that only exists without that
allowance is listed as "not suggested yet: weigh a few plates first". Each dish gets one card: the option
that saves most leads, and any other option (a small serving instead of a cut) is folded under it.

**Limits:** one dish per photo, so a tray with plates from two stalls needs two photos. Soups and gravies
(laksa, yong tau foo soup) can't be weighed from above: the model sees the noodles and toppings, not the
broth, so a pilot should start with dry dishes or weigh soup bowls separately. Accuracy has been
measured on Nutrition5k (US cafeteria food, full plates), not yet on Singapore dishes or half-eaten plates.
A pilot should weigh about 20 plates a week on a kitchen scale to check it.

## Train the model
```
python scripts/download_nutrition5k.py --out data/nutrition5k   # ~1.45 GB, resumable
python -m ml.prepare      # clean manifest: 2,467 train / 276 val / 502 test
python -m ml.features --tta --rotations   # frozen DINOv2 features of each photo, flipped and turned
                                          # (~45 min on a laptop CPU, a few minutes on a GPU)
python -m ml.train        # ridge / MLP heads vs a median baseline -> ml/results/metrics.json
python -m ml.robustness   # same plate photographed differently: how much does the estimate move?
python -m ml.compare      # frozen vs fine-tuned on the same test plates, paired bootstrap
python -m ml.pairs        # same plate, more vs less food: does the estimate move the right way?
python -m ml.pixel_baseline   # classic food-pixel counting, for comparison
python -m ml.scale_check  # simulate the weekly scale check on the test split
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
python -m pytest -m "not slow"   # API, portion advice, calibration (67 tests, seconds)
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
