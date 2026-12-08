# Platewise

An old phone above the canteen tray return estimates the grams of food left on each plate, tells stalls
which portions to cut, and checks whether the cut worked. Cutting portions stops waste being cooked at
all, which beats composting it afterwards. Built for Arbiter Hacks V1 (Theme track: Rethinking Waste).

<p>
<img src="docs/scan-result.png" width="31%" alt="Scan result on the phone: 96 g ± 13 g left, 21% of a 450 g serving">
<img src="docs/dashboard.png" width="67%" alt="Dashboard: waste by dish, one suggested change per dish, and the before/after check with a 95% range">
</p>

*Left: a scan, run on a Nutrition5k test photo (weighed 100 g; chosen as the test plate closest to 100 g,
not for accuracy: it read 96 g, and the typical error at this reading is ±13 g). Right: the dashboard on labelled simulated
history. The model numbers below are real.*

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

## Results at a glance
Tested on 502 weighed cafeteria plates the model never saw (Nutrition5k's official test split):

| How grams are estimated | Mean error per plate |
|---|---|
| Always guess the typical plate | 115 g |
| Count food pixels (classic image processing) | 69 g |
| **Platewise: DINOv2-base, fine-tuned end to end** | **25 g** |

- **15 g** on leftover-sized plates (under 150 g).
- Shown the same plate with more and with less food, it says which has more **98%** of the time.
- On test it reads leftover-sized plates about **6 g high**. A bias doesn't average out across trays, so the
  advice allows for the model's known over-read and each canteen weighs ~20 plates a week to measure its
  own gap (`scripts/check_scale.py`).
- A finding we report rather than hide: per-plate error was the wrong metric to choose a model by. On
  dish averages the simpler frozen-feature model was better. We kept the model our fixed rule chose,
  calibrated it on validation ([MODEL.md](docs/MODEL.md#finding-per-plate-error-was-the-wrong-selection-metric-dec-8)),
  then wrote a new rule around dish-average error *before* a second round of 17 candidates. It picked a
  bigger backbone (DINOv2-base) that cut the 30-plate-average error on test from 9 g to 6 g.
- Every model choice was made on validation data, never on the test plates; validation holds whole
  capture sessions, because Nutrition5k photographed each plate several times as food was added.

Full evaluation, error by plate size, the bias analysis, robustness tests and a failed experiment:
**[docs/MODEL.md](docs/MODEL.md)**.

## Quick start
```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python scripts/fetch_model.py             # the model (174 MB, checksum-checked); without it a smaller one runs
cd frontend && npm install && npm run build && cd ..
python -m backend.app.seed --simulate     # Singapore canteen menu + labelled demo history
uvicorn backend.app.main:app --port 8000  # open http://localhost:8000
```
Or with Docker: `docker build -t platewise . && docker run -p 7860:7860 platewise`. Requirements, every
setting, deploying for a real canteen, and setting one up (camera, calibration, weekly scale check):
**[docs/DEPLOY.md](docs/DEPLOY.md)**.

## Limits
One dish per photo, so a tray with plates from two stalls needs two photos. Soups and gravies
(laksa, yong tau foo soup) can't be weighed from above: the model sees the noodles and toppings, not the
broth, so a pilot should start with dry dishes or weigh soup bowls separately. Accuracy has been
measured on Nutrition5k (US cafeteria food, full plates), not yet on Singapore dishes or half-eaten plates.
A pilot should weigh about 20 plates a week on a kitchen scale to check it.

The demo dashboard runs on simulated history, labelled as such on every screen where it appears.

## Tests
```
python -m pytest -m "not slow"   # API, portion advice, calibration (72 fast tests, seconds; 74 in all)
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
`docs/model-examples.png`, the one in `docs/scan-result.png` and the per-dish test predictions in `ml/results/test_predictions.csv`, no
dataset files are redistributed here.

## Repository layout
- `ml/` – model training and evaluation (food mass estimation from a top-down photo)
- `backend/` – FastAPI service: photo upload, dish identification, leftover estimate, waste data
- `frontend/` – web app: phone capture page and operator dashboard
- `scripts/` – data download and utilities
- `models/` – the trained models: the shipped fine-tuned DINOv2-base goes in `models/base/`
  (`python scripts/fetch_model.py`, 174 MB, from a GitHub release); committed fallbacks are a fine-tuned
  DINOv2-small (45 MB, float16) and the frozen-feature head (plain weights, 8 KB)
- `docs/` – [MODEL.md](docs/MODEL.md) (full evaluation), [DEPLOY.md](docs/DEPLOY.md) (running and setup), figures
- `data/` – downloaded datasets (not committed)
