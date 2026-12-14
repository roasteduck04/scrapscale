# Platewise

An old phone above the canteen tray return estimates the grams of food left on each plate, tells stalls
which portions to cut, and checks whether the cut worked. Cutting portions stops waste being cooked at
all, which beats composting it afterwards. Built for Arbiter Hacks V1 (Theme track: Rethinking Waste).

**Why it matters:** university canteens bin about 143 g of food per meal (9,192 weighed meals; Qian et al.
2022). For one canteen serving 1,000 plates a day, a 20% cut on the dishes that carry a third of that
waste avoids about **2.9 tonnes of food and 4.6 tonnes CO₂e a year** (S$11,000 at an example S$4/kg).
Success is measured the same way in a pilot: waste per tray on changed dishes against unchanged ones,
confirmed by 20 plates a week on a kitchen scale ([pilot plan](#pilot-plan)).

<p>
<img src="docs/scan-result.png" width="31%" alt="Scan result on the phone: 86 g left, likely 68–108 g, 19% of a 450 g serving">
<img src="docs/dashboard.png" width="67%" alt="Dashboard: waste by dish, one suggested change per dish, and the before/after check with a 95% range">
</p>

*Left: a scan, run on a Nutrition5k test photo (weighed 100 g; chosen as the test plate closest to 100 g,
not for accuracy: it read 86 g; the 80% range shown is 68–108 g). Right: the dashboard on labelled simulated
history. The model numbers below are real.*

## How it works
1. **Photo in.** A phone at the tray-return point photographs the plate from above.
2. **Which dish.** Staff pick the dish (one tap). Optionally a vision model (Claude) matches the plate to
   the menu; that path is tested against a mock server only, as it needs an API key.
3. **How much is left.** Our model predicts the grams of food still on the plate, with the range the true
   amount falls in 4 times in 5 (it held for 80.5% of test plates). It's a DINOv2 backbone with a
   regression head, trained on Nutrition5k's weighed plates. A second small model, trained on the same
   backbone's features, checks the framing first: a photo taken too close, too far or off centre gets
   "retake?" instead of a wrong reading. Bones and shells are subtracted, so only avoidable waste counts.
4. **What to change.** The dashboard ranks dishes by waste. Where at least 15% of the serving routinely
   comes back, it suggests a serving that still covers 85% of diners (the rest get a free top-up). It
   counts as saved only food that would actually have been binned. Where many diners eat much less, it
   suggests adding a small serving instead. Staff can tag what is mostly left (rice, noodles, vegetables,
   meat, sides), so the advice can name the part and how much: "mostly rice comes back: serve about 30 g
   less rice by default, more on request" (half the median amount left on those plates).
5. **Did it work?** After a portion change or a new small serving, it compares waste per tray in the two
   weeks before and after against the dishes that didn't change. That way a canteen-wide shift isn't
   credited to the change.
6. **Tuned to the canteen, in the app.** Staff type the kitchen scale's grams for ~20 scanned plates a
   week; the **Setup** page adds them up, says how far off the model reads at this canteen, and corrects
   it with one tap once the bias is clear. The same page retrains the framing check on the stand's own
   photos with one button, and keeps count of how often it still warns on photos staff judged fine.
   ([screenshot](docs/setup.png): a test copy of the app fed one after-meal photo of each of the Food Waste
   Dataset's 16 plates with its weighed grams. It reads them about 7 g high, but 11 plates in the leftover
   range can't yet tell that from chance, so it suggests no correction and says how many more plates it
   needs. With every photo of those plates, the same rule finds the bias: see
   [MODEL.md](docs/MODEL.md#on-real-leftovers-weighed-by-other-teams).)

## Results at a glance
Tested on 502 weighed cafeteria plates the model never saw (Nutrition5k's official test split):

| How grams are estimated | Mean error per plate |
|---|---|
| Always guess the typical plate | 115 g |
| Count food pixels (classic image processing) | 69 g |
| The dataset authors' depth-camera model (Thames et al. 2021, same test dishes) | 29 g |
| **Platewise: DINOv2-base, fine-tuned end to end, from an ordinary photo** | **25 g** |

- **15 g** on leftover-sized plates (under 150 g).
- **On real leftovers it never trained on** (a German care-home kitchen's after-meal photos from above,
  weighed by that team; 16 meals, 375 photos): **20 g** per photo (no model: 49 g), **15 g** after a scale
  check on the other meals; weighing 5 meals fixed most of the bias. From a 45° angle on single small
  items it is barely better than a constant guess, which is why it needs the overhead stand
  ([details](docs/MODEL.md#on-real-leftovers-weighed-by-other-teams)).
- Shown the same plate with more and with less food, it says which has more **98%** of the time.
- On test it reads leftover-sized plates about **6 g high** (3.6 g without two plates whose dataset label
  is plainly wrong). A bias doesn't average out across trays, so each canteen weighs ~20 plates a week and
  the scale check on the app's Setup page adds them up: about 100 plates pin a site's bias to ±3 g, and one
  button applies the correction.
- Picked from 17 candidates by a rule written before any result, on validation data only
  ([how the model was chosen](docs/MODEL.md#how-the-model-was-chosen)).
- Where it fails, with photos: dense heaped food reads low, food in deep bowls and leafy food read high
  ([docs/MODEL.md](docs/MODEL.md#where-it-fails)).

Full evaluation, error by plate size, the bias analysis, robustness tests, what mattered and what didn't:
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

## Pilot plan
How we'd run it at one NTU tray return, and how we'd know it worked:

| Weeks | What happens | Who |
|---|---|---|
| 1–2 | Scan at least 30 plates per dish a week; weigh 20 of them on a kitchen scale and type the grams in | Canteen staff |
| 3 | Setup page: apply the scale correction once it's clear, retrain the framing check; pick 1–2 suggested changes | Operator with the stall |
| 3–4 | Serve the new portions; keep scanning | Stall |
| 5 | Read **Did it work?** Success: waste per tray on the changed dishes falls at least 20% net of unchanged dishes, its 95% range is below zero, and their sales stay within 10% | Operator |

In the app's simulation, about 280 trays of the changed dish on each side pinned the net change to ±8
percentage points (it recovered a planted −38.5% as −38%), so two weeks each side at about 20 trays a day
can show a 20% fall.

**The impact estimate, worked out:** 1,000 plates a day × 143 g × 300 days = 43 t of plate waste a year.
Grains alone are 36% of university plate waste by mass, so take the changed dishes as a third of it; a 20%
cut on those is 2.9 t of food, × 1.6 kg CO₂e per kg = 4.6 t CO₂e. Both figures are from Qian et al. (2022),
[doi:10.1080/20964129.2022.2130094](https://doi.org/10.1080/20964129.2022.2130094) (9,192 meals weighed in
Chinese university canteens; the 143 g is their raw-ingredient equivalent of the weighed waste; 2.51 Mt
CO₂e ÷ 1.55 Mt of food). It is an illustration until a pilot measures the real numbers.

## Limits
One dish per photo, so a tray with plates from two stalls needs two photos. Soups and gravies
(laksa, yong tau foo soup) can't be weighed from above: the model sees the noodles and toppings, not the
broth, so a pilot should start with dry dishes or weigh soup bowls separately. Accuracy has been
measured on Nutrition5k (US cafeteria food) and on one site's real leftovers (a German care-home
kitchen, 16 meals, from above). On public photos of Singapore dishes (not
weighed) it gives full-plate-sized readings when the photo is framed like the stand, and fails when the
camera is too close or too far ([MODEL.md](docs/MODEL.md#robustness-same-plate-different-photo)). The
framing check flagged all seven badly framed ones and passed the well-framed one, but it can't fix a
stand that's set up wrong (it misses real camera tilt). At a new site it must be retrained on ~50 photos of normal plates from the stand
(no labels; one button on the Setup page), or it warns far too often. Deep bowls (noodles, soups) read high. Accuracy on Singapore leftovers is
unmeasured until a pilot weighs about 20 plates a week on a kitchen scale.

The demo dashboard runs on simulated history, labelled as such on every screen where it appears.

## Tests
```
python -m pytest -m "not slow"   # API, portion advice, calibration, framing, site set-up (99 fast tests, about a minute; 102 in all)
python -m pytest                 # also runs the shipped model on a photo (downloads DINOv2 once)
```
GitHub Actions runs both, lints the Python (ruff), builds the web app, and builds and health-checks the Docker image on every push.

## Data credit
This project uses the **Nutrition5k** dataset by Google Research, released under the
[Creative Commons Attribution 4.0 licence](https://creativecommons.org/licenses/by/4.0/).
Source: https://github.com/google-research-datasets/Nutrition5k

> Thames, Q., Karpur, A., Norris, W., Xia, F., Panait, L., Weyand, T., Sim, J. (2021).
> Nutrition5k: Towards Automatic Nutritional Understanding of Generic Food. In Proceedings of the
> IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 8903–8911.

We use the overhead RGB images and per-dish total mass (grams). Apart from the example photos in
`docs/model-examples.png` and `docs/model-failures.png`, the one in `docs/scan-result.png`, one test photo in
`backend/tests/fixtures/` and the per-dish predictions in `ml/results/`, no dataset files are redistributed here.

The evaluation on real leftovers ([MODEL.md](docs/MODEL.md#on-real-leftovers-weighed-by-other-teams)) uses two
more CC BY 4.0 datasets, unchanged and not redistributed (only our model's readings are in
`ml/results/external_predictions.csv`; `docs/setup.png` shows numbers from Food Waste Dataset photos):
- **Food Waste Dataset**: AI Service Centre Berlin-Brandenburg, Hasso-Plattner-Institut für Digital
  Engineering gGmbH (2025). Photos of Plate Leftovers with Per-Ingredient Returned Weights.
  https://huggingface.co/datasets/AI-ServicesBB/food-waste-dataset
- **LeFood-Set**: Sari, Y. A., Nakazawa, A., Wani, Y. A. (2025). LeFood-set: Baseline performance of
  predicting level of leftovers food dataset in a hospital using MT learning. PLOS ONE 20(5): e0320426.
  Data: https://doi.org/10.17632/cchsk79jkt.1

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
