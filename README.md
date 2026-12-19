# ScrapScale

[![CI](https://github.com/roasteduck04/scrapscale/actions/workflows/ci.yml/badge.svg)](https://github.com/roasteduck04/scrapscale/actions/workflows/ci.yml)

An old phone above the canteen tray return estimates the grams of food left on the plates it scans, tells stalls
which portions to cut, and checks whether the cut worked. Cutting portions stops waste being cooked at
all, which beats composting it afterwards. Built for Arbiter Hacks V1 (Theme track: Rethinking Waste).

**Demo video (2:54):** https://youtu.be/HKQ_SMIWHV4

**Click through it:** https://roasteduck04.github.io/scrapscale/ (the app's real screens with recorded model readings and simulated canteen data; no install)

**Why it matters:** Chinese university canteens bin about 143 g of food per meal (9,192 weighed meals; Qian et al.
2022). For one canteen serving 1,000 plates a day, if waste falls 20% on the dishes that carry a fifth to a
half of it, the canteen avoids **1.7–4.3 tonnes of food a year** (2.8–7 t CO₂e; S$7,000–17,000 at an example
S$4/kg).
Success is measured the same way in a pilot: waste per tray on changed dishes against unchanged ones,
confirmed by 20 plates a week on a kitchen scale ([pilot plan](#pilot-plan)).

<p>
<img src="docs/scan-result.png" width="31%" alt="Scan result on the phone for a real leftover: the model read 56 g, the kitchen scale said 46 g">
<img src="docs/dashboard.png" width="67%" alt="Dashboard: waste by dish, one suggested change per dish, and the before/after check with a 95% range">
</p>

*Left: a real leftover from another team's dataset (a German catering test kitchen; picked by rule as the
median case: the median-error meal, its median-reading photo). The model read 56 g; the scale said 46 g.
The framing warning comes from the default check, which a site retrains on its own stand. At that kitchen
the model reads high, which the weekly scale check corrects (20 g → 15 g per photo). Right: the dashboard
on simulated sample data.*

## What's where
**The app**
- `backend/` – FastAPI service: photo upload, the model's reading, menu, portion advice, the before/after check
- `frontend/` – the web app: the phone scan page, the operator dashboard, menu and set-up pages
- `models/` – the trained models the app loads (the shipped DINOv2-base is fetched into `models/base/`
  by `python scripts/fetch_model.py`, 174 MB, from a GitHub release; committed fallbacks: a fine-tuned
  DINOv2-small and a frozen-feature head)
- `Dockerfile` – the app in one image (demo mode with sample data on port 7860)

**The model and how it was tested**
- `ml/` – training, evaluation and the checks behind the accuracy and advice numbers here;
  `ml/results/` holds the results files they produce ([docs/MODEL.md](docs/MODEL.md) explains them)
- `notebooks/` – the GPU fine-tuning notebook (Kaggle or Colab)

**Tools and docs**
- `scripts/` – data download, model fetch, camera calibration, scale check, figures and screenshots
- `docs/` – [MODEL.md](docs/MODEL.md) (full evaluation), [DEPLOY.md](docs/DEPLOY.md) (running a canteen), figures
- `data/` – downloaded datasets (not committed)

## Quick start
```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python scripts/fetch_model.py             # the model (174 MB, checksum-checked); without it a smaller one runs
cd frontend && npm install && npm run build && cd ..
python -m backend.app.seed --simulate     # Singapore canteen menu + labelled demo history
uvicorn backend.app.main:app --port 8000  # open http://localhost:8000
```
**Try it in five minutes:** on *Scan a tray*, choose `backend/tests/fixtures/nutrition5k_dish_1558030289.png` as the photo, pick any
dish and tap *Analyse tray*; on the *Dashboard*, apply a suggested cut; then see *Did it work?* for the chicken rice cut already in
the sample data. To scan from a phone on the same Wi-Fi, add `--host 0.0.0.0` and open the computer's address; turn off the phone's
screen timeout, since browsers let a page keep the screen on only over HTTPS.

Or with Docker: `docker build -t scrapscale . && docker run -p 7860:7860 scrapscale`. Requirements, every
setting, deploying for a real canteen, and setting one up (camera, calibration, weekly scale check):
**[docs/DEPLOY.md](docs/DEPLOY.md)**.

## How it works
1. **Photo in.** A phone at the tray-return point photographs the plate from above.
2. **Which dish.** Staff pick the dish (one tap). Optionally a vision model (Claude) matches the plate to
   the menu; that path is tested against a mock server only, as it needs an API key.
3. **How much is left.** Our model predicts the grams of food still on the plate, with the range the true
   amount falls in 4 times in 5 (it held for 80.5% of test plates; on another kitchen's real leftovers,
   64%, and 71% after its scale check). It's a DINOv2 backbone with a
   regression head, trained on Nutrition5k's weighed plates. A second small model, trained on the same
   backbone's features, checks the framing first: a photo taken too close, too far or off centre gets
   "retake?" instead of a wrong reading. Bones and shells are subtracted, so only avoidable waste counts.
4. **What to change.** The dashboard ranks dishes by waste. Where at least 15% of the serving routinely
   comes back, it suggests a serving that still covers 85% of diners (the rest ask for a top-up). It
   counts as saved only food that would actually have been binned. Where many diners eat much less, it
   suggests adding a small serving instead; at a hawker-style stall that is the familiar "less rice"
   option at 20–50 cents less, so nobody pays the same for less food. Staff can tag what is mostly left (rice, noodles, vegetables,
   meat, sides), so the advice can name the part: "mostly rice comes back, so take the 30 g from the rice,
   with more on request". With no cut to the whole serving, it suggests less of just that part (half the
   median amount left on those plates).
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
| The dataset authors' colour-image model (Thames et al. 2021, as published; filtering differs slightly) | 40 g |
| The dataset authors' depth-camera model (same paper) | 29 g |
| **ScrapScale: DINOv2-base, fine-tuned end to end, from the colour image alone (no depth)** | **25 g** |

- **15 g** on leftover-sized plates (under 150 g).
- **On real leftovers it never trained on** (a German catering test kitchen's after-meal photos from above,
  weighed by that team; 16 meals, 375 photos): **20 g** per photo (19 g per meal, where guessing from the other meals is off by 49 g), **15 g** after a scale
  check on the other meals; weighing 5 meals fixed most of the bias. From a 45° angle on single small
  items it is barely better than a constant guess, which is why it needs the overhead stand
  ([details](docs/MODEL.md#on-real-leftovers-weighed-by-other-teams)). With 16 meals the intervals are
  wide: 15–26 g raw, 12–18 g after the check (95%, resampling meals).
- **Does the error change the advice?** Over 300 simulated canteens scanned at the pilot's rate (30 per
  dish a week), with these real errors:
  - **After four weeks and the scale check**, cuts are rarely too deep: 1.5% of needed cuts, against 0%
    for a perfect scale. But 4.2% of dishes that need nothing get a cut (perfect scale: none), and in 1
    canteen in 10 the promised saving is over 1.6× the true one.
  - **Uncorrected**, the advice is over-eager: 12% unneeded cuts, and savings promised at about 1.5×.
  - **After only week 1**, 28% of the top picks are not borne out by the full month (21% even with
    perfect weights).

  So the pilot corrects the scale first, treats week 1 as a shortlist, and confirms in week 3
  ([details](docs/MODEL.md#does-the-error-change-the-advice)).
- Shown the same plate with more and with less food, it says which has more **98%** of the time (90% when the two differ by only 5–20 g, 21 pairs).
- On test it reads leftover-sized plates about **6 g high** (3.6 g without two plates whose dataset label
  is plainly wrong). A bias doesn't average out across trays, so each canteen weighs ~20 plates a week and
  the scale check on the app's Setup page adds them up: about 100–130 plates pin a site's bias to ±3 g, and one
  button applies the correction.
- Chosen from 17 candidates by a rule written down before the final experiments, on validation data only
  ([how the model was chosen](docs/MODEL.md#how-the-model-was-chosen)).
- Where it fails, with photos: dense heaped food reads low, food in deep bowls reads high, and the bias varies by food
  (berries and melon about 12 g high, almonds about 6 g low)
  ([docs/MODEL.md](docs/MODEL.md#where-it-fails)).

Full evaluation, error by plate size, the bias analysis, robustness tests, what mattered and what didn't:
**[docs/MODEL.md](docs/MODEL.md)**.

## How it differs from other plate-waste tools
Several open projects scan canteen trays too. Common shortcuts, and what ScrapScale does instead:
- **A leftover fraction × a fixed serving, or a general vision model with no accuracy reported.** ScrapScale
  predicts grams directly and publishes its error: 502 held-out weighed plates, plus real leftovers from two
  other teams' datasets, with an 80% range whose coverage is measured.
- **Weight from the area of food in the photo**, which ignores how high it is piled. Counting food pixels is
  off by 69 g here; the trained model by 25 g.
- **Tests on a few dozen plates.** Ours: 502 plates, 524 plates, and 375 photos of 16 meals, with session-level confidence intervals.
- **A manual slider to fix bad readings.** Here, staff weighings fit a correction for the whole site, and the
  framing check asks for a retake before a bad photo is read at all.
- **Ranking dishes and stopping there.** Each portion change is checked against unchanged dishes.
- **Data kept in one browser.** Everything, including each dish's empty-plate weight, is on the canteen's
  server and shared by every phone.

What others do that ScrapScale doesn't yet: several dishes on one tray, before-and-after photo pairs, and a
public hosted demo.

## Pilot plan
How we'd run it at one NTU tray return, and how we'd know it worked. Before week 1: the stall tenants
agree (they set portions and prices; a cut or a cheaper "less rice" option is theirs to make) and so does
the cleaning contractor whose staff clear the trays, since they do the scanning.

| Week | What happens | Who |
|---|---|---|
| 1 | Days 1–2: scan about 50 plates and retrain the framing check on the Setup page (the default one asks "retake?" on most photos from a new stand). Scan at least 30 plates per dish; weigh 20 on a kitchen scale and type the grams in. End of week 1: apply the scale correction on the Setup page once it's clear, then pick the 1–2 dishes from the *corrected* advice (uncorrected advice is over-eager: [MODEL.md](docs/MODEL.md#does-the-error-change-the-advice)) and tap **Watch first** on their cards, so the scan page asks for 20 a day of them | Canteen staff; operator |
| 2–3 | **Before:** scan about 20 plates a day of the picked dishes (other dishes stay at 30 a week, as the comparison); keep weighing 20 a week. End of week 3: re-read the suggestion before fixing the new serving | Staff; operator with the stall |
| 4–5 | **After:** the stall serves the new portions; same scanning | Stall, staff |
| 6 | Read **Did it work?** Success: waste per tray on the changed dishes falls at least 20% net of the unchanged dishes, with its 95% range below zero, and their sales (from the stall's till; the app doesn't track sales) stay within 10% | Operator |

Why 20 a day: in the app's simulation (where the check reads a planted −38.5% as −38% on average over 60 random histories, and its 95% range
contains the true value in 57 of them: `python -m ml.pilot_precision`), subsampled to
the pilot's scan rates with the other dishes at 30 a week, the net change's 95% range is about ±12
percentage points at 20 plates a day of the changed dish (about 280 a side), so a 20% fall clears zero. At
only 30 a week (60 a side) it is about ±17, and a 20% fall barely does.

**What it takes to run** (10 dishes):
- Hardware: a spare phone on a stand above the tray return (stand about S$20), a kitchen scale (about
  S$10), and any computer with about 2 GB free memory for the server, such as the canteen office's PC
  (the model reads a photo in about 1 s on a laptop CPU and needs about 1 GB). No GPU, no subscription.
- Staff time: a scan is a photo, a tap on the dish and a tap on Analyse; a finished plate is one tap. Advice needs 30 plates
  per dish a week, about 45 scans a day in one short slot; during the before/after weeks about 75 a
  day. At an assumed 5 s a scan (not yet timed with canteen staff) that is 4–6 minutes a day, plus about
  20 plates a week weighed. The scan page shows each dish's count against its 30, and "x/20 today" for a
  dish picked for a change (**Watch first** on its card) or changed in the last two weeks.
- Set-up: calibrate the stand once from a photo of an empty plate; after about 50 scans, retrain the
  framing check with one button on the Setup page ([DEPLOY.md](docs/DEPLOY.md)).
- Habits that keep it cheap: scan in short fixed slots rather than through the whole lunch peak, so
  nobody is slowed down, and rotate them across the service (say 11:30, 12:30 and 13:30 on different
  days), scanning every tray in a slot, finished plates too, so the sample is typical of every plate sold; a S$5 Bluetooth shutter on the
  stand means fewer touches of the phone with dirty gloves; a sign at the tray
  return says the camera photographs plates only (photos stay on the canteen's own PC and are
  deleted after 30 days, `PLATE_PHOTO_DAYS`, while the grams stay), as Singapore's PDPA expects a notice
  wherever a camera might catch a person.

**The impact estimate, worked out:** 1,000 plates a day × 143 g × 300 days = 43 t of plate waste a year.
How much of it the changed dishes carry is an assumption until a pilot measures it: we use a fifth to
a half (for scale, grains alone are 36% of university plate waste by mass). A 20% cut on those is
1.7–4.3 t of food, × 1.6 kg CO₂e per kg = 2.8–7 t CO₂e. Both figures are from Qian et al. (2022),
[doi:10.1080/20964129.2022.2130094](https://doi.org/10.1080/20964129.2022.2130094) (9,192 meals weighed in
Chinese university canteens; the 143 g is their raw-ingredient equivalent of the weighed waste; 2.51 Mt
CO₂e ÷ 1.55 Mt of food). It is an illustration until a pilot measures the real numbers.

## Limits
One dish per photo, so a tray with plates from two stalls needs two photos. Soups and gravies
(laksa, yong tau foo soup) can't be weighed from above: the model sees the noodles and toppings, not the
broth, so a pilot should start with dry dishes or weigh soup bowls separately. Accuracy has been
measured on Nutrition5k (US cafeteria food) and on one site's real leftovers (a German catering test
kitchen, 16 meals, from above). On public photos of Singapore dishes (not
weighed) it gives full-plate-sized readings when the photo is framed like the stand, and fails when the
camera is too close or too far ([MODEL.md](docs/MODEL.md#robustness-same-plate-different-photo)). The
framing check flagged all seven badly framed ones and passed the well-framed one, but it can't fix a
stand that's set up wrong (it misses real camera tilt). At a new site it must be retrained on ~50 photos of normal plates from the stand
(no labels; one button on the Setup page), or it warns far too often. Deep bowls (noodles, soups) read high. Accuracy on Singapore leftovers is
unmeasured until a pilot weighs about 20 plates a week on a kitchen scale.

**Why a camera and not staff judging by eye?** By-eye ratings change with whoever is on shift, can't be
checked afterwards and give shares, not grams; the camera gives the same reading on every shift and a
record the weekly scale check audits. (A trained study observer did beat the model on photos taken at 45°:
[MODEL.md](docs/MODEL.md#on-real-leftovers-weighed-by-other-teams).) The scan page keeps a by-eye slider
as a fallback.

The demo dashboard runs on simulated history, labelled as such on every screen where it appears.

## Tests
```
python -m pytest -m "not slow"   # API, portion advice, calibration, framing, site set-up (112 fast tests, about 30 seconds; 115 in all)
python -m pytest                 # also runs the shipped model on a photo (downloads DINOv2 once)
```
GitHub Actions runs both, lints the Python (ruff), builds the web app, and builds and health-checks the Docker image on every push.

## Licence
The code is under the [MIT licence](LICENSE). The datasets keep their own licences (below, all CC BY 4.0), and the
models are fine-tuned from Meta's DINOv2 (Apache 2.0) on Nutrition5k.

## Data credit
This project uses the **Nutrition5k** dataset by Google Research, released under the
[Creative Commons Attribution 4.0 licence](https://creativecommons.org/licenses/by/4.0/).
Source: https://github.com/google-research-datasets/Nutrition5k

> Thames, Q., Karpur, A., Norris, W., Xia, F., Panait, L., Weyand, T., Sim, J. (2021).
> Nutrition5k: Towards Automatic Nutritional Understanding of Generic Food. In Proceedings of the
> IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 8903–8911.

We use the overhead RGB images and per-dish total mass (grams). Apart from the example photos in
`docs/model-examples.png` and `docs/model-failures.png`, one test photo in
`backend/tests/fixtures/` and the per-dish predictions in `ml/results/`, no dataset files are redistributed here.

The evaluation on real leftovers ([MODEL.md](docs/MODEL.md#on-real-leftovers-weighed-by-other-teams)) uses two
more CC BY 4.0 datasets, unchanged. Only our model's readings are in `ml/results/external_predictions.csv`;
`docs/setup.png` shows numbers from Food Waste Dataset photos, and `docs/scan-result.png` shows one of its
photos (meal 539006, unchanged):
- **Food Waste Dataset**: AI Service Centre Berlin-Brandenburg, Hasso-Plattner-Institut für Digital
  Engineering gGmbH (2025). Photos of Plate Leftovers with Per-Ingredient Returned Weights.
  https://huggingface.co/datasets/AI-ServicesBB/food-waste-dataset
- **LeFood-Set**: Sari, Y. A., Nakazawa, A., Wani, Y. A. (2025). LeFood-set: Baseline performance of
  predicting level of leftovers food dataset in a hospital using MT learning. PLOS ONE 20(5): e0320426.
  Data: https://doi.org/10.17632/cchsk79jkt.1
