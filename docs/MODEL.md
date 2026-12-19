# Model: accuracy, methodology and robustness

Part of [ScrapScale](../README.md). The accuracy and advice numbers here are in [`ml/results/metrics.json`](../ml/results/metrics.json).

## Accuracy on held-out plates
Grams of food on the plate, predicted from one overhead photo, on Nutrition5k's official **test split**
(502 plates never used for training, model selection or calibration; 5 of the split's 507 plates fall
outside the 10–1,500 g range we train on and are left out, the same filter as for training). The app
predicts each photo at all four quarter turns and averages them (so the way the phone is held doesn't
matter); that is what's scored here.

| Model | Mean abs. error | Median abs. error | Within 20% of true weight |
|---|---|---|---|
| Always predict the typical plate (baseline) | 115.0 g | 96.5 g | 18% |
| Count food pixels: classic image processing, no learned features (`ml/pixel_baseline.py`) | 69.1 g | 48.7 g | 34% |
| Frozen DINOv2-small + ridge, single view | 33.4 g | 21.1 g | 64% |
| Same, averaged over four turns (the "frozen head") | 32.2 g | 20.6 g | 65% |
| DINOv2-small fine-tuned end to end, four turns | 27.9 g | 18.7 g | 70% |
| Same, with a calibration fitted on validation (shipped Dec 8; now the committed fallback) | 26.9 g | 17.7 g | 74% |
| **DINOv2-base fine-tuned end to end, four turns (what the app runs)** | **24.6 g** | 16.2 g | 80% |

**Against the dataset authors' own models.** The Nutrition5k paper scores its overhead models on the
same test dishes (Thames et al., CVPR 2021, Table 3): **40.4 g** from the colour image alone ("2D
Direct Prediction", the like-for-like comparison with ours), **40.7 g** for RGB plus a depth channel and
**29.4 g** for a volume estimate from the depth camera. Ours reads the colour image alone and scores
24.6 g (24.5 g on all 507, including the 5 tiny plates): 39% below their colour-only model. Their
training recipe differs and their models predate DINOv2, so read the depth comparison as "a colour image
and a modern backbone now beat a depth camera from 2021", not as a like-for-like contest. (These test photos come from the dataset's fixed camera rig, not a
phone; the real leftovers below are the test of other cameras.)

The app's model was chosen on validation by a rule written down before the round-2 results came in
([How the model was chosen](#how-the-model-was-chosen)); the test split was then scored once. What it
does and doesn't win, on the same 502 test plates. Intervals are 95% and **resample whole capture
sessions** (Nutrition5k photographed each plate several times as food was added, so plates in a session
aren't independent; 136 sessions; `python -m ml.analysis`):

- **Against the frozen head:** **7.6 g lower error per plate** (4.5 to 10.7 g; closer to the scale on
  61% of plates), 14.6 g vs 18.3 g on leftover-sized plates, and 98% vs 95% on the same-plate test
  below. **On dish averages it ties:** the error of a 30-plate average of plates under 150 g is 6.2 g vs
  5.9 g. Both read small plates high (+6.0 g vs +5.1 g), and averaging doesn't remove a bias.
- **Against the Dec 8 model:** 2.3 g lower per plate (0.3 to 4.3 g).
- Test error itself: 24.6 g (21.1 to 28.4 g).

It is 174 MB, so it is a GitHub release asset fetched by `scripts/fetch_model.py` (checksum-checked); it
reads a photo in about 1 s on a laptop CPU (four turns, framing check included), after a one-off load of
about 15–20 s. It was trained on a free
Kaggle T4 GPU: 15 epochs, about 40 minutes per run.

![Model estimate vs weighed grams on 502 test photos, and average error by plate weight](model-accuracy.png)

![Eight test plates from small to large, each with its weighed and estimated grams](model-examples.png)

Leftovers are smaller than full meals, so error by plate size matters more than the overall average:

| True weight | Plates | Mean abs. error | Mean bias |
|---|---|---|---|
| under 50 g | 58 | 10.5 g | +7.1 g |
| 50–100 g | 95 | 13.5 g | +8.8 g |
| 100–200 g | 138 | 18.6 g | +1.5 g |
| 200–400 g | 158 | 29.8 g | −1.9 g |
| 400 g and over | 53 | 60.3 g | −34.2 g |

(The app's model, on test. For the Dec 8 model and the frozen head: `metrics.json`.)

- **Can it tell more from less on the same plate?** That is the leftover question (what was served vs
  what came back). Nutrition5k photographed each plate as ingredients were added, so consecutive test
  photos are often the same plate with more on it. On 352 such pairs the model got the direction of the
  change right **98%** of the time (frozen: 95%; Dec 8 model: 97%), and the change in grams correlates
  0.95 with the weighed change (error on the change 20 g; median change 74 g). Food was added here, not
  eaten, so it's the same question run backwards (`python -m ml.pairs`). Leftover-sized changes are
  harder, and it still gets most right:

  | Weighed change | Pairs | Right direction | Frozen head |
  |---|---|---|---|
  | 5–20 g | 21 | 90% | 86% |
  | 20–50 g | 86 | 95% | 95% |
  | 50–100 g | 129 | 99% | 95% |
  | 100 g and more | 115 | 100% | 98% |
- **Bias.** It reads plates under 150 g about **+6 g** high on test (session interval +1.7 to +11.9 g;
  +3 g across all plates under 400 g). On validation it is +0.4 g (−4.0 to +5.4 g). Those intervals
  overlap: validation's 116 leftover-sized plates (from 47 capture sessions in all) measure bias only to about ±5 g, so they
  can't tell a 0 g bias from a 5 g one. Part of the test figure is two mislabelled plates (next point).
- **Two test labels are wrong.** The two largest errors are plates labelled "brownies only" (54 g and
  109 g) whose photos show a large bowl of rice salad; the same bowl, photographed minutes earlier in the
  same session, is labelled 330–371 g. The model reads 354 g and 373 g. We found them by looking at the
  largest errors, so we keep them in every headline number above and report the difference as a
  sensitivity check only (`ml/results/label_issues.csv`): without them, the error is 23.6 g per plate,
  12.3 g on plates under 150 g, the small-plate bias **+3.6 g**, and a 30-plate dish average is off by
  3.9 g (frozen head: 4.0 g, still a tie).
- **The pilot's check for bias: a scale check that adds up.** One reading of a leftover-sized plate is
  off by about 17 g at random, so 20 weighed plates measure a steady bias only to **±7 g**; 60 plates to
  ±4 g, 100 to ±3 g (bootstrap of the test residuals, `scale_check_plates` in `metrics.json`). So the
  check is cumulative: weigh about 20 scanned plates a week and type the grams on the scan result; the
  app's Setup page (or `python scripts/check_scale.py week1.csv …`, the same calculation) adds up every week
  so far. It fits one correction factor
  (median of weighed ÷ predicted) on the leftover-sized plates (under 150 g; the bias depends on size, so
  one factor can't fit +7 g on small plates and −34 g on large ones), reports how well the bias is known
  and how many more plates would pin it to ±3 g, and offers the correction (Apply) only when the bias is
  clear (its 95% interval excludes 1.0). The corrected error is reported leave-one-out (each plate corrected
  by a factor fitted on the others), since scoring the factor on its own plates would flatter it. After
  about five weeks a site knows its bias to a few grams, and the weighed plates are training data for a
  local model, which is the real fix. (A single 20-plate week, simulated on the test split with
  `python -m ml.scale_check`, acts in only 6% of weeks: too few plates to see a few-gram bias.)
- **What the app shows: an 80% range.** Each estimate carries the range the true amount falls in 4 times
  in 5 ("75 g, likely 59–95 g"). It is a split-conformal interval: the 80th percentile of the
  validation errors in log grams, one width for readings under 150 g (×/÷1.26) and one above (×/÷1.19).
  On test it held for **80.5%** of plates (78% of plates under 150 g). The app first showed "± the
  typical error", which held for only 62%, and a note where validation said the model read 5 g or more
  high or low at that reading; test didn't confirm those notes, so the app no longer shows them. Each model
  has its own table (`error_tables` in `metrics.json`, from validation only), so the small fallback shows
  its own range. **On real leftovers it is too narrow:** on the German test-kitchen photos (16 meals,
  scale weights) it held for 64% of photos as shipped, 71% after the leave-one-meal-out scale check, and
  77% if the two widths are refitted on that site's own weighed plates (`foodwaste_hf.range_80_coverage`
  in `metrics.json`). A new site should treat it as roughly a 2-in-3 range until it has weighed plates.
  The portion advice sets the new serving from the upper end of a bootstrap range of what
  diners ate, a margin for this error.
- **Regression to the mean:** the model over-estimates very light plates and under-estimates very full
  ones. Nutrition5k has one empty plate ("plate only", 1 g, left out of training): the model reads it as
  19 g. Plates of 5–9 g of food read 11–88 g (a 9 g plate of salad leaves reads 88 g). Two guards: a
  **Clean plate** button (pick the dish, one tap, no photo needed) records exactly zero, and the one-time
  calibration records what the model reads for the site's empty plate. Readings close to it get a
  "looks clean, record zero?" prompt.
- **Validation is grouped by capture session.** Nutrition5k dish ids are timestamps, and plates were
  built one ingredient at a time, so neighbouring dishes are often the same plate with one more item. A
  random split put 86% of validation dishes within a minute of a training dish (validation looked
  easier than it is). Validation takes whole capture sessions: 0% are that close. The official test
  split has 19 plates (3.8%) within a minute of a training photo; without them the test error is
  24.9 g instead of 24.6 g, so the split doesn't flatter the model.

### Where it fails
We looked at the largest errors and at error by kind of food (`python -m ml.analysis`,
`python scripts/make_failure_figure.py`).

![Six photos where the model goes wrong: a mislabelled plate, heaped dense food read low, a large plate read low, food in a bowl read high, a corn cob read as all food, and salad leaves read high](model-failures.png)

- **Dense, heaped food reads low, and the bias varies by food.** On plates under 150 g, by main food:
  berries +12 g, cantaloupe +11 g, mixed greens +8 g, caesar salad +8 g, cauliflower +7.5 g; almonds
  −6 g, arugula −6 g (8 to 16 plates each). How much food a photo shows depends on how dense it is, and
  one photo can't see density.
- **Food in a deep bowl reads high** (frozen yoghurt 57 g reads 171 g): a bowl looks fuller from above.
  Singapore noodles and soups come in bowls, so this matters for a pilot.
- **Inedible parts count as food** (a corn cob: 19 g of corn reads 46 g). The menu's "bones and shells"
  setting subtracts a fixed amount per dish for exactly this.
- **More ingredients, more grams of error, but a smaller share:** one ingredient 15.7 g (24% of the
  weight), 4–7 ingredients 38.1 g (14%).
- **A dish average hides per-dish bias.** The 30-plate figure above mixes foods; if all 30 plates are the
  same food (which a real dish is), the error ranges from 1.9 g to 11.8 g by food (mean 6.5 g). The
  weekly scale check, done per dish, is what finds the dishes at the high end.

### What mattered
One place for every comparison we ran. Mean absolute error per plate, four-turn average unless noted;
validation numbers are those the selection rule saw (2-fold cross-validated), seed runs averaged.

| Change | Validation | Test |
|---|---|---|
| Count food pixels → frozen DINOv2-small features (single view) | – | 69.1 → 33.4 g |
| Crop each photo to its plate (frozen, single view; dropped) | 35.8 → 58.2 g | 34.5 → 64.5 g |
| Average the four quarter turns at prediction (frozen) | – | 33.4 → 32.2 g |
| Average four turns *and* their mirror images (8 views; not adopted) | 27.10 → 27.04 g | not run |
| Fine-tune DINOv2-small end to end, 15 epochs (3 seeds) | 34.4 → 31.3 g | 32.2 → 27.9 g |
| … train 30 epochs instead of 15 (3 seeds) | 31.3 → 27.8 g | 27.9 → 25.0 g |
| … 448 px input instead of 224 (2 seeds) | 31.3 → 27.4 g | 27.9 → 24.8 g |
| … DINOv2-base instead of small (2 seeds; **the shipped model is seed 1**) | 31.3 → 27.4 g | 27.9 → 25.2 g |
| DINOv2-base, 30 epochs (2 seeds; reported only, after the rule) | 27.4 → 25.7 g | 25.2 → 23.8 g |

Three changes (longer training, larger input, larger backbone) each buy about 3 g on validation; the
first round of fine-tuning bought about as much again. Mirrored views add nothing (0.06 g, 95% interval
−0.14 to +0.27 g, validation only), so the app doesn't pay double the compute for them. Cropping to the
plate hurt because plate size is information.

Full numbers: [`ml/results/metrics.json`](../ml/results/metrics.json) (`about` says what each part is);
every test prediction: [`ml/results/test_predictions.csv`](../ml/results/test_predictions.csv)
(`python scripts/make_figures.py`), and the app's model next to the frozen head in
[`ml/results/test_predictions_both.csv`](../ml/results/test_predictions_both.csv) (`python -m ml.compare`).
Fine-tune logs: the app's model in
[`ml/results/experiments/b224e15/finetune_log.txt`](../ml/results/experiments/b224e15/finetune_log.txt), the
Dec 8 model in [`ml/results/finetune_log.txt`](../ml/results/finetune_log.txt).

### Robustness: same plate, different photo
We re-photographed 100 test plates synthetically and measured how much the model's estimate moves (mean
change from the original photo's estimate; `python -m ml.robustness`). The same food should get the same
grams.

| Change to the photo | Single view | + four-turn average | + one-time camera calibration |
|---|---|---|---|
| Phone turned 90° | 5% | **0%** | 1% |
| Camera further away (plate at 0.6× size) | 55% | 55% | **3%** |
| Camera 1.5× closer (plate edges cut off) | 86% | 84% | 71% |
| Photo saved as JPEG (quality 75) | 1% | 1% | 2% |
| Lighting 20% darker | 1% | 1% | 5% |

(The Dec 8 DINOv2-small model moved by about the same amounts: `finetuned_small` in `metrics.json`.
The frozen-feature model moved more with JPEG (4.5%) and a turned phone (13%), and calibration brought
its far-camera case to 5%: `robustness_frozen` in `metrics.json`.)

- **Phone orientation:** handled by design. The app averages the four turns, so a turned photo gives the
  same average by construction; the 0% is a check that this works, not a finding about the model.
- **Camera height:** the one-time calibration (`scripts/calibrate_camera.py`) scales the photo so the
  site's standard plate looks the size plates do in the training photos. Treat the 3% as an upper bound
  on how well this can work, not a field result: the "further away" photo here is a digital shrink, which
  zooming back almost exactly undoes (a real camera also changes perspective and sharpness), and the
  calibration used the median plate across the 100 shots, where a site has one empty-plate photo. (The
  1% on a turned phone is the calibration seeing a rotated, non-square photo slightly differently.)
- **Compression and lighting:** a JPEG upload moves the estimate about 1%, well inside the model's
  typical error. Darker lighting barely moves the model (1%), but the plate finder used by calibration
  sees a darker plate as a slightly different size (5%), so calibrate under the canteen's normal lighting.
- **Camera too close:** calibration can't fix this, because part of the plate is outside the photo.
  The framing check below catches it at scan time.

**The same three cases on Singapore food.** We ran the app's model on public photos of full hawker plates
(Wikimedia Commons; not weighed, so this checks the setup, not accuracy). Framed like the stand
(overhead, whole plate in frame), an economy-rice plate reads 544 g, on the scale of a full plate. From
too far, a chicken-rice plate reads 215 g (low, as an uncalibrated high camera does above); from too close,
with the plate's edges cut off, another reads 726 g, more than the
loaded economy-rice plate. Strongly angled photos (not shown) gave 396 g and 654 g. Accuracy on Singapore
leftovers is still unmeasured until a site's first weighed scale check.

![Three public photos of Singapore dishes: framed like the stand (544 g), camera too far (215 g), camera too close (726 g)](local-photos.png)

### The framing check: catch a bad photo before it's saved
A wrong framing moves the reading far more than the model's own error, so the app checks every photo
first (`ml/framing.py`). It is a second small model, trained without any new labels: we took 800 training
photos, re-framed each one synthetically with known settings (zoom 0.45× to 2.2×, camera tilt 10–50°,
plate shifted off centre, and three kinds of background where the camera now sees past the original
photo), and fitted a ridge regression from the shipped model's own image embedding to those settings.
It reuses the embedding the reading already computes, so it costs nothing extra per photo. The warning
limits were picked on validation so that at most 5% of untouched photos get a warning; test was scored once:

| Photo | Validation: warned | Test: warned |
|---|---|---|
| Untouched (false warnings) | 4.3% | 7.4% |
| Camera 1.5× closer | 98% | 98% |
| Camera further (plate at 0.6×) | 100% | 100% |
| Tilted 35° | 99% | 97% |
| Plate 25% off centre | 95% | 94% |

(Limits: zoom beyond ×/÷1.21, tilt over 11°, shift over 10% of the frame. `framing_check` in `metrics.json`.)
The untouched test photos it warns on really are harder for the model: their error is 36 g against 24 g
for the rest. **On the eight public Singapore photos** (real cameras, not synthetic, and not food it was
trained on), it passes the one framed like the stand and flags all seven others: too close (2), too
far (1), tilted (3), off centre (1). A flagged photo isn't saved: the scan page says what's wrong ("The
camera looks too close…") and offers **Retake photo** or **Save anyway** (saved with a note, so the
tray log shows it). The head stores the model's embedding of a fixed test pattern and is only used with
the model that produced it (`python -m ml.framing` retrains it for a new model, about an hour on a CPU).

**What it misses: real tilt.** The catch rates above are for *synthetic* re-framings. On LeFood-Set's
524 real after-meal photos taken at 45° (below), it called only **1 "tilted"**; it warned on 53% of
them, mostly as "too close" (258), and passed 47% as fine. A real oblique camera doesn't look like our
synthetic tilt, so the check is not a substitute for mounting the camera straight down; the stand is.

### An experiment that didn't work
Cropping every photo to its own plate (`--crop plate`) should remove camera distance. Instead it almost
doubled the test error (34.5 g to 64.5 g, measured on the earlier single-view model, before turn
augmentation). It was just as clearly worse on validation (58.2 g vs 35.8 g), so dropping it didn't rest
on the test split. Plates and bowls differ in size, so how big the food looks to a
fixed camera is real information. We kept the fixed camera and calibrate it once per site instead.

## On real leftovers, weighed by other teams
Nutrition5k has full plates. Two public datasets have plates *after* a meal, weighed on a scale and
photographed by other teams with their own cameras and plates. We ran the shipped model on them
unchanged: no training, no tuning (`python scripts/download_external.py`, then
`python -m ml.external_eval`; every reading in `ml/results/external_predictions.csv`).

**Leftovers photographed from above (German catering test kitchen, 16 meals, 375 photos).** Each meal was
photographed 12–40 times after eating, then the leftovers were scraped off and weighed (26–218 g, mean
103 g; Food Waste Dataset, AI Service Centre Berlin-Brandenburg / HPI, CC BY 4.0). The app reads one
photo per tray, so the per-photo rows are the ones that match it:

| n = 16 meals | Error | Bias |
|---|---|---|
| No model: guess the average of the other 15 meals | 49 g | |
| **Per photo, as the app runs it** (375 photos) | **19.7 g** | +15.5 g |
| **Per photo, after a scale check on the other 15 meals** | **14.8 g** | −4.9 g |
| Per photo, after the app's own rule on the other 15 meals (below) | 15.1 g | +4.1 g |
| Per meal, all its photos averaged | 18.8 g | +17.8 g |
| Per meal, averaged, after the scale check | 10.4 g | −2.9 g |

That is close to its 14.6 g on Nutrition5k's leftover-sized plates, on food, plates and a camera it has
never seen; readings track the scale closely (correlation 0.93 per photo, 0.97 per meal). It reads this
site about 16–18 g high, a steady bias of the kind the scale check exists for. The "scale check" rows
fit one factor on the 15 other meals' averages (`ml.scale_check.site_factor`: used only when its 95%
interval excludes 1.0), leaving one meal out; the factor came out 0.82–0.84 in every fold. The app's
Setup page differs in one way: it fits only plates it *read* under 150 g (the leftover range); that exact
rule (`ml.scale_check.site_report`), fitted on every
photo of the other 15 meals, gives 15.1 g per photo (factor 0.87–0.91), and 13.7 g against 17.3 g
uncorrected on the 321 photos of plates under 150 g (`app_rule_leave_one_meal_out`). The factor is
fitted on small readings but the app applies it to every reading, so we checked the 54 photos of plates
of 150 g and over too: 23.6 g corrected against 34.1 g uncorrected (bias +25.7 → +5.7 g). On Nutrition5k
large plates read *low* (regression to the mean), where a factor below 1 would push them lower still; at
this site they read high like the small ones. One factor for all sizes avoids a jump in readings at
150 g, and a pilot's weighed plates show which case it is (the Setup page lists each plate). The same plate
photographed again moves the reading by about 10% (median); one random photo per meal, uncorrected, is
off by 21.5 g (90% of draws 16–27 g).

**Sixteen meals is a small sample**, so here are 95% intervals that resample whole meals (a meal's
photos aren't independent; `meal_bootstrap_95` in `metrics.json`, from `python -m ml.decision_eval`):
19.7 g per photo raw (15.2–25.8), 15.1 g after the app's own scale check (12.1–18.4); the 80% range held
for 64% of photos as shipped (47–78%) and 71% after the check (60–80%).

**How many weighed plates the correction needs, on this site.** Fit the factor on *k* random meals and
score the meals not weighed (per meal, 500 draws):

| Meals weighed | 0 | 3 | 5 | 8 | 12 |
|---|---|---|---|---|---|
| Error on the rest (median) | 18.8 g | 11.6 g | 11.3 g | 11.1 g | 10.0 g |
| 90% of draws | | 8.9–21.9 g | 7.9–14.2 g | 7.0–14.6 g | 5.2–19.8 g |

Five weighed plates fixed most of this site's bias. That is one site with one consistent bias and
16 meals; the ~20 plates a week the setup asks for leaves room for sites with noisier biases.
(`leave_one_meal_out`, `plates_needed` in `metrics.json` under `external.foodwaste_hf`.)

**Single items photographed at 45° (Indonesian hospital, 524 plates before and after eating).**
LeFood-Set (Sari, Nakazawa & Wani, PLOS ONE 2025, CC BY 4.0): one small item per plate (rice, porridge,
tofu, vegetables), weighed before and after eating, photographed by a DSLR on a tripod at 45° rather than
from above. The angle, the food, the plates and the site all differ from Nutrition5k, and it shows:

- **Grams are barely better than no model.** After eating (mean 29 g left) the error is 52 g, reading 43 g
  high; 207 fully eaten plates still read 23 g (median). With a 20-plate scale check it falls to 29 g,
  but guessing the median of those 20 weighed plates for every plate is off by 32 g. Before eating it is
  worse: 86 g error and **no correlation with the scale (−0.24)**, so from this angle it can't tell a
  146 g plate of rice from an 18 g tofu ball.
- **It still tells more from less:** on the 416 plates where at least 5 g was eaten, the "after" photo
  reads lower than the "before" photo **90%** of the time.
- **A trained observer beats it.** The dataset includes a trained observer's 7-level visual rating of how
  much was left (a version of the quarter-waste method used in plate-waste research; the paper doesn't say
  whether it was made at the plate or from the photo). On the share of the serving left, the observer is
  off by 7 percentage points, the model by 21, and a constant guess by 37 (rank correlation with the
  scale 0.95 vs 0.81). Levels 2 and 6 are defined as "one bite" eaten or left; mapping them to 90% and
  5% was our choice.

So: from the stand's overhead view, a real leftover reads to about 20 g per photo (15 g once a site's
scale check has run); at 45° on single small items, grams are unreliable even though more-vs-less still
holds. This is why the app needs the fixed overhead stand. (The framing check doesn't replace it: it
called only one of these 524 oblique photos "tilted", see above.)

**The framing check on a new site, and how a site retrains it.** On the German photos, which are
well framed from above, the check trained on Nutrition5k warned on 86% of them: it had partly learned
"looks like the Nutrition5k camera rig", and a different camera, plate and table look unfamiliar to it.
Shifting its limits by the site's average reading didn't help (84%). But the check is self-supervised,
so a site can retrain it on its own photos of normal plates, with no labels: one button on the app's Setup
page (or `python -m ml.framing --site photos/`) re-frames each photo synthetically, refits the check and
picks its limits out-of-fold (folds by plate) with the same 5% budget. In effect it learns what *this
stand's* normal view looks like, so it becomes a "has the camera moved?" check.

One retrain on one set of photos can be lucky or unlucky, so we scored it over 20 random draws of the
site's photos, on plates it never saw (`framing_site` in `metrics.json`, `ml.external_eval`):

- **LeFood-Set: one fixed tripod camera, 524 different plates.** This is what a canteen has: N photos
  from the stand are N different plates. Draws from 150 plates, tested on 150 others:

| Retrained on | Normal photos warned (false alarms) | Closer 1.5× | Further 0.6× | Off centre 25% | Tilted 35° |
|---|---|---|---|---|---|
| 20 plates | 10% (80% of draws: 6–26%) | 98% | 99% | 60% | 64% |
| **50 plates** | **6% (3–13%)** | **97%** | **100%** | **82%** | **58%** |
| 100 plates | 8% (4–11%) | 100% | 100% | 96% | 55% |

- **Food Waste Dataset: only 16 different plates** (photos of 12 to train on, 4 to test on). With little
  variety the result depends on which photos are used: 50 photos gave 7.5% false alarms in the median
  draw, but 80% of draws ranged 2–27%; all 215 photos gave 8%. (Before retraining, the default check
  warned on 86% of this set's normal photos and 53% of LeFood's: `framing_warned` and
  `framing_warned_after_photos` in `metrics.json`.)

A margin that widens the limits was tested too (×1.25 and ×1.5): it cuts false alarms (50 plates: 3% and
1%) but loses most of the tilt and off-centre catches. The rule, set before the results, was to take the
smallest margin whose median false alarms with 50 plates is at most 10%, so the shipped margin is 1.0.
Caveats: the bad framings are synthetic, and real tilt is missed (above). So **about 50 different
plates is the minimum** (the app and the command warn below that), and because a site can still land
in the tail, the Setup page keeps count: the share of scans since the retrain that were saved despite a
warning. Above 15% it suggests retraining on more photos or checking that the stand hasn't moved.

## Does the error change the advice?
Grams per plate are a means; the product is the portion advice. `python -m ml.decision_eval` (about 4
minutes on a laptop) builds 300 different simulated canteens. Each dish's share left, which dishes are one
fixed scoop, and the random stream are all redrawn, giving 3,000 dish decisions, 597 of which need a cut.
**Truth** is the advice from every plate sold at true grams, with no sampling margin. **The app** sees
what a pilot gives it: 30 scans per dish a week at random, plus each dish's plates a day from the till. It
applies its own rules, sampling margin included. Every option per dish is compared: the cut and its size,
and whether a small serving is suggested, wherever it sits on the card.

What the model "reads" depends on the plate:
- under 5 g, staff tap "Clean plate", which is stored by hand as 0 g;
- 5–20 g gets an additive over-read drawn from Nutrition5k's 16 near-empty test plates (1–9 g of food read
  as 11–88 g);
- from 20 g, the true grams times a real error, capped at 1.5 servings as in the app.

For the German leftovers each simulated dish takes one meal's bias for all its trays (the same food reads
high every time), with the photo-to-photo error on top. The Nutrition5k rows draw each plate's error
independently.

**After four weeks of scans** (the advice a canteen acts on once a pilot is running):

| What the app reads | Same cut where one is needed | Missed | > 10 g too deep | A cut nobody needs | A small serving nobody needs | Needed small serving also suggested | Promised saving ÷ true (median, 10–90%) |
|---|---|---|---|---|---|---|---|
| **A perfect scale** (true grams, the app's own rules) | 62% | 29% | 0% | 0% | 1.1% | 93% | 0.9× (0.5–1.1) |
| German real leftovers, raw | 87% | 3.7% | 6.2% | 12% | 11% | 98% | 1.5× (1.1–2.9) |
| **German real leftovers, after the scale check** (20 weighed trays) | 70% | 16% | 1.5% | 4.2% | 3.3% | 82% | 0.9× (0.5–1.6) |
| Nutrition5k plates 10–150 g, raw | 85% | 8.2% | 0.2% | 6.9% | 4.3% | 98% | 1.1× (0.9–1.6) |
| Nutrition5k plates 10–150 g, after the scale check | 79% | 11% | 0.2% | 5.7% | 3.5% | 94% | 1.0× (0.7–1.5) |

After the weekly scale check, **cuts are rarely too deep**: 1.5% of needed cuts go more than 10 g too
deep, against 0% for a perfect scale. On other counts it is clearly short of a perfect scale:
- 4.2% of dishes that need nothing get a cut (perfect scale: none);
- a fifth of needed small servings are lost (82% kept, against 93%);
- in 1 canteen in 10 the promised saving is more than 1.6× the true one (perfect scale: 1.1×).

Most missed cuts come from the sampling margin, not the model. With 30 scans a week even a perfect scale
misses 29% of the cuts that every plate sold would justify. The model misses fewer (16%) because its
leftover over-read partly offsets the margin.

Before any plates are weighed, the advice is over-eager:
- 12% of dishes that need nothing get a cut;
- 6.2% of needed cuts go too deep;
- savings are promised at about 1.5×.

**At the pilot's decision point, the end of week 1** (30 scans per dish and 20 weighed plates, all from
that week), the app's top two cards are the dishes a pilot would pick. Scored against truth from all
28 days of plates sold:

| What the app reads | Picks justified | Picks not needed | Justified cuts > 10 g too deep |
|---|---|---|---|
| A perfect scale | 79% | 21% | 2.6% |
| German real leftovers, raw | 54% | 46% | 40% |
| German real leftovers, after the week-1 scale check | 72% | 28% | 9.4% |

One week of scans is not enough to commit:
- even with perfect weights, 1 pick in 5 is not borne out by the full month;
- without the scale check, almost half are not;
- 40% of the cuts it does justify would go too deep.

So the pilot treats week 1 as a shortlist. It corrects the scale first, taps **Watch first** on the 1–2
dishes, and scans about 20 a day of them in weeks 2–3. At the end of week 3, with about ten times the
scans of week 1 (more than the four-week rows above), it re-reads the suggestion before fixing the new serving. "Did it work?" then checks the change
against the unchanged dishes.

Limits: the canteens are simulated, the near-empty over-read comes from 16 Nutrition5k plates, and the
German biases come from 16 meals.

## How the model was chosen
Every model choice below was made on the validation split, by a rule fixed before the results it judged.
(The test split was reported after each round, so round 2's list of experiments was drawn up knowing
round 1's test numbers; the choice within it was not.)

### Round 1: per-plate error was the wrong selection metric
Portion advice rests on dish averages, where a steady over-read doesn't cancel and random scatter
does. Our first rule chose the fine-tuned DINOv2-small by per-plate error on validation (29.4 g vs
34.4 g for the frozen head). By the number a decision actually rests on, the error of a 30-plate average
of leftover-sized plates, the frozen head was better on validation (**2.9 g vs 6.4 g**): the fine-tuned
model read small validation plates about 6 g high. We kept the model the rule chose (so the test numbers
stay clean), calibrated it on validation (`python -m ml.calibrate`: none / one factor / factor plus
offset in log grams, picked by 2-fold cross-validated dish-average error, which came down to 3.3 g), and
wrote the next rule around dish-average error. That calibrated model shipped on Dec 8 (test: 26.9 g per
plate, 9.1 g on dish averages).

### Round 2: a rule written before its results
Four configurations, each predicting every validation and test photo the way the app does
(`python scripts/make_gpu_notebook.py --experiment …`):

| Name | Backbone | Input size | Epochs | Seeds |
|---|---|---|---|---|
| s224e15 | DINOv2-small | 224 px | 15 | 0, 1, 2 (the Dec 8 recipe, re-run) |
| s224e30 | DINOv2-small | 224 px | 30 | 0, 1, 2 |
| b224e15 | DINOv2-base | 224 px | 15 | 0, 1 |
| s448e15 | DINOv2-small | 448 px | 15 | 0, 1 |

**The rule (written Dec 8, before any experiment result).** *Candidates:* every single run; every
experiment's seed ensemble (mean of the log predictions); the shipped model; the frozen-feature head.
*Amendment, 14:20, before any experiment result arrived:* also a blend of the shipped model and the
frozen head, because on validation one is better per plate and the other on dish averages. *Every
candidate is calibrated on validation* exactly as `ml/calibrate.py` does. *Chosen by:* the lowest 2-fold
cross-validated error of a 30-plate average of validation plates under 150 g. *Guards:* its
cross-validated per-plate error on validation is at most 1 g worse than the shipped model's; it costs at
most 4× the shipped model's computation per photo (DINOv2-base or 448 px counts as 4), so it still runs on
a laptop CPU. *It replaces the shipped model only if it beats it by at least 0.3 g.* The test split is
then scored once, for the chosen candidate; every candidate's test numbers are reported, but none of them
takes part in the choice.

**Result (Dec 9, all four finished; 17 candidates).** The best eligible candidate on validation was
**DINOv2-base, seed 1**: cross-validated dish-average error **2.6 g** against the shipped model's 3.3 g
(over the 0.3 g margin), per plate 27.1 g against 30.1 g, cost 4 (the limit), calibration "none". So it
**replaced the shipped model**. Runners-up on validation: a 30-epoch DINOv2-small run (2.7 g), the
DINOv2-base pair as an ensemble (2.7 g, but cost 8, over the limit) and the 30-epoch DINOv2-small ensemble
(2.8 g). On test, reported only: the two DINOv2-base seeds scored 26.4 and 24.8 g per plate (single
view), so the pick was the better one per plate; on dish averages the other seed was slightly better
(5.9 g vs 6.2 g). The full table: `python -m ml.experiments` (it reads the Dec 8 model's frozen
predictions from `ml/results/experiments/shipped_dec8/`), saved as `experiments_round2` in `metrics.json`.
(An interim run of the rule on Dec 8, with two of the four experiments in, kept the shipped model.)

### What round 2 taught us: validation can't choose for bias
Across the 17 candidates, validation ranks models well for **per-plate error** (Spearman 0.88 between
validation and test) but poorly for **dish-average error** (0.38, p = 0.13). The differences the rule
acted on are about the size of run-to-run noise: the two DINOv2-base seeds differ by 0.5 g on validation,
more than the 0.3 g margin, and re-running the Dec 8 recipe with the same seed gave 3.5 g instead of
3.3 g. So the winner is partly the luckier seed; the DINOv2-base pair as an ensemble (2.7 g) is the less
selection-biased estimate for that setup.

The reason is that dish-average error is mostly bias, and a few-gram bias is too small for a validation
set this size to measure: the chosen model is +0.4 g on validation plates under 150 g (session interval
−4.0 to +5.4 g) and +6.0 g on test (+1.7 to +11.9 g; +3.6 g without the two mislabelled plates). The
candidates differ by less than that uncertainty, so the rule was partly choosing on noise. Per-plate
accuracy carries over to new plates; bias has to be measured where the model is used, on enough plates.
That is the case for the pilot's cumulative scale check, and why locally weighed plates are worth more
than another round of public-data experiments. (Next time: choose by per-plate error, which validation
does rank well, and measure bias on site.)

### After the rule: a 30-epoch DINOv2-base run (reported only)
Training longer helped the small model about as much as the bigger backbone did, so a 30-epoch
DINOv2-base run (b224e30, seeds 0 and 1) was started on Kaggle on Dec 9. The round-2 rule wasn't written
for it, and choosing after seeing its result would be exactly the forking-paths problem above. So,
decided on Dec 9 before its result arrived: **it is reported only; the submission ships b224e15 seed 1.**
`python -m ml.experiments` scores it but marks it "reported only".

**Its result (Dec 9, afternoon), reported only.** Longer training helped DINOv2-base too. On validation
both seeds reach a cross-validated dish-average error of 2.4 g (shipped model: 2.6 g); on test they score
23.7 and 23.9 g per plate (shipped: 24.6 g), and 6.8 and 5.0 g on dish averages (shipped: 6.2 g). The pair
as an ensemble (cost 8, over the limit) reaches 23.3 g per plate. The dish-average numbers again move
more between seeds than between recipes. Adopting it would take a new rule written before a new
result (for example, a third seed scored once); after the hackathon, not before. The shipped model stays.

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
python -m ml.calibrate    # after a new fine-tuned model: fit its calibration on validation
python -m ml.compare --split val   # validation comparison + the app's error tables
python -m ml.experiments  # apply the round-2 selection rule to ml/results/experiments/
python -m ml.analysis --near-empty   # session intervals, label issues, the app's 80% range, failures
python -m ml.decision_eval           # does the model error change the portion advice? (CPU, ~4 min)
python -m ml.framing      # train the framing check on the shipped model (~1 h on a CPU)
python scripts/make_failure_figure.py
python scripts/download_external.py && python -m ml.external_eval   # real leftovers, ~1 h on a CPU
```

**No GPU?** `notebooks/finetune_gpu.ipynb` runs the fine-tune on a free Kaggle or Colab GPU. It carries its
own copy of the code and downloads the data itself. Upload it, turn on the GPU (and Internet on Kaggle),
Run all, then:
```
python scripts/import_finetune_results.py finetune_results.zip
```
The import installs the fine-tuned model only if it beats the frozen-feature head on the validation split
(the test split is only reported, never used to choose); a DINOv2-base model goes to `models/base/` and
then needs publishing as a release asset.
It removes any old calibration; run `python -m ml.calibrate` and `python -m ml.compare --split val` next.
After changing anything in `ml/`, rebuild the notebook with `python scripts/make_gpu_notebook.py`.
