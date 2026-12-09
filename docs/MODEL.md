# Model: accuracy, methodology and robustness

Part of [Platewise](../README.md). Every number here is in [`ml/results/metrics.json`](../ml/results/metrics.json).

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

The app's model was chosen on validation by a rule written down before any result
([How the model was chosen](#how-the-model-was-chosen)); the test split was then scored once. What it
does and doesn't win, on the same 502 test plates (paired bootstrap over plates, `python -m ml.compare`):

- **Against the frozen head:** **7.6 g lower error per plate** (95% interval 5.1 to 10.1 g; closer to
  the scale on 61% of plates), 14.6 g vs 18.3 g on leftover-sized plates, and 98% vs 95% on the
  same-plate test below. **On dish averages it ties:** the error of a 30-plate average of plates under
  150 g is 6.2 g vs 5.9 g (difference −0.3 g, 95% interval −1.9 to +1.3 g). Both read small plates high
  (+6.0 g vs +5.1 g), and averaging doesn't remove a bias.
- **Against the Dec 8 model:** 2.3 g lower per plate (0.6 to 4.0 g) and 2.9 g lower on dish averages
  (1.5 to 4.3 g).

It is 174 MB, so it is a GitHub release asset fetched by `scripts/fetch_model.py` (checksum-checked); it
reads a photo in about 0.9 s on a laptop CPU. It was trained on a free Kaggle T4 GPU: 15 epochs, about
40 minutes per run.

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
  eaten, so it's the same question run backwards (`python -m ml.pairs`).
- **Bias on test.** It reads plates under 150 g about **+6 g** high on test (+3 g across all plates under
  400 g), while on validation it is close to unbiased (+0.4 g). Test and validation come from different
  capture sessions, and a canteen will differ more again, so a correction fitted elsewhere is no
  substitute for measuring on site ([what round 2 taught us](#what-round-2-taught-us-validation-cant-choose-for-bias)).
- **The pilot's check for bias: a weekly scale check.** Weigh about 20 plates, photograph them, and run
  `python scripts/check_scale.py weighed.csv`. It fits one correction factor (median of weighed ÷
  predicted) and recommends `PLATE_GRAMS_FACTOR` only when the bias is clear (its 95% interval excludes
  1.0). It reports the corrected error leave-one-out (each plate corrected by a factor fitted on the
  others), since scoring the factor on the plates it was fitted on would flatter it. Simulated on the test split (`python -m ml.scale_check`: fit on 20 random plates, score the other
  482, 1,000 times), the check acts in only 6% of simulated weeks (also 6% with 40 plates) and leaves the
  30-plate average error where it was (6.3 g; 7.7 g in the worst 5% of weeks). One factor can't remove a
  bias that is +7 g on small plates and −34 g on large ones. Read that as a best case: the simulation fits
  and scores on the same kind of plates, which a real canteen won't match. Its main value is measuring the
  local gap; the weighed plates are then training data for a local model, which is the real fix.
- **What the app shows:** each estimate carries the model's typical error *at that reading* ("42 g ± 7 g"),
  and a note where the model tended to read high or low by 5 g or more. Both come from validation
  residuals (`error_tables` in `metrics.json`, from `python -m ml.compare --split val`), never from test
  plates, and so do the bias allowances in the portion advice. Each model has its own table, so the small
  fallback model shows its own errors. Once a site sets `PLATE_GRAMS_FACTOR`, the note is replaced by the
  site's own correction.
- **Regression to the mean:** the model over-estimates nearly empty plates and under-estimates very full
  ones. Nutrition5k has no empty plates, so an empty plate still reads as some grams. Two guards: a
  **Clean plate** button (pick the dish, one tap, no photo needed) records exactly zero, and the one-time
  calibration records what the model reads for the site's empty plate. Readings close to it get a
  "looks clean, record zero?" prompt.
- **Validation is grouped by capture session.** Nutrition5k dish ids are timestamps, and plates were
  built one ingredient at a time, so neighbouring dishes are often the same plate with one more item. A
  random split put 86% of validation dishes within a minute of a training dish (validation looked
  easier than it is). Validation takes whole capture sessions: 0% are that close (test: 3.8%).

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
- **Camera too close:** this still fails, because part of the plate is outside the photo. The setup guide
  and the calibration script both say to fit the whole plate in frame.

**The same three cases on Singapore food.** We ran the app's model on public photos of full hawker plates
(Wikimedia Commons; not weighed, so this checks the setup, not accuracy). Framed like the stand
(overhead, whole plate in frame), an economy-rice plate reads 544 g, on the scale of a full plate. From
too far, a chicken-rice plate reads 215 g (low, as an uncalibrated high camera does above); from too close,
with the plate's edges cut off, another reads 726 g, more than the
loaded economy-rice plate. The app doesn't detect angled or badly framed photos; the fixed stand and the one-time
calibration are what keep photos in the supported setup. Strongly angled photos (not shown) gave 396 g and
654 g. Accuracy on Singapore leftovers is still unmeasured until a site's first weighed scale check.

![Three public photos of Singapore dishes: framed like the stand (544 g), camera too far (215 g), camera too close (726 g)](local-photos.png)

### An experiment that didn't work
Cropping every photo to its own plate (`--crop plate`) should remove camera distance. Instead it almost
doubled the test error (34.5 g to 64.5 g, measured on the earlier single-view model, before turn
augmentation). It was just as clearly worse on validation (58.2 g vs 35.8 g), so dropping it didn't rest
on the test split. Plates and bowls differ in size, so how big the food looks to a
fixed camera is real information. We kept the fixed camera and calibrate it once per site instead.

## How the model was chosen
Every choice below was made on the validation split, by a rule fixed before the results it judged.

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

### Round 2: a rule written before any result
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

The reason is that dish-average error is mostly bias, and bias moves between capture sessions: the chosen
model is +0.4 g on validation plates under 150 g and +6.0 g on test. Per-plate accuracy carries over to
new plates; bias has to be measured where the model is used. That is the case for the pilot's weekly
scale check, and why locally weighed plates are worth more than another round of public-data
experiments.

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
```

**No GPU?** `notebooks/finetune_gpu.ipynb` runs the fine-tune on a free Kaggle or Colab GPU. It carries its
own copy of the code and downloads the data itself. Upload it, turn on the GPU (and Internet on Kaggle),
Run all, then:
```
python scripts/import_finetune_results.py finetune_results.zip
```
The import installs the fine-tuned model only if it beats the current one on the validation split (the
test split is only reported, never used to choose).
It removes any old calibration; run `python -m ml.calibrate` and `python -m ml.compare --split val` next.
After changing anything in `ml/`, rebuild the notebook with `python scripts/make_gpu_notebook.py`.
