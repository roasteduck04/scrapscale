# Model: accuracy, methodology and robustness

Part of [Platewise](../README.md). Every number here is in [`ml/results/metrics.json`](../ml/results/metrics.json).

## Accuracy on held-out plates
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

![Model estimate vs weighed grams on 502 test photos, and average error by plate weight](model-accuracy.png)

![Eight test plates from small to large, each with its weighed and estimated grams](model-examples.png)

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
  **+14 g** (+13 g on those under 150 g), so averaged over 30 leftover-sized plates its error is **13 g**,
  against **6 g** for the frozen model (bias +5 g).
- **Did validation warn us?** Partly. Over all validation plates its bias was small (+1 g mean, +3%
  median), which is what the selection rule looked at. On leftover-sized validation plates it was already
  +6 g, and the frozen model's dish-average error was smaller there too: **2.9 g vs 6.4 g** (per plate the
  two were level, 15.2 g vs 14.9 g; `python -m ml.compare --split val`). So by the number a portion decision
  actually rests on, the frozen model was the better choice on both validation and test. We kept the
  fine-tuned model because the rule was fixed in advance, and changing the shipped model after seeing
  test results is exactly what that rule exists to prevent. The lesson for the pilot: choose models by the
  dish-average error on locally weighed plates, not by per-plate error. Both models will carry their own
  bias on Singapore food anyway, which is what the weekly scale check is for.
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

Full numbers: [`ml/results/metrics.json`](../ml/results/metrics.json); every test prediction:
[`ml/results/test_predictions.csv`](../ml/results/test_predictions.csv) (`python scripts/make_figures.py`), and
both models side by side in [`ml/results/test_predictions_both.csv`](../ml/results/test_predictions_both.csv)
(`python -m ml.compare`). The fine-tune log, all three runs: [`ml/results/finetune_log.txt`](../ml/results/finetune_log.txt)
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
