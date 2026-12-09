# Running, deploying and setting up Platewise

Part of [Platewise](../README.md).

## Run it
Needs Python 3.10+ (tested on 3.12), Node 18+, about 1.5 GB of free memory, and internet access on
the first run (the model download, and a few small files from Hugging Face the first time the model loads).
```
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # CPU build: avoids ~2.5 GB of CUDA wheels
pip install -r requirements.txt
python scripts/fetch_model.py             # the shipped model, 174 MB, checksum-checked (see below)
cd frontend && npm install && npm run build && cd ..
python -m backend.app.seed --simulate     # demo: Singapore menu + labelled simulated history
# python -m backend.app.seed              # a real canteen: the menu only (then edit it on the Menu page)
uvicorn backend.app.main:app --port 8000  # open http://localhost:8000
```
The first scan (or `/api/health`) loads the model, which takes a few seconds. For frontend development,
run `npm run dev` in `frontend/` (proxies `/api` to port 8000) and open port 5173; on the same Wi-Fi a
phone can open the capture page at the machine's IP.

The shipped model is a fine-tuned DINOv2-base (174 MB at float16), too large to commit, so
`scripts/fetch_model.py` downloads it from the
[GitHub release](https://github.com/roasteduck04/platewise/releases/tag/model-dinov2-base-v1) into
`models/base/` and checks its SHA-256; the Docker image does this at build time. It reads one photo
(four turns) in about 0.9 s on a laptop CPU, loads in about 15 s and uses about 1 GB of memory. If it isn't fetched, the
app runs the committed fine-tuned DINOv2-small in `models/` (45 MB; 0.3 s a photo, about 0.6 GB; a few
grams less accurate, see [MODEL.md](MODEL.md#accuracy-on-held-out-plates)),
and without either it falls back to the 8 KB frozen-feature head. Models you train yourself
([MODEL.md](MODEL.md#train-the-model)) go to `data/models/` and take priority over both, so a machine that
has trained or imported one runs that instead. `/api/health` names the model in use, its file and the
first digits of its SHA-256 (the release file's start with `30b02efbc2a0`), and the server logs the same
when the model loads. Without a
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
| `PLATE_DB`, `PLATE_UPLOADS`, `PLATE_MODEL_DIR` | `data/…`, first of `data/models/`, `models/base/`, `models/` that holds a model | Where the database, photos and model live. |
| `PLATE_CORS` | localhost:5173 | Allowed origins for the dev frontend. |

Photo links carry a per-photo signature when an admin token is set, so they work in the tray log without
exposing the token. Photos show plates, not people: mount the camera so diners' faces are out of frame.

## Deploy
The `Dockerfile` builds the web app and serves everything from one container on `$PORT` (default 7860),
with CPU-only PyTorch. Works on Hugging Face Spaces (Docker SDK; the free CPU tier has 16 GB), Fly.io or
any host with at least 2 GB of memory (free 512 MB tiers are too small for PyTorch).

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
shrinks quickly with more trays, as long as the weekly scale check keeps bias in view (see [MODEL.md](MODEL.md#accuracy-on-held-out-plates)).
The dashboard gives advice once a dish has 30 trays at its current serving, and the scan page shows each
dish's count for the week ("12/30"), so one person can scan in quiet moments rather than at the peak. The
scan page keeps the last dish picked, so a run of plates from one stall is: open camera, shoot, Analyse.
Savings on the dashboard count scanned trays only, so with sampling the real saving is larger.

**How the advice guards against the model's bias.** A model that reads plates high (see
[MODEL.md](MODEL.md#accuracy-on-held-out-plates)) would make diners look as if they ate less and push cuts
too deep. So advice is computed as if every reading were high by the model's known over-read at that
reading (from validation residuals), and the new serving
is set from the upper end of the 85th percentile's sampling range. A cut that only exists without that
allowance is listed as "not suggested yet: weigh a few plates first". Each dish gets one card: the option
that saves most leads, and any other option (a small serving instead of a cut) is folded under it.
