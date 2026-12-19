# Running, deploying and setting up ScrapScale

Part of [ScrapScale](../README.md).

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
The server loads the model in the background when it starts (about 15 s); meanwhile `/api/health`
answers at once with `"loading": true`, and the header shows "Model loading…". For frontend development,
run `npm run dev` in `frontend/` (proxies `/api` to port 8000) and open port 5173; on the same Wi-Fi a
phone can open the capture page at the machine's IP.

The shipped model is a fine-tuned DINOv2-base (174 MB at float16), too large to commit, so
`scripts/fetch_model.py` downloads it from the
[GitHub release](https://github.com/roasteduck04/scrapscale/releases/tag/model-dinov2-base-v1) into
`models/base/` and checks its SHA-256; the Docker image does this at build time. It reads one photo
(four turns) in about 1 s on a laptop CPU, loads in about 15–20 s and uses about 1 GB of memory. Scans queue for the
model one at a time (`PLATE_MODEL_CONCURRENCY`), since each run already uses every core; run **one server
process** (one uvicorn worker): each extra worker would load its own 1 GB copy. A small framing check
(`models/base/framing_head.npz`, trained by `python -m ml.framing`) rides on the same forward pass and
refuses to save a photo that looks too close, too far, tilted or off centre unless staff tap "Save
anyway". If it isn't fetched, the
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
| `PLATE_ADMIN_TOKEN` | unset (open) | Needed to edit the menu, delete trays, open the tray log and its photos, and use the Setup page's Apply, Remove and Retrain buttons. **Required** wherever anyone but the canteen's staff can reach the app; each device asks for it once. |
| `PLATE_SCAN_TOKEN` | unset (open) | Needed to record trays. Set up the mounted phone once by opening `/#/capture?key=<token>`. |
| `PLATE_PHOTO_DAYS` | 30 | Days tray photos are kept (to check estimates), then deleted; the grams stay. `0` = never store photos. |
| `PLATE_CAMERA_ZOOM` | 1.0 | Camera calibration, from `scripts/calibrate_camera.py`. |
| `PLATE_EMPTY_G` | unset | What the model reads for this site's empty plate (also from the calibration); readings near it offer "record as clean". |
| `PLATE_GRAMS_FACTOR` | 1.0 | Site scale correction, from `scripts/check_scale.py`. A factor applied on the Setup page overrides it for the model it was measured on (it is stored per model, since a new model has a new bias); **Remove the correction** there goes back to this value. |
| `PLATE_FRAMING_HEAD` | unset | This stand's own framing check, from `python -m ml.framing --site photos/`. A check retrained on the Setup page overrides it. Unset: the check trained on Nutrition5k's camera rig, which warns too often at a new site. |
| `PLATE_FOOD_COST_PER_KG` | unset | Average ingredient cost per kg of cooked food; savings are then also shown in dollars. |
| `PLATE_DEMO` | 1 (Docker only) | `1`: on every start, reset to the menu plus simulated history (visitors' scans too), photos off, in a separate `data/demo.db`. `0`: a real canteen, data kept in `data/app.db`. A forgotten `0` shows the demo but never resets the real database; outside Docker, `seed --reset` refuses while real trays exist unless given `--force`. |
| `PLATE_MODEL_CONCURRENCY` | 1 | Scans the model reads at the same time; the rest wait their turn. |
| `TZ` | Asia/Singapore in Docker | Timestamps are local time; set it when running without Docker on a server in another zone. |
| `ANTHROPIC_API_KEY` | unset | Turns on the vision model (dish detection and a comparison estimate). Or `ant auth login` with `PLATE_VISION_LLM=on`. |
| `PLATE_VISION_LLM` | auto | `on` / `off` / `auto` (on when an API key is set). |
| `PLATE_VISION_SAMPLE` | 0.1 | When the dish is picked by hand, the share of trays also sent to the vision model for comparison (it takes seconds). |
| `PLATE_DB`, `PLATE_UPLOADS`, `PLATE_MODEL_DIR` | `data/…`, first of `data/models/`, `models/base/`, `models/` that holds a model | Where the database, photos and model live. |
| `PLATE_CORS` | localhost:5173 | Allowed origins for the dev frontend. |

Photo links carry a per-photo signature when an admin token is set, so they work in the tray log without
exposing the token. Photos show plates, not people: mount the camera so diners' faces are out of frame.
The dashboard's figures (`/api/stats`, the menu) are readable without a token, so anyone with the address
can see a canteen's waste numbers; keep the address internal if that matters.

## Deploy
The `Dockerfile` builds the web app and serves everything from one container on `$PORT` (default 7860),
with CPU-only PyTorch. Works on any Docker host with at least 2 GB of memory, such as Fly.io or Hugging Face Spaces
(which now appears to need a paid plan for Docker). Free 512 MB tiers are too small for PyTorch.

**Web demo without a server:** `python scripts/build_demo.py` builds the app's own screens with recorded responses, published on
GitHub Pages at https://roasteduck04.github.io/scrapscale/ (the `gh-pages` branch).

A public demo with the live model (resets on every start, no photos stored):
```
docker build -t scrapscale . && docker run -p 7860:7860 scrapscale
```
A real canteen (menu only, data kept in a volume, editing and scanning protected):
```
docker run -p 7860:7860 -e PLATE_DEMO=0 -e PLATE_ADMIN_TOKEN=<long random> -e PLATE_SCAN_TOKEN=<another> \
  -v scrapscale-data:/app/data scrapscale
```
Without the `-v` volume, all trays are lost when the container restarts.

**Backups.** The Tray log's **Download CSV** (admin token) exports every real tray: dish, stall, grams,
method, model and notes, for reports and as a plain-text copy of the measurements. For a full copy of the
database (menu and portion history too), run a daily:
```
docker exec <container> python -c "import sqlite3; sqlite3.connect('data/app.db').backup(sqlite3.connect('data/backup.db'))"
```
and copy `data/backup.db` off the machine.

## Setting up at a canteen
1. **Camera:** an old phone or tablet on a stand above the tray return, pointing straight down, high enough
   that a whole plate fits with a small border. Open the capture page in its browser.
2. **Calibrate once:** photograph the canteen's standard plate empty from that stand, then run
   `python scripts/calibrate_camera.py empty.jpg` and set the `PLATE_CAMERA_ZOOM` and `PLATE_EMPTY_G` it
   prints. The first matches the camera's framing to the training photos; the second is what the model
   reads for the empty plate, used to flag possible clean plates. Re-run it if the stand moves.
3. **Framing check for this stand (in the app):** on the first day, scan about 50 normal returned plates
   from the stand as usual (tap **Save anyway** when the check asks for a retake on a photo that looks
   fine), then press **Retrain** on the **Setup** page. It retrains the "retake this photo?" check on this
   stand's saved photos in the background (a few minutes on a laptop CPU; scanning keeps working), shows
   how it scores on photos it held out, and is kept across restarts. Without it, the check trained on the
   dataset's camera rig warns far too often at a new site (86% of normal photos at one test site). Retrained
   on 50 different plates from a fixed camera, it warned on about 6% (3–13% depending on the plates);
   with fewer it is less steady, so take the 50. The Setup page then shows how many scans were saved
   despite a warning; above 15%, retrain on more photos or check the stand. It needs tray photos to be kept
   (`PLATE_PHOTO_DAYS` > 0). The new check is used only if it warns on at most 15% of the photos it held
   out; **Use the default check** goes back. It is saved next to the database (`<db name>.framing_head.npz`)
   and dropped automatically after a model update (the Setup page then asks for a retrain). Without the
   app: `python -m ml.framing --site photos/` and `PLATE_FRAMING_HEAD`.
4. **Menu:** enter each dish's standard serving and any inedible weight (bones, shells) on the Menu page.
   Optionally add how many plates of each dish are sold a day (from the till): staff scan only a
   sample, and with this number the dashboard also shows each suggestion's saving across every plate sold.
5. **Scan:** for each returned plate, pick the dish and tap **Analyse tray**, or **Clean plate** if nothing is
   left (recorded as exactly zero, no photo needed). Optionally tap what's mostly left.
6. **Weekly scale check (in the app):** after scanning a plate, put it on a kitchen scale and type the
   reading on the scan result (**Weighed it on the scale?**; the empty plate's or bowl's weight is
   remembered per dish and subtracted; take cutlery, tissues and cups off first). Plates weighed later can
   be added from the Tray log. Do about 20 a week. The **Setup** page adds up every week so far: how far off the model is
   at this site, how well that is known yet (20 plates: about ±7 g; 100 plates: about ±3 g), and, once the
   bias is clear (its 95% interval excludes 1.0), an **Apply** button that corrects every reading by this
   model, past and future. Its list of weighed plates flags any far off the usual ratio (usually a wrong
   plate weight) so they can be removed. Without the app: a CSV per week and `python scripts/check_scale.py week1.csv …`
   (same calculation, `ml.scale_check.site_report`), then `PLATE_GRAMS_FACTOR`.
7. **Mistakes at the tray return:** a wrong dish or a bad photo can be undone from the scan result for 15
   minutes with the scan key; older trays are deleted from the Tray log (admin token).

**You don't need every tray.** Portion decisions rest on per-dish averages, and the error of an average
shrinks quickly with more trays, as long as the weekly scale check keeps bias in view (see [MODEL.md](MODEL.md#accuracy-on-held-out-plates)).
The dashboard gives advice once a dish has 30 trays at its current serving, and the scan page shows each
dish's count for the week ("12/30"), so one person can scan in quiet moments rather than at the peak. The
scan page keeps the last dish picked, so a run of plates from one stall is: open camera, shoot, Analyse.
The dashboard shows savings for the scanned trays and, once dishes have plates sold a day on the menu, for every plate sold.

**How the advice guards against the model's error.** A model that reads plates high (see
[MODEL.md](MODEL.md#accuracy-on-held-out-plates)) would make diners look as if they ate less and push cuts
too deep. So the new serving is set from the upper end of the 85th percentile's sampling range (a margin
for the error of a few dozen trays), and where validation shows a clear over-read at the dish's typical
reading (at least two standard errors, resampling capture sessions) the advice also allows for it; a cut
that only exists without that allowance is listed as "not suggested yet: weigh a few plates first". Cuts
smaller than 20 g or 5% of the serving aren't suggested: too small to be worth retraining staff for. Each
dish gets one card: the option that saves most leads, and any other option (a small serving instead of a
cut) is folded under it. Until a dish has 30 trays at its current serving, the card says how many it has.
Dishes taken off the menu keep their history but get no advice; adding a dish back under the same name
restores it.
