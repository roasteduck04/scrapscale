# Plate Waste Tracker

Photograph returned trays at a canteen, estimate how much food was left on each plate, and show canteen
operators which dishes and portion sizes create the most waste, so they can cut it at the source.

Built for Arbiter Hacks V1 (Rethinking Waste track). Work in progress.

## Repository layout
- `ml/` – model training and evaluation (food mass estimation from a top-down photo)
- `backend/` – FastAPI service: photo upload, dish identification, leftover estimate, waste data
- `frontend/` – web app: phone capture page and operator dashboard
- `scripts/` – data download and utilities
- `data/` – downloaded datasets (not committed)

## Getting the data
```
python scripts/download_nutrition5k.py --out data/nutrition5k
```
This downloads Nutrition5k's overhead RGB images (about 1.45 GB), dish metadata and train/test splits.
Re-run it to resume an interrupted download.

## Data credit
This project uses the **Nutrition5k** dataset by Google Research, released under the
[Creative Commons Attribution 4.0 licence](https://creativecommons.org/licenses/by/4.0/).
Source: https://github.com/google-research-datasets/Nutrition5k

> Thames, Q., Karpur, A., Norris, W., Xia, F., Panait, L., Weyand, T., Sim, J. (2021).
> Nutrition5k: Towards Automatic Nutritional Understanding of Generic Food. In Proceedings of the
> IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 8903–8911.

We use the overhead RGB images and per-dish total mass (grams). No dataset files are redistributed here.
