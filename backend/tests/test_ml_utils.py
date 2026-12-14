"""Fast checks of the training-side helpers (no images, no model)."""

import numpy as np

from ml.compare import paired_bootstrap
from ml.prepare import near_neighbour_share, pick_val, sessions


def dish(t: int) -> str:
    return f"dish_{t}"


def test_dishes_minutes_apart_share_a_session():
    ids = [dish(t) for t in (1000, 1030, 1100, 5000, 5010, 9000)]
    assert [len(g) for g in sessions(ids)] == [3, 2, 1]


def test_validation_takes_whole_sessions_only():
    # 50 sessions of 10 dishes, each dish 20 s apart, sessions an hour apart.
    pool = [dish(s * 3600 + i * 20) for s in range(50) for i in range(10)]
    val = pick_val(pool)
    assert 40 <= len(val) <= 60
    for g in sessions(pool):
        assert len(set(g) & val) in (0, len(g))
    train = [d for d in pool if d not in val]
    assert near_neighbour_share(sorted(val), train) == 0.0


def test_paired_bootstrap_sees_a_clear_gain():
    rng = np.random.default_rng(1)
    y = rng.uniform(50, 400, 300)
    worse, better = y + rng.normal(0, 40, 300), y + rng.normal(0, 20, 300)
    r = paired_bootstrap(y, worse, better, draws=2000)
    assert r["mae_gain_g"] > 0 and r["ci95_g"][0] > 0
    assert r["share_of_resamples_with_gain"] > 0.99


def test_scale_factor_undoes_a_steady_over_read():
    from ml.scale_check import factor_interval, fit_factor, simulate

    rng = np.random.default_rng(2)
    y = rng.uniform(20, 400, 500)
    p = y * 1.25 * np.exp(rng.normal(0, 0.15, 500))  # reads 25% high, with per-plate noise
    assert abs(fit_factor(y[:20], p[:20]) - 0.8) < 0.08
    lo, hi = factor_interval(y[:20], p[:20], draws=500)
    assert hi < 1.0
    r = simulate(y, p, plates=20, draws=50)
    assert abs(r["under_150g_bias_g"]["after"]) < abs(r["under_150g_bias_g"]["before"])
    assert r["mae_g"]["after"] < r["mae_g"]["before"]


def test_estimator_applies_the_site_factor():
    from PIL import Image

    from ml.predict import MassEstimator

    est = MassEstimator.__new__(MassEstimator)  # no model files: stub the network
    est.crop, est.camera_zoom, est.rotations, est.grams_factor = "none", 1.0, (0, 90, 180, 270), 1.0
    est.calibration = (1.0, 0.0)
    est._predict = lambda ims: (np.full(len(ims), np.log1p(100.0)), None)
    im = Image.new("RGB", (64, 48))
    assert abs(est.grams(im) - 100.0) < 1e-6
    est.grams_factor = 0.8
    assert abs(est.grams(im) - 80.0) < 1e-6


def test_calibration_removes_a_steady_over_read_on_small_plates():
    from ml.calibrate import apply, cross_validated, fit

    rng = np.random.default_rng(3)
    y = rng.uniform(20, 400, 400)
    p = np.expm1(np.log1p(y) * 0.95 + 0.4) * np.exp(rng.normal(0, 0.1, 400))  # reads small plates high
    assert fit("none", y, p) == (1.0, 0.0)
    q = apply(p, fit("loglin", y, p))
    small = y < 150
    assert abs((q - y)[small].mean()) < abs((p - y)[small].mean()) / 2
    assert cross_validated("loglin", y, p)["dish_average_error_g"] < cross_validated("none", y, p)["dish_average_error_g"]


def test_estimator_applies_a_saved_calibration():
    from PIL import Image

    from ml.predict import MassEstimator

    est = MassEstimator.__new__(MassEstimator)
    est.crop, est.camera_zoom, est.rotations, est.grams_factor = "none", 1.0, (0,), 1.0
    est._predict = lambda ims: (np.full(len(ims), np.log1p(100.0)), None)
    est.calibration = (1.0, 0.0)
    assert abs(est.grams(Image.new("RGB", (32, 32))) - 100.0) < 1e-6
    est.calibration = (1.0, float(np.log(0.9)))  # roughly 10% lower
    assert 89 < est.grams(Image.new("RGB", (32, 32))) < 91


def test_scale_check_leave_one_out_is_not_in_sample():
    """The weekly check reports the corrected error on plates the factor wasn't fitted on."""
    import numpy as np

    from ml.scale_check import fit_factor, leave_one_out

    rng = np.random.default_rng(0)
    w = rng.uniform(40, 250, 20)
    p = w * 1.25 * rng.lognormal(0, 0.2, 20)  # reads ~25% high, noisily
    q = leave_one_out(w, p)
    in_sample = np.abs(p * fit_factor(w, p) - w).mean()
    assert np.abs(q - w).mean() >= in_sample  # held-out error is never flattered
    assert abs((q - w).mean()) < abs((p - w).mean())  # but the correction still removes most of the bias


def test_site_report_suggests_a_factor_only_for_a_clear_bias():
    import numpy as np

    from ml.scale_check import site_report

    rng = np.random.default_rng(1)
    w = rng.uniform(20, 140, 40)
    assert site_report(w[:5], w[:5]) == {"plates": 5, "min_plates": 10, "ready": False}
    high = site_report(w, w * 1.3 * rng.lognormal(0, 0.1, 40))  # reads 30% high
    assert high["clear_bias"] and 0.7 < high["suggested_factor"] < 0.83 and high["mae_g_after"] < high["mae_g"]
    none = site_report(w, w * rng.lognormal(0, 0.1, 40))  # no bias
    assert not none["clear_bias"] and none["suggested_factor"] == 1.0
    p = w * 1.3 * np.random.default_rng(2).lognormal(0, 0.1, 40)
    rep = site_report(w, p)
    assert rep["fitted_on"] == "leftover_sized" and rep["plates_fitted"] == int((p < 150).sum())


def test_reframe_keeps_the_photo_size_and_changes_what_it_shows():
    from PIL import Image

    from ml.framing import PROBES, reframe

    rng = np.random.default_rng(0)
    im = Image.fromarray(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8))
    for name, settings in PROBES.items():
        out = reframe(im, **settings)
        assert out.size == im.size
        same = np.array_equal(np.asarray(out), np.asarray(im))
        assert same == (name == "untouched")


def test_framing_limits_respect_the_false_warning_budget():
    from ml.framing import choose_limits, warns

    rng = np.random.default_rng(1)
    names = np.array(["untouched"] * 200 + ["closer_1.5x"] * 200)
    pred = np.zeros((400, 3))
    pred[:200] = rng.normal(0, [0.05, 4, 0.03], (200, 3))       # well framed: small predicted changes
    pred[200:, 0] = np.log(1.5) + rng.normal(0, 0.05, 200)      # too close
    lim = choose_limits(pred, names, budget=0.05)
    w = warns(pred, **lim)
    assert w[:200].mean() <= 0.05 and w[200:].mean() > 0.9


def test_framing_head_is_only_used_with_the_model_it_was_trained_on(tmp_path):
    from ml.framing import FramingHead, test_pattern

    ref = np.ones(8, dtype=np.float32)
    np.savez(tmp_path / "framing_head.npz", mean=np.zeros(8), scale=np.ones(8), weights=np.zeros((8, 3)),
             bias=np.zeros(3), pattern_embedding=ref, max_log_zoom=np.array(0.2), max_tilt=np.array(20.0),
             max_shift=np.array(0.2))
    assert test_pattern().size == (224, 224)
    assert FramingHead.load(tmp_path / "framing_head.npz", lambda im: ref * 2) is not None   # same direction
    assert FramingHead.load(tmp_path / "framing_head.npz", lambda im: -ref) is None          # another model
    assert FramingHead.load(tmp_path / "missing.npz", lambda im: ref) is None
    head = FramingHead(tmp_path / "framing_head.npz")
    assert head.check(np.zeros(8)).ok


def test_framing_check_can_be_retrained_on_a_sites_own_photos():
    """ml.framing.fit_site runs end to end on a handful of photos (a stand-in embedder, no model)."""
    from PIL import Image

    from ml.framing import fit_site, warns

    def embed(ims):  # coarse grey thumbnails stand in for the model's embedding
        x = np.stack([np.asarray(im.convert("L").resize((12, 12)), dtype=np.float32).ravel() / 255 for im in ims])
        return x, np.zeros(len(ims))

    rng = np.random.default_rng(0)
    photos = []
    for _ in range(8):  # a light plate with some food on a darker table
        a = np.full((96, 128, 3), 60, np.uint8)
        yy, xx = np.mgrid[:96, :128]
        a[(yy - 48) ** 2 + (xx - 64) ** 2 < 40 ** 2] = 230
        a[(yy - 48 - rng.integers(-8, 8)) ** 2 + (xx - 64 - rng.integers(-8, 8)) ** 2 < 15 ** 2] = (150, 90, 40)
        photos.append(Image.fromarray(a))
    mean, scale, ridge, limits, oof = fit_site(embed, photos, [str(i) for i in range(8)], augs=4, folds=2)
    assert set(limits) == {"max_log_zoom", "max_tilt", "max_shift"}
    assert oof["untouched"]["warned"] <= 0.05 + 1e-9  # the false-warning budget holds out of fold
    pred = ((embed(photos)[0] - mean) / scale) @ ridge.coef_.T + ridge.intercept_
    assert pred.shape == (8, 3) and warns(pred, **limits).dtype == bool

    # embedded once, refitted on subsets (experiments), and a margin widens every limit
    from ml.framing import fit_site_from, site_embeddings, subset

    e = site_embeddings(embed, photos, [str(i) for i in range(8)], augs=4)
    part = subset(e, [0, 2, 4, 6])
    assert len(part["x"]) == 16 and set(part["image"].tolist()) == {0, 2, 4, 6} and len(part["xp"]) == 4 * 5
    _, _, _, base, _ = fit_site_from(part, folds=2)
    _, _, _, wide, _ = fit_site_from(part, folds=2, margin=1.5)
    assert all(abs(wide[k] - 1.5 * base[k]) < 1e-9 for k in base)
