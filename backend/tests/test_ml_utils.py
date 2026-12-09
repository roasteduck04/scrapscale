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
    import importlib.util
    from pathlib import Path

    import numpy as np

    spec = importlib.util.spec_from_file_location("check_scale", Path(__file__).resolve().parents[2] / "scripts" / "check_scale.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rng = np.random.default_rng(0)
    w = rng.uniform(40, 250, 20)
    p = w * 1.25 * rng.lognormal(0, 0.2, 20)  # reads ~25% high, noisily
    q = mod.leave_one_out(w, p)
    in_sample = np.abs(p * mod.fit_factor(w, p) - w).mean()
    assert np.abs(q - w).mean() >= in_sample  # held-out error is never flattered
    assert abs((q - w).mean()) < abs((p - w).mean())  # but the correction still removes most of the bias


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
