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
