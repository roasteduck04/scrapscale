import io
from datetime import datetime

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.app import estimators, seed, stats
from backend.app.config import Settings
from backend.app.main import create_app


def jpeg() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (200, 180, 150)).save(buf, format="JPEG")
    return buf.getvalue()


class FakeVision:
    def __init__(self, dish="Chicken rice", fraction=0.25, inedible_only=False):
        self.reading = estimators.TrayReading(dish=dish, leftover_fraction=fraction,
                                              inedible_only=inedible_only, notes="some rice left")
        self.calls = 0

    def read(self, img, menu):
        self.calls += 1
        return self.reading


class FakeMass:
    name = "fake"

    def __init__(self, grams=50.0):
        self.g = grams

    def grams(self, img):
        return self.g


@pytest.fixture
def make_client(tmp_path):
    def _make(vision=None, mass=None):
        settings = Settings(db_path=tmp_path / "t.db", upload_dir=tmp_path / "up", model_dir=tmp_path / "m",
                            vision_llm="off")
        app = create_app(settings, vision=vision, mass_model=mass)
        app.state.conn.execute("DELETE FROM menu_items")
        seed.seed_menu(app.state.conn)
        return TestClient(app)
    return _make


def chicken_rice_id(client):
    return next(m["id"] for m in client.get("/api/menu").json() if m["name"] == "Chicken rice")


def post_tray(client, **form):
    return client.post("/api/trays", files={"photo": ("t.jpg", jpeg(), "image/jpeg")},
                       data={k: str(v) for k, v in form.items()})


def test_health_reports_estimators(make_client):
    assert make_client().get("/api/health").json() == {"ok": True, "vision_llm": False, "mass_model": None}
    assert make_client(FakeVision(), FakeMass()).get("/api/health").json()["mass_model"] == "fake"


def test_manual_tray_needs_dish_and_fraction(make_client):
    c = make_client()
    r = post_tray(c, leftover_fraction=0.5)
    assert r.status_code == 422 and "identify the dish" in r.json()["detail"]
    r = post_tray(c, menu_item_id=chicken_rice_id(c))
    assert r.status_code == 422 and "no estimator" in r.json()["detail"]
    r = post_tray(c, menu_item_id=chicken_rice_id(c), leftover_fraction=0.5)
    assert r.status_code == 201
    t = r.json()
    assert t["method"] == "manual" and t["leftover_g"] == 190.0
    assert t["waste_g"] == 175.0  # 15 g of bones are not avoidable waste
    assert c.get(t["photo_url"]).status_code == 200


def test_vision_identifies_dish_and_estimates(make_client):
    vision = FakeVision(fraction=0.25)
    c = make_client(vision=vision)
    t = post_tray(c).json()
    assert t["name"] == "Chicken rice" and t["dish_method"] == "vision_llm"
    assert t["method"] == "vision_llm" and t["leftover_g"] == 95.0 and t["llm_leftover_g"] is None


def test_model_estimate_keeps_llm_for_comparison(make_client):
    c = make_client(vision=FakeVision(fraction=0.25), mass=FakeMass(60))
    t = post_tray(c).json()
    assert t["method"] == "model" and t["leftover_g"] == 60.0 and t["llm_leftover_g"] == 95.0


def test_manual_answers_skip_the_llm(make_client):
    vision = FakeVision()
    c = make_client(vision=vision)
    post_tray(c, menu_item_id=chicken_rice_id(c), leftover_fraction=0.1)
    assert vision.calls == 0


def test_unknown_dish_from_vision_asks_user(make_client):
    c = make_client(vision=FakeVision(dish="unknown"))
    assert post_tray(c).status_code == 422


def test_bad_inputs(make_client):
    c = make_client()
    r = c.post("/api/trays", files={"photo": ("t.jpg", b"not an image", "image/jpeg")},
               data={"menu_item_id": "1", "leftover_fraction": "0.2"})
    assert r.status_code == 422
    assert post_tray(c, menu_item_id=chicken_rice_id(c), leftover_fraction=1.5).status_code == 422
    assert post_tray(c, menu_item_id=9999, leftover_fraction=0.5).status_code == 422


def test_portion_change_is_logged(make_client):
    c = make_client()
    cid = chicken_rice_id(c)
    assert c.patch(f"/api/menu/{cid}", json={"portion_g": 330}).json()["portion_g"] == 330
    changes = c.get("/api/stats").json()["portion_changes"]
    assert len(changes) == 1 and changes[0]["old_g"] == 380 and changes[0]["new_g"] == 330
    assert c.post("/api/menu", json={"name": "Chicken rice", "portion_g": 300}).status_code == 409


def test_simulated_trays_hidden_from_log_by_default(make_client):
    c = make_client()
    seed.simulate(c.app.state.conn, days=3, end=datetime(2026, 12, 1))
    assert c.get("/api/trays").json() == []
    assert len(c.get("/api/trays?include_simulated=true&limit=5").json()) == 5


def test_delete_tray_removes_photo(make_client, tmp_path):
    c = make_client()
    t = post_tray(c, menu_item_id=chicken_rice_id(c), leftover_fraction=0.2).json()
    assert c.delete(f"/api/trays/{t['id']}").status_code == 204
    assert not (tmp_path / "up" / t["photo"]).exists()
    assert c.get(f"/api/trays/{t['id']}").status_code == 404


def test_stats_and_suggestions_on_simulated_data(make_client):
    c = make_client()
    seed.simulate(c.app.state.conn, days=28, end=datetime(2026, 12, 1))
    s = c.get("/api/stats?days=28").json()
    assert s["totals"]["trays"] > 1000 and 0.05 < s["totals"]["waste_share"] < 0.35
    assert len(s["daily"]) == 28
    assert abs(sum(d["share_of_total"] for d in s["by_dish"]) - 1) < 1e-6
    for sug in s["suggestions"]:
        assert sug["suggested_portion_g"] < sug["current_portion_g"]
        assert sug["projected_saving_kg_per_week"] > 0
    change = s["portion_changes"][0]
    assert change["after_avg_waste_g"] < change["before_avg_waste_g"]
    # Chicken rice was already cut to 330 g; trays at the old 380 g must not drive a new suggestion.
    assert all(sug["name"] != "Chicken rice" for sug in s["suggestions"])


def test_suggestion_rule():
    dish = {"menu_item_id": 1, "name": "X", "portion_g": 400.0, "avg_waste_g": 100.0, "waste_share": 0.25, "trays": 70}
    (s,) = stats.suggestions([dish], days=7)
    assert s["suggested_portion_g"] == 330  # (400 - 100) * 1.1 = 330
    assert s["projected_saving_kg_per_week"] == pytest.approx(70 * 70 / 1000)
    assert stats.suggestions([{**dish, "trays": 5}], days=7) == []
    assert stats.suggestions([{**dish, "avg_waste_g": 40.0}], days=7) == []  # 10% < 15% threshold
    # only trays at the current portion count: 70 trays, but just 8 at today's serving
    assert stats.suggestions([{**dish, "current_trays": 8, "current_waste_g": 800.0}], days=7) == []
