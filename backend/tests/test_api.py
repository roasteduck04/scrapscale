import io
from datetime import datetime

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.app import db, estimators, seed, stats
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
    def _make(vision=None, mass=None, admin_token="", empty_plate_g=None, photo_days=30, scan_token="",
              vision_sample=1.0):
        settings = Settings(db_path=tmp_path / "t.db", upload_dir=tmp_path / "up", model_dir=tmp_path / "m",
                            vision_llm="off", admin_token=admin_token, empty_plate_g=empty_plate_g,
                            photo_days=photo_days, scan_token=scan_token, vision_sample=vision_sample)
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
    assert make_client().get("/api/health").json() == {"ok": True, "vision_llm": False, "mass_model": None,
                                                           "mass_model_file": None, "mass_model_sha256": None,
                                                           "admin_token_required": False, "empty_plate_g": None,
                                                           "grams_factor": 1.0, "framing_check": False,
                                                           "framing_source": None}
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
    c = make_client(mass=FakeMass(80.0))
    cid = chicken_rice_id(c)
    post_tray(c, menu_item_id=cid)  # the dish has been served at 380 g
    r = c.patch(f"/api/menu/{cid}", json={"portion_g": 330}).json()
    assert r["portion_g"] == 330 and r["logged_change"] is True
    changes = c.get("/api/stats").json()["portion_changes"]
    assert len(changes) == 1 and changes[0]["old_g"] == 380 and changes[0]["new_g"] == 330
    assert c.post("/api/menu", json={"name": "Chicken rice", "portion_g": 300}).status_code == 409


def test_setting_up_the_menu_and_fixing_typos_log_no_portion_change(make_client):
    c = make_client(mass=FakeMass(80.0))
    cid = chicken_rice_id(c)
    assert c.patch(f"/api/menu/{cid}", json={"portion_g": 360}).json()["logged_change"] is False  # no trays yet
    post_tray(c, menu_item_id=cid)
    assert c.patch(f"/api/menu/{cid}", json={"portion_g": 350, "correction": True}).json()["logged_change"] is False
    assert c.get("/api/stats").json()["portion_changes"] == []


def test_removed_dish_leaves_the_menu_but_keeps_its_history(make_client):
    c = make_client(mass=FakeMass(80.0))
    cid = chicken_rice_id(c)
    t = post_tray(c, menu_item_id=cid).json()
    assert c.delete(f"/api/menu/{cid}").status_code == 204
    assert all(m["id"] != cid for m in c.get("/api/menu").json())
    assert c.get(f"/api/trays/{t['id']}").json()["name"] == "Chicken rice"
    assert c.get("/api/stats?days=365").json()["totals"]["trays"] == 1
    assert c.delete("/api/menu/9999").status_code == 404
    seed.seed_menu(c.app.state.conn)  # a restart doesn't bring removed starter dishes back
    assert all(m["id"] != cid for m in c.get("/api/menu").json())


def test_bones_can_be_edited_but_not_exceed_the_serving(make_client):
    c = make_client()
    cid = chicken_rice_id(c)
    assert c.patch(f"/api/menu/{cid}", json={"inedible_g": 25}).json()["inedible_g"] == 25
    assert c.patch(f"/api/menu/{cid}", json={"inedible_g": 400}).status_code == 422
    assert c.patch(f"/api/menu/{cid}", json={"portion_g": 20}).status_code == 422
    assert c.get("/api/stats").json()["portion_changes"] == []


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
    # the whole canteen drifts down a little on its own; the check must still recover the effect that
    # the simulation planted, inside its 95% range
    assert change["comparison_after_avg_waste_g"] < change["comparison_before_avg_waste_g"]
    lo, hi = change["net_change_interval"]
    assert lo < seed.planted_effect(draws=50_000) < hi < 0
    assert "_eaten" not in s["by_dish"][0]
    # one card per dish: other options for the same dish ride along as alternatives
    ids = [sug["menu_item_id"] for sug in s["suggestions"]]
    assert len(ids) == len(set(ids))
    for sug in s["suggestions"]:
        for alt in sug["alternatives"]:
            assert alt["menu_item_id"] == sug["menu_item_id"]
            assert alt["projected_saving_kg_per_week"] <= sug["projected_saving_kg_per_week"]
    # Chicken rice was already cut to 330 g; trays at the old 380 g must not drive a new suggestion.
    assert all(sug["name"] != "Chicken rice" for sug in s["suggestions"])
    # the daily chart also plots the changed dish on its own, and its drop shows there
    assert s["daily_focus"]["name"] == "Chicken rice"
    at = s["daily_focus"]["changed_at"][:10]
    before = [d["focus_waste_share"] for d in s["daily"] if d["date"] < at and d["focus_waste_share"] is not None]
    after = [d["focus_waste_share"] for d in s["daily"] if d["date"] > at and d["focus_waste_share"] is not None]
    assert before and after and sum(after) / len(after) < 0.8 * sum(before) / len(before)
    assert s["daily_focus"]["after_share"] < s["daily_focus"]["before_share"]


def test_daily_chart_dish_follows_the_view_and_keeps_a_judged_change(make_client):
    c = make_client()
    conn = c.app.state.conn
    seed.simulate(conn, days=28)
    # a change applied just now (no trays after it yet) doesn't replace the one that has a result
    nasi = conn.execute("SELECT id FROM menu_items WHERE name = 'Nasi lemak'").fetchone()[0]
    assert c.patch(f"/api/menu/{nasi}", json={"portion_g": 370}).status_code == 200
    assert c.get("/api/stats?days=28").json()["daily_focus"]["name"] == "Chicken rice"
    # another stall's view plots its own change (just made, so it is the fallback), never Chicken rice
    assert c.get("/api/stats?days=28&stall=Malay Food").json()["daily_focus"]["name"] == "Nasi lemak"
    assert c.get("/api/stats?days=28&stall=Western").json()["daily_focus"] is None


def dish_with(waste: list[float], portion=400.0, trays=None, tags=None, tagged=None):
    """A by_dish entry as stats.summary builds it, from per-tray waste at today's portion."""
    n = len(waste)
    return {"menu_item_id": 1, "name": "X", "portion_g": portion, "trays": trays or n, "current_trays": n,
            "_waste": list(waste), "_eaten": [portion - w for w in waste], "mostly_left": tags or {},
            "_tagged": tagged or {}, "_reading": list(waste)}  # read by the model (no bones here)


def cuts(items):
    return [s for s in items if s["kind"] == "cut"]


def test_suggestion_rule():
    # 100 trays: diners eat 250..349 g of a 400 g serving (waste 51..150 g, 25% on average)
    waste = [400 - (250 + i) for i in range(100)]
    (s,) = cuts(stats.suggestions([dish_with(waste)], days=7))
    # enough for 85% of diners: the 85th percentile of eaten (334.15 g), rounded up to 10 g
    assert s["suggested_portion_g"] == 340
    assert s["share_wanting_more"] == pytest.approx(0.09)
    # saved = sum(min(waste, 60 g cut)): every tray left at least 51 g, so most save the full 60 g
    saved = sum(min(w, 60) for w in waste) / 100
    assert s["projected_saving_kg_per_week"] == pytest.approx(saved * 100 / 1000)
    assert stats.suggestions([dish_with(waste[:5])], days=7) == []  # too few trays
    assert stats.suggestions([dish_with([40.0] * 50)], days=7) == []  # 10% < 15% threshold


def test_no_cut_when_many_diners_finish_the_plate():
    # Half finish everything, half leave 200 g: 25% wasted on average, but a cut would leave
    # half the diners hungry, so no suggestion.
    assert cuts(stats.suggestions([dish_with([0.0] * 50 + [200.0] * 50)], days=7)) == []


def test_savings_only_count_food_that_would_be_wasted():
    # 10% finish everything; 90% leave 200 g. Serving 200 g covers 90% of diners.
    (s,) = cuts(stats.suggestions([dish_with([0.0] * 10 + [200.0] * 90)], days=7))
    assert s["suggested_portion_g"] == 200
    assert s["share_wanting_more"] == pytest.approx(0.10)
    # the 10 who finished would get a top-up, so nothing is "saved" on their trays
    assert s["projected_saving_kg_per_week"] == pytest.approx(200 * 90 / 1000)


def test_admin_token_guards_edits_but_not_scanning(make_client):
    c = make_client(mass=FakeMass(), admin_token="s3cret")
    dish = chicken_rice_id(c)
    assert c.patch(f"/api/menu/{dish}", json={"portion_g": 300}).status_code == 401
    assert c.patch(f"/api/menu/{dish}", json={"portion_g": 300}, headers={"X-Admin-Token": "nope"}).status_code == 401
    assert c.patch(f"/api/menu/{dish}", json={"portion_g": 300}, headers={"X-Admin-Token": "s3cret"}).status_code == 200
    tray = post_tray(c, menu_item_id=dish)
    assert tray.status_code == 201  # a mounted tablet scans without a login
    assert c.delete(f"/api/trays/{tray.json()['id']}").status_code == 401
    assert c.delete(f"/api/trays/{tray.json()['id']}", headers={"X-Admin-Token": "s3cret"}).status_code == 204


def test_unknown_api_route_is_404_not_the_web_app(make_client):
    assert make_client().get("/api/does-not-exist").status_code == 404


def test_web_page_is_rechecked_after_an_update(make_client):
    from backend.app.main import FRONTEND_DIST
    if not (FRONTEND_DIST / "index.html").exists():
        pytest.skip("frontend not built")
    r = make_client().get("/capture")
    assert r.status_code == 200 and r.headers["cache-control"] == "no-cache"


def test_top_level_build_files_are_served_but_nothing_outside(make_client):
    from backend.app.main import FRONTEND_DIST
    if not (FRONTEND_DIST / "favicon.svg").exists():
        pytest.skip("frontend not built")
    c = make_client()
    r = c.get("/favicon.svg")
    assert r.status_code == 200 and "svg" in r.headers["content-type"]
    assert "text/html" in c.get("/..%2f..%2fREADME.md").headers["content-type"]  # the app page, not the file


def test_tray_list_limit_is_clamped(make_client):
    c = make_client(mass=FakeMass())
    dish = chicken_rice_id(c)
    for _ in range(3):
        post_tray(c, menu_item_id=dish)
    assert len(c.get("/api/trays?limit=-1").json()) == 1
    assert len(c.get("/api/trays?limit=2").json()) == 2


def test_model_estimates_carry_a_typical_error(make_client):
    c = make_client(mass=FakeMass(60.0))
    tray = post_tray(c, menu_item_id=chicken_rice_id(c)).json()
    assert tray["method"] == "model" and tray["uncertainty_g"] > 0
    lo, hi = tray["waste_range_g"]  # the 80% range fitted on validation (ml.analysis)
    assert lo < tray["waste_g"] < hi
    manual = post_tray(c, menu_item_id=chicken_rice_id(c), leftover_fraction=0).json()
    assert manual["uncertainty_g"] is None and manual["waste_range_g"] is None and manual["waste_g"] == 0


def test_bias_notes_only_when_clearly_more_than_chance():
    from backend.app import estimators

    # validation bias by reading: only buckets whose bias is at least two standard errors show a note
    for lo, hi, _, bias, se in estimators._error_buckets("finetuned"):
        g = (lo + min(hi, lo + 100)) / 2
        note = estimators.typical_bias_g(g, "facebook/dinov2-base fine-tuned")
        assert (note is not None) == (abs(bias) >= 2 * se)
    lo, hi = estimators.range_g(50, "facebook/dinov2-base fine-tuned")
    assert 35 < lo < 50 < hi < 70


class BrokenVision:
    def read(self, img, menu):
        raise estimators.EstimationError("vision model is rate limited; try again shortly")


def test_vision_failure_does_not_block_a_scan_that_doesnt_need_it(make_client):
    c = make_client(vision=BrokenVision(), mass=FakeMass(40.0))
    r = post_tray(c, menu_item_id=chicken_rice_id(c))
    assert r.status_code == 201 and r.json()["method"] == "model" and r.json()["llm_leftover_g"] is None


def test_vision_failure_still_reported_when_it_is_needed(make_client):
    c = make_client(vision=BrokenVision(), mass=FakeMass(40.0))
    r = post_tray(c)  # no dish picked: only the vision model could identify it
    assert r.status_code == 422 and "rate limited" in r.json()["detail"]



def test_small_serving_offered_when_many_diners_eat_much_less():
    # Half finish everything, half leave 200 g: no cut (see above), but a 280 g small serving fits half.
    (s,) = stats.suggestions([dish_with([0.0] * 50 + [200.0] * 50)], days=7)
    assert s["kind"] == "small_option" and s["suggested_portion_g"] == 280
    assert s["small_takers_share"] == pytest.approx(0.5)
    # those who'd take it waste 200 g now; the small serving removes up to 120 g of that
    assert s["projected_saving_kg_per_week"] == pytest.approx(120 * 50 / 1000)


def test_mostly_left_names_the_component_only_when_it_dominates():
    waste = [400 - (250 + i) for i in range(100)]
    (s,) = cuts(stats.suggestions([dish_with(waste, tags={"rice": 30, "meat": 10})], days=7))
    assert {k: s["mostly_left"][k] for k in ("kind", "share", "tagged")} == {"kind": "rice", "share": 0.75,
                                                                              "tagged": 40}
    assert s["mostly_left"]["cut_g"] is None  # no per-plate amounts for the tagged plates here
    (s,) = cuts(stats.suggestions([dish_with(waste, tags={"rice": 5, "meat": 5, "sides": 5})], days=7))
    assert s["mostly_left"] is None


def test_mostly_left_tag_is_validated_and_dropped_for_clean_plates(make_client):
    c = make_client(mass=FakeMass(80.0))
    dish = chicken_rice_id(c)
    assert post_tray(c, menu_item_id=dish, mostly_left="cake").status_code == 422
    assert post_tray(c, menu_item_id=dish, mostly_left="rice").json()["mostly_left"] == "rice"
    assert post_tray(c, menu_item_id=dish, leftover_fraction=0, mostly_left="rice").json()["mostly_left"] is None


def test_part_of_dish_cut_is_half_the_median_left_on_tagged_plates():
    waste = [400 - (250 + i) for i in range(100)]
    rice = [100.0] * 20 + [80.0] * 10  # median 100 g of mostly-rice leftovers -> serve 50 g less rice
    (s,) = cuts(stats.suggestions([dish_with(waste, tags={"rice": 30, "meat": 10}, tagged={"rice": rice})], days=7))
    m = s["mostly_left"]
    assert m["cut_g"] == 50 and m["median_left_g"] == 100
    # counts only the tagged plates: 30 plates x 50 g, over a week of 100 trays
    assert m["saving_kg_per_week"] == pytest.approx(30 * 50 / 1000)


def test_clean_plate_needs_no_photo_but_an_estimate_does(make_client):
    c = make_client(mass=FakeMass(80.0))
    dish = chicken_rice_id(c)
    r = c.post("/api/trays", data={"menu_item_id": str(dish), "leftover_fraction": "0"})
    assert r.status_code == 201 and r.json()["waste_g"] == 0 and r.json()["photo_url"] is None
    assert c.post("/api/trays", data={"menu_item_id": str(dish)}).status_code == 422


def test_reading_near_the_empty_plate_is_flagged_and_can_be_marked_clean(make_client):
    mass = FakeMass(70.0)
    c = make_client(mass=mass, empty_plate_g=60.0)
    t = post_tray(c, menu_item_id=chicken_rice_id(c)).json()
    assert t["looks_clean"] is True
    fixed = c.post(f"/api/trays/{t['id']}/clean").json()
    assert fixed["leftover_g"] == 0 and fixed["waste_g"] == 0 and fixed["looks_clean"] is False
    mass.g = 200.0
    assert post_tray(c, menu_item_id=chicken_rice_id(c)).json()["looks_clean"] is False
    assert c.post("/api/trays/999/clean").status_code == 404


def test_bones_weight_is_kept_per_tray(make_client):
    c = make_client(mass=FakeMass(80.0))
    dish = chicken_rice_id(c)  # 15 g of bones
    t = post_tray(c, menu_item_id=dish).json()
    assert t["waste_g"] == 65
    c.patch(f"/api/menu/{dish}", json={"inedible_g": 40})
    assert c.get(f"/api/trays/{t['id']}").json()["waste_g"] == 65  # editing the menu doesn't rewrite history
    assert post_tray(c, menu_item_id=dish).json()["waste_g"] == 40


def test_adding_a_small_serving_is_tracked_like_a_portion_change(make_client):
    c = make_client()
    dish = chicken_rice_id(c)
    assert c.post("/api/menu", json={"name": "Chicken rice (big)", "portion_g": 500, "small_of": dish}).status_code == 422
    r = c.post("/api/menu", json={"name": "Chicken rice (small)", "portion_g": 260, "small_of": dish})
    assert r.status_code == 201
    (change,) = c.get("/api/stats").json()["portion_changes"]
    assert change["kind"] == "small_option" and change["old_g"] == 380 and change["new_g"] == 260


def test_simulated_history_never_runs_into_the_future(make_client):
    c = make_client()
    conn = c.app.state.conn
    now = datetime(2026, 12, 8, 3, 45)
    seed.simulate(conn, days=7, end=now)
    latest = conn.execute("SELECT MAX(created_at) FROM trays").fetchone()[0]
    assert datetime.fromisoformat(latest) <= now


def test_a_change_is_judged_only_after_a_few_days_at_the_new_size(make_client):
    c = make_client()
    conn = c.app.state.conn
    seed.simulate(conn, days=28)
    dish = chicken_rice_id(c)
    c.patch(f"/api/menu/{dish}", json={"portion_g": 300})
    latest = c.get("/api/stats").json()["portion_changes"][-1]
    # just applied: no trays at the new size yet, and no days of "after"
    assert latest["new_g"] == 300 and latest["trays_after"] == 0 and latest["days_after"] < 0.01


def test_small_serving_suggestion_disappears_once_added(make_client):
    c = make_client()
    seed.simulate(c.app.state.conn, days=28)
    small = [s for s in c.get("/api/stats").json()["suggestions"] if s["kind"] == "small_option"]
    assert small, "the demo data should suggest a small serving"
    s = small[0]
    assert c.post("/api/menu", json={"name": s["name"] + " (small)", "portion_g": s["suggested_portion_g"],
                                     "small_of": s["menu_item_id"]}).status_code == 201
    after = c.get("/api/stats").json()["suggestions"]
    assert not any(x["kind"] == "small_option" and x["menu_item_id"] == s["menu_item_id"] for x in after)


def test_new_dish_bones_must_weigh_less_than_the_serving(make_client):
    c = make_client()
    assert c.post("/api/menu", json={"name": "Odd", "portion_g": 5, "inedible_g": 900}).status_code == 422


def test_marking_clean_twice_is_harmless(make_client):
    c = make_client(mass=FakeMass(70.0), empty_plate_g=60.0)
    t = post_tray(c, menu_item_id=chicken_rice_id(c)).json()
    c.post(f"/api/trays/{t['id']}/clean")
    again = c.post(f"/api/trays/{t['id']}/clean").json()
    assert again["notes"].count("marked clean") == 1


def test_mostly_left_tag_dropped_when_only_bones_are_left(make_client):
    c = make_client(mass=FakeMass(10.0))  # chicken rice has 15 g of bones
    t = post_tray(c, menu_item_id=chicken_rice_id(c), mostly_left="meat").json()
    assert t["waste_g"] == 0 and t["mostly_left"] is None


def test_cut_that_a_known_over_read_could_explain_is_held_back():
    waste = [400 - (250 + i) for i in range(100)]  # diners eat 250..349 g of 400 g: plain rule says 340 g
    held: list = []
    # the model reads ~80 g high here: diners really eat 330..429 g, so no cut is safe
    assert cuts(stats.suggestions([dish_with(waste)], days=7, bias_at=lambda g: 80.0, held_back=held)) == []
    assert held and held[0]["cut_g"] == 60 and held[0]["bias_allowance_g"] == 80.0
    # a small over-read only makes the cut shallower, never deeper than the plain rule
    (s,) = cuts(stats.suggestions([dish_with(waste)], days=7, bias_at=lambda g: 5.0))
    assert 340 < s["suggested_portion_g"] < 400


def test_net_change_interval_separates_a_real_fall_from_noise():
    rng = __import__("random").Random(0)
    flat = [rng.uniform(40, 60) for _ in range(200)]
    lo, hi = stats._net_interval([50.0 + rng.uniform(-10, 10) for _ in range(200)],
                                 [30.0 + rng.uniform(-10, 10) for _ in range(200)], flat, flat)
    assert hi < 0  # a 40% fall is clear
    lo, hi = stats._net_interval([50.0, 10.0, 90.0] * 3, [45.0, 5.0, 95.0] * 3, flat, flat)
    assert lo < 0 < hi  # 9 noisy trays: not clear


def test_photos_expire_and_can_be_switched_off(make_client, tmp_path):
    c = make_client(mass=FakeMass(80.0))
    t = post_tray(c, menu_item_id=chicken_rice_id(c)).json()
    assert t["photo_url"] and (tmp_path / "up" / t["photo"]).exists()
    c.app.state.conn.execute("UPDATE trays SET created_at = '2020-01-01T12:00:00' WHERE id = ?", (t["id"],))
    c.app.state.conn.commit()
    post_tray(c, menu_item_id=chicken_rice_id(c))  # any new tray triggers the clean-up
    old = c.get(f"/api/trays/{t['id']}").json()
    assert old["photo_url"] is None and old["leftover_g"] == 80 and not (tmp_path / "up" / t["photo"]).exists()


def test_no_photos_kept_when_photo_days_is_zero(make_client, tmp_path):
    c = make_client(mass=FakeMass(80.0), photo_days=0)
    t = post_tray(c, menu_item_id=chicken_rice_id(c)).json()
    assert t["photo_url"] is None and t["leftover_g"] == 80
    assert not any((tmp_path / "up").iterdir())


def test_vision_seeing_only_bones_offers_clean_plate(make_client):
    c = make_client(vision=FakeVision(inedible_only=True), mass=FakeMass(30.0))
    t = post_tray(c).json()
    assert t["looks_clean"] is True


def test_real_only_view_leaves_out_simulated_trays(make_client):
    c = make_client(mass=FakeMass(80.0))
    seed.simulate(c.app.state.conn, days=7, end=datetime(2026, 12, 1))
    post_tray(c, menu_item_id=chicken_rice_id(c))
    everything = c.get("/api/stats?days=365").json()
    real = c.get("/api/stats?days=365&real_only=true").json()
    assert everything["totals"]["trays"] > 100 and real["totals"]["trays"] == 1 and real["real_only"] is True
    assert real["methods"]["simulated"] > 0  # the dashboard still knows demo data exists, to offer the switch


def test_tray_remembers_which_model_read_it(make_client):
    c = make_client(mass=FakeMass(80.0))
    t = post_tray(c, menu_item_id=chicken_rice_id(c)).json()
    assert t["model"] == "fake"
    manual = c.post("/api/trays", data={"menu_item_id": str(chicken_rice_id(c)), "leftover_fraction": "0"}).json()
    assert manual["model"] is None


def test_huge_image_in_a_small_file_is_refused(make_client):
    c = make_client(mass=FakeMass(80.0))
    buf = io.BytesIO()
    Image.new("1", (9000, 9000)).save(buf, format="PNG")  # 81 megapixels, a few KB on disk
    r = c.post("/api/trays", files={"photo": ("t.png", buf.getvalue(), "image/png")},
               data={"menu_item_id": str(chicken_rice_id(c))})
    assert r.status_code == 422 and "too large" in r.json()["detail"]


def test_big_photos_are_shrunk_before_analysis():
    buf = io.BytesIO()
    Image.new("RGB", (4000, 3000), (200, 180, 150)).save(buf, format="JPEG")
    img = estimators.load_photo(buf.getvalue())
    assert max(img.size) <= estimators.WORK_SIZE


def test_oversized_upload_is_refused_before_reading(make_client):
    c = make_client()
    r = c.post("/api/trays", content=b"x" * 10, headers={"Content-Length": str(50_000_000),
                                                          "Content-Type": "multipart/form-data; boundary=x"})
    assert r.status_code == 413


def test_with_an_admin_token_the_tray_log_and_photos_are_private(make_client):
    c = make_client(mass=FakeMass(80.0), admin_token="s3cret")
    t = post_tray(c, menu_item_id=chicken_rice_id(c)).json()  # scanning stays open
    assert "sig=" in t["photo_url"]
    assert c.get("/api/trays").status_code == 401
    assert c.get("/api/trays", headers={"X-Admin-Token": "s3cret"}).status_code == 200
    assert c.get(t["photo_url"]).status_code == 200
    assert c.get("/uploads/" + t["photo"]).status_code == 403  # no signature
    assert c.get(t["photo_url"].replace(t["photo"][:4], "0000")).status_code in (403, 404)


def test_scan_key_protects_recording_trays(make_client):
    c = make_client(mass=FakeMass(80.0), scan_token="k3y", admin_token="s3cret")
    dish = chicken_rice_id(c)
    assert post_tray(c, menu_item_id=dish).status_code == 401
    ok = c.post("/api/trays", files={"photo": ("t.jpg", jpeg(), "image/jpeg")},
                data={"menu_item_id": str(dish)}, headers={"X-Scan-Token": "k3y"})
    assert ok.status_code == 201
    assert c.post(f"/api/trays/{ok.json()['id']}/clean").status_code == 401
    assert c.post(f"/api/trays/{ok.json()['id']}/clean", headers={"X-Admin-Token": "s3cret"}).status_code == 200


def test_rates_use_the_days_the_window_actually_covers(make_client):
    c = make_client()
    seed.simulate(c.app.state.conn, days=6, end=datetime(2026, 12, 1, 23))
    week = c.get("/api/stats?days=7").json()
    month = c.get("/api/stats?days=28").json()
    assert month["window"]["days_with_data"] == week["window"]["days_with_data"] == 7
    assert abs(month["totals"]["per_year_kg"] - week["totals"]["per_year_kg"]) < 1e-6


def test_quota_counts_real_trays_of_the_last_week_only(make_client):
    c = make_client(mass=FakeMass(80.0))
    seed.simulate(c.app.state.conn, days=3)
    dish = chicken_rice_id(c)
    post_tray(c, menu_item_id=dish)
    q = c.get("/api/quota").json()
    assert q["per_dish"] == {str(dish): 1} and q["needed_per_week"] == stats.MIN_TRAYS


def test_vision_comparison_is_sampled_when_not_needed(make_client):
    vision = FakeVision()
    c = make_client(vision=vision, mass=FakeMass(80.0), vision_sample=0.0)
    post_tray(c, menu_item_id=chicken_rice_id(c))  # dish picked, our model reads grams: not needed
    assert vision.calls == 0
    post_tray(c)  # no dish picked: the vision model is needed to identify it
    assert vision.calls == 1


# ---------------------------------------------------------------- review round (Dec 9)

class FramedMass(FakeMass):
    """A model whose framing check flags every photo as taken too close."""

    framing = object()

    def read(self, img):
        return self.g, {"ok": False, "problem": "too_close", "zoom": 1.6, "tilt_deg": 3.0, "shift": 0.05,
                        "advice": "The camera looks too close."}


def test_badly_framed_photo_is_not_saved_unless_staff_insist(make_client):
    c = make_client(mass=FramedMass(80.0))
    dish = chicken_rice_id(c)
    r = post_tray(c, menu_item_id=dish)
    assert r.status_code == 409
    body = r.json()["detail"]
    assert body["framing"]["problem"] == "too_close" and body["reading_g"] == 80.0
    assert c.get("/api/trays").json() == []  # nothing saved
    r = post_tray(c, menu_item_id=dish, ignore_framing="true")
    assert r.status_code == 201 and "framing warning (too close)" in r.json()["notes"]
    assert c.get("/api/health").json()["framing_check"] is True


def test_staff_can_undo_a_scan_only_just_after_it(make_client):
    c = make_client(mass=FakeMass(), scan_token="k", admin_token="a")
    t = c.post(
        "/api/trays", files={"photo": ("t.jpg", jpeg(), "image/jpeg")},
        data={"menu_item_id": str(chicken_rice_id(c))}, headers={"X-Scan-Token": "k"}).json()
    assert c.delete(f"/api/trays/{t['id']}/recent").status_code == 401
    assert c.delete(f"/api/trays/{t['id']}/recent", headers={"X-Scan-Token": "k"}).status_code == 204
    assert c.delete(f"/api/trays/{t['id']}/recent", headers={"X-Scan-Token": "k"}).status_code == 404
    t = c.post("/api/trays", files={"photo": ("t.jpg", jpeg(), "image/jpeg")},
               data={"menu_item_id": str(chicken_rice_id(c))}, headers={"X-Scan-Token": "k"}).json()
    c.app.state.conn.execute("UPDATE trays SET created_at = '2020-01-01T12:00:00' WHERE id = ?", (t["id"],))
    c.app.state.conn.commit()
    assert c.delete(f"/api/trays/{t['id']}/recent", headers={"X-Scan-Token": "k"}).status_code == 409


def test_menu_names_are_trimmed_and_unique_ignoring_case(make_client):
    c = make_client()
    assert c.post("/api/menu", json={"name": "   ", "portion_g": 300}).status_code == 422
    assert c.post("/api/menu", json={"name": "chicken RICE", "portion_g": 300}).status_code == 409
    r = c.post("/api/menu", json={"name": "  Fish soup bee hoon  ", "stall": " Soup ", "portion_g": 350})
    assert r.status_code == 201 and r.json()["name"] == "Fish soup bee hoon" and r.json()["stall"] == "Soup"


def test_nan_and_infinity_are_refused_cleanly(make_client):
    c = make_client()
    r = c.post("/api/menu", content=b'{"name": "X", "portion_g": NaN}', headers={"Content-Type": "application/json"})
    assert r.status_code == 422
    r = c.patch(f"/api/menu/{chicken_rice_id(c)}", content=b'{"portion_g": Infinity}',
                headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_archived_dish_gets_no_advice_and_can_be_restored(make_client):
    c = make_client()
    conn = c.app.state.conn
    seed.simulate(conn, 28)
    dish = chicken_rice_id(c)
    assert c.delete(f"/api/menu/{dish}").status_code == 204
    s = c.get("/api/stats").json()
    assert dish in {d["menu_item_id"] for d in s["by_dish"]}  # history stays
    assert dish not in {a["menu_item_id"] for a in s["suggestions"]}
    assert c.patch(f"/api/menu/{dish}", json={"portion_g": 300}).status_code == 409
    r = c.post("/api/menu", json={"name": "Chicken rice", "portion_g": 360})
    assert r.status_code == 201 and r.json()["id"] == dish and r.json()["portion_g"] == 360


def test_cuts_too_small_to_act_on_are_held_back():
    eaten = [300.0] * 20 + [430.0] * 20  # 85th percentile 430 g: a 20 g cut on a 450 g serving (< 5%)
    d = {"menu_item_id": 1, "name": "Economy rice", "portion_g": 450.0, "trays": 40, "current_trays": 40,
         "_eaten": eaten, "_waste": [450.0 - e for e in eaten], "_reading": [], "_tagged": {}}
    held: list = []
    out = stats.suggestions([d], 28, None, held)
    assert not [a for a in out if a["kind"] == "cut"]
    assert held and held[0]["reason"] == "small" and held[0]["cut_g"] == 20


def test_a_dish_with_a_card_is_not_also_listed_as_not_suggested(make_client):
    """A small-serving card and "not suggested yet: only a 10 g cut" for the same dish read as a contradiction."""
    c = make_client(mass=FakeMass())
    seed.simulate(c.app.state.conn, 28)
    s = c.get("/api/stats").json()
    shown = {a["menu_item_id"] for a in s["suggestions"]}
    assert shown and not [h for h in s["held_back"] if h["menu_item_id"] in shown]


def test_yearly_figure_waits_for_a_week_of_data(make_client):
    c = make_client(mass=FakeMass())
    post_tray(c, menu_item_id=chicken_rice_id(c))
    assert c.get("/api/stats").json()["totals"]["per_year_kg"] is None


def test_stall_filter_and_csv_export(make_client):
    c = make_client(mass=FakeMass(), admin_token="a")
    seed.simulate(c.app.state.conn, 14)
    h = {"X-Admin-Token": "a"}
    stalls_ = c.get("/api/stalls").json()
    assert stalls_
    s = c.get("/api/stats", params={"stall": stalls_[0]}).json()
    assert s["by_dish"] and {d["stall"] for d in s["by_dish"]} == {stalls_[0]}
    assert sum(s["methods"].values()) == s["totals"]["trays"]  # the demo banner counts this stall only
    c.post("/api/trays", files={"photo": ("t.jpg", jpeg(), "image/jpeg")},
           data={"menu_item_id": str(chicken_rice_id(c))}, headers=h)
    assert c.get("/api/export/trays.csv").status_code == 401
    r = c.get("/api/export/trays.csv", headers=h)
    lines = r.text.strip().splitlines()
    assert r.headers["content-type"].startswith("text/csv") and lines[0].startswith("id,created_at,dish")
    assert len(lines) == 2  # one real tray; simulated ones only on request
    assert len(c.get("/api/export/trays.csv", headers=h, params={"include_simulated": True}).text.splitlines()) > 2


def test_reset_refuses_to_delete_real_trays(make_client, tmp_path, monkeypatch):
    c = make_client(mass=FakeMass())
    post_tray(c, menu_item_id=chicken_rice_id(c))
    monkeypatch.setenv("PLATE_DB", str(tmp_path / "t.db"))
    monkeypatch.setattr("sys.argv", ["seed", "--simulate", "--reset"])
    with pytest.raises(SystemExit, match="refusing --reset"):
        seed.main()


def test_demo_seed_gives_one_canteen_wide_saving(tmp_path, monkeypatch):
    """Every demo dish has plates a day and there is a food cost, so the dashboard totals the whole canteen."""
    monkeypatch.setenv("PLATE_DB", str(tmp_path / "demo.db"))
    monkeypatch.setattr("sys.argv", ["seed", "--simulate", "--reset"])
    seed.main()
    conn = db.connect(tmp_path / "demo.db")
    plates = [r[0] for r in conn.execute("SELECT plates_per_day FROM menu_items")]
    assert all(plates) and abs(sum(plates) - seed.DEMO_PLATES_PER_DAY) <= 30
    s = stats.summary(conn, 28)
    assert s["totals"]["suggestions_with_plates_sold"] == len(s["suggestions"]) > 0
    assert conn.execute("SELECT value FROM site_settings WHERE key = 'food_cost_per_kg'").fetchone()[0] == "4.0"


def test_held_back_reasons_and_hand_entries_get_no_model_bias():
    rng = np.random.default_rng(0)
    eaten = list(np.clip(rng.normal(300, 100, 30), 50, 450))
    d = {"menu_item_id": 1, "name": "Laksa", "portion_g": 450.0, "trays": 30, "current_trays": 30,
         "_eaten": eaten, "_waste": [450.0 - e for e in eaten], "_reading": [], "_tagged": {}}
    calls = []
    held: list = []
    stats.suggestions([d], 28, lambda g: calls.append(g) or 30.0, held)
    assert calls == []  # no model readings (hand entries only): no model bias allowance
    for h in held:
        assert h["reason"] in ("small", "margin") and h["bias_allowance_g"] == 0.0


def test_restoring_dishes_and_long_names(make_client):
    c = make_client(mass=FakeMass())
    dish = chicken_rice_id(c)
    post_tray(c, menu_item_id=dish)
    assert c.delete(f"/api/menu/{dish}").status_code == 204
    r = c.post("/api/menu", json={"name": "chicken rice", "portion_g": 330})  # back, at a new serving
    assert r.status_code == 201 and r.json()["id"] == dish
    assert c.app.state.conn.execute("SELECT COUNT(*) FROM portion_changes WHERE menu_item_id = ?", (dish,)).fetchone()[0] == 1
    long = "x" * 70
    assert c.post("/api/menu", json={"name": "x" * 73, "portion_g": 300}).status_code == 422
    base = c.post("/api/menu", json={"name": long, "portion_g": 300}).json()
    small = c.post("/api/menu", json={"name": long + " (small)", "portion_g": 200, "small_of": base["id"]})
    assert small.status_code == 201
    # a small serving taken off the menu comes back through the same button
    assert c.delete(f"/api/menu/{small.json()['id']}").status_code == 204
    again = c.post("/api/menu", json={"name": long + " (small)", "portion_g": 180, "small_of": base["id"]})
    assert again.status_code == 201 and again.json()["id"] == small.json()["id"]


class FactorMass(FakeMass):
    """Applies the site's grams_factor like ml.predict.MassEstimator does."""
    grams_factor = 1.0

    def grams(self, img):
        return self.g * self.grams_factor


def test_weighed_plates_feed_the_scale_check_and_apply_corrects_past_readings(make_client, tmp_path):
    mass = FactorMass(50.0)
    c = make_client(mass=mass)
    dish = chicken_rice_id(c)
    ids = [post_tray(c, menu_item_id=dish).json()["id"] for _ in range(12)]
    assert c.get(f"/api/trays/{ids[0]}").json()["raw_g"] == 50.0
    assert c.get("/api/scale-check").json()["ready"] is False
    assert c.post("/api/scale-check/apply", json={}).status_code == 409  # too few weighed plates
    for i in ids:  # the scale says 40 g every time: the model reads this site 25% high
        assert c.put(f"/api/trays/{i}/weighed", json={"weighed_g": 40}).json()["weighed_g"] == 40
    rep = c.get("/api/scale-check").json()
    assert rep["ready"] and rep["clear_bias"] and rep["suggested_factor"] == 0.8 and rep["mae_g"] == 10.0
    rep = c.post("/api/scale-check/apply", json={}).json()
    assert rep["current_factor"] == 0.8 and rep["set_in_app"] and rep["applied_at"]
    assert c.get(f"/api/trays/{ids[0]}").json()["leftover_g"] == 40.0  # past readings by this model too
    new = post_tray(c, menu_item_id=dish).json()  # and new ones
    assert new["leftover_g"] == 40.0 and new["raw_g"] == 50.0
    assert c.get("/api/health").json()["grams_factor"] == 0.8
    # kept across a restart, over the environment's PLATE_GRAMS_FACTOR
    again = create_app(Settings(db_path=tmp_path / "t.db", upload_dir=tmp_path / "up", model_dir=tmp_path / "m",
                                vision_llm="off", grams_factor=1.0), mass_model=FactorMass(50.0))
    assert TestClient(again).get("/api/health").json()["grams_factor"] == 0.8
    assert c.post("/api/scale-check/apply", json={"reset": True}).json()["applied_at"] is None
    assert c.get(f"/api/trays/{ids[0]}").json()["leftover_g"] == 50.0


def test_weighing_window_and_validation(make_client):
    c = make_client(mass=FakeMass(), admin_token="s3cret")
    tray_id = post_tray(c, menu_item_id=chicken_rice_id(c)).json()["id"]
    assert c.put(f"/api/trays/{tray_id}/weighed", json={"weighed_g": -1}).status_code == 422
    assert c.put("/api/trays/9999/weighed", json={"weighed_g": 10}).status_code == 404
    c.app.state.conn.execute("UPDATE trays SET created_at = '2020-01-01T12:00:00' WHERE id = ?", (tray_id,))
    c.app.state.conn.commit()
    assert c.put(f"/api/trays/{tray_id}/weighed", json={"weighed_g": 10}).status_code == 409  # too old for staff
    r = c.put(f"/api/trays/{tray_id}/weighed", json={"weighed_g": 10}, headers={"X-Admin-Token": "s3cret"})
    assert r.status_code == 200 and r.json()["weighed_g"] == 10
    assert c.post("/api/scale-check/apply", json={"reset": True}).status_code == 401  # admin only


def test_empty_plate_weight_is_kept_per_dish_on_the_server(make_client):
    c = make_client(mass=FakeMass())
    dish = chicken_rice_id(c)
    first = post_tray(c, menu_item_id=dish).json()
    assert first["plate_g"] is None
    assert c.put(f"/api/trays/{first['id']}/weighed", json={"weighed_g": 60, "plate_g": 310}).json()["plate_g"] == 310
    second = post_tray(c, menu_item_id=dish).json()
    assert second["plate_g"] == 310  # the next scan, from any phone
    # "0: zeroed the scale with the plate on" is about that weighing, so it doesn't replace the bowl's weight
    assert c.put(f"/api/trays/{second['id']}/weighed", json={"weighed_g": 40, "plate_g": 0}).json()["plate_g"] == 310


def test_framing_setup_needs_a_model_with_a_framing_check(make_client):
    c = make_client(mass=FakeMass())
    post_tray(c, menu_item_id=chicken_rice_id(c))
    st = c.get("/api/framing-setup").json()
    assert st["available"] is False and st["photos"] == 1 and st["state"] == "idle" and st["recommended"] == 50
    assert c.post("/api/framing-setup").status_code == 409


def test_framing_setup_counts_scans_saved_despite_a_warning(make_client):
    c = make_client(mass=FakeMass())
    dish = chicken_rice_id(c)
    for i in range(4):
        post_tray(c, menu_item_id=dish)
    c.app.state.conn.execute("UPDATE trays SET notes = 'saved despite framing warning (too close)' WHERE id = 1")
    c.app.state.conn.commit()
    use = c.get("/api/framing-setup").json()["in_use"]
    assert use == {"since": None, "scans": 4, "saved_despite_warning": 1}


def test_apply_refuses_a_stale_factor_and_the_factor_belongs_to_the_model(make_client, tmp_path):
    c = make_client(mass=FactorMass(50.0))
    dish = chicken_rice_id(c)
    ids = [post_tray(c, menu_item_id=dish).json()["id"] for _ in range(12)]
    for i in ids:
        c.put(f"/api/trays/{i}/weighed", json={"weighed_g": 40})
    assert c.post("/api/scale-check/apply", json={"factor": 0.9}).status_code == 409  # not what's suggested now
    assert c.post("/api/scale-check/apply", json={"factor": 0.8}).json()["current_factor"] == 0.8
    # a different model at the same canteen starts without it: its bias hasn't been measured
    other = FactorMass(50.0)
    other.name = "another model"
    again = create_app(Settings(db_path=tmp_path / "t.db", upload_dir=tmp_path / "up", model_dir=tmp_path / "m",
                                vision_llm="off"), mass_model=other)
    assert TestClient(again).get("/api/health").json()["grams_factor"] == 1.0


def test_scale_check_lists_weighed_plates_and_flags_a_wild_one(make_client):
    c = make_client(mass=FakeMass(50.0))
    dish = chicken_rice_id(c)
    ids = [post_tray(c, menu_item_id=dish).json()["id"] for _ in range(12)]
    for k, i in enumerate(ids):  # one plate weighed with the wrong tare: 400 g instead of ~45
        c.put(f"/api/trays/{i}/weighed", json={"weighed_g": 400 if k == 3 else 44 + k % 3})
    plates = c.get("/api/scale-check").json()["weighed"]
    assert len(plates) == 12 and [p["id"] for p in plates if p["outlier"]] == [ids[3]]
    c.put(f"/api/trays/{ids[3]}/weighed", json={"weighed_g": None})  # removed from the check
    assert len(c.get("/api/scale-check").json()["weighed"]) == 11


def test_a_site_framing_check_made_for_another_model_is_dropped(make_client, tmp_path):
    class StaleMass(FakeMass):
        framing_stale = True

    s = Settings(db_path=tmp_path / "s.db", upload_dir=tmp_path / "up", model_dir=tmp_path / "m", vision_llm="off")
    first = create_app(s)
    first.state.conn.execute("INSERT INTO site_settings VALUES ('framing_head', 'old.npz')")
    first.state.conn.commit()
    app = create_app(Settings(db_path=tmp_path / "s.db", upload_dir=tmp_path / "up", model_dir=tmp_path / "m",
                              vision_llm="off"), mass_model=StaleMass())
    st = TestClient(app).get("/api/framing-setup").json()
    assert "different model" in st["message"]
    assert app.state.conn.execute("SELECT COUNT(*) FROM site_settings WHERE key = 'framing_head'").fetchone()[0] == 0


def test_food_cost_set_in_the_app_shows_savings_in_money(make_client):
    c = make_client()
    seed.simulate(c.app.state.conn, days=28)
    assert c.get("/api/stats").json()["totals"]["food_cost_per_kg"] is None
    r = c.put("/api/food-cost", json={"food_cost_per_kg": 4}).json()
    assert r["food_cost_per_kg"] == 4 and r["set_in_app"]
    assert c.get("/api/stats").json()["totals"]["food_cost_per_kg"] == 4
    assert c.put("/api/food-cost", json={"food_cost_per_kg": -1}).status_code == 422
    assert c.put("/api/food-cost", json={}).json()["food_cost_per_kg"] is None


def test_weekday_note_only_for_a_clear_pattern():
    rng = __import__("random").Random(3)
    def dish(friday_extra):
        by_day = {k: [max(0.0, rng.gauss(40 + (friday_extra if k == 4 else 0), 15)) for _ in range(30)] for k in range(5)}
        return {"menu_item_id": 1, "name": "Fried rice", "_by_day": by_day}
    notes = stats.weekday_notes([dish(25)])
    assert notes and notes[0]["day"] == "Friday" and notes[0]["excess"] > 0.4
    assert stats.weekday_notes([dish(0)]) == []  # no pattern, no note


def test_plates_sold_a_day_scale_the_saving_to_every_plate(make_client):
    c = make_client()
    conn = c.app.state.conn
    seed.simulate(conn, days=28)
    s = c.get("/api/stats?days=28").json()
    assert s["totals"]["suggested_saving_kg_per_year_all_sold"] is None  # no dish has plates a day yet
    sug = s["suggestions"][0]
    assert sug["saving_kg_per_week_all_sold"] is None
    # the scanned sample is ~tens of trays a day; the stall sells 400 plates of it a day
    m = c.patch(f"/api/menu/{sug['menu_item_id']}", json={"plates_per_day": 400}).json()
    assert m["plates_per_day"] == 400 and m["logged_change"] is False
    s2 = c.get("/api/stats?days=28").json()
    sug2 = next(x for x in s2["suggestions"] if x["menu_item_id"] == sug["menu_item_id"])
    per_tray = sug2["projected_saving_kg_per_week"] / (sug2["trays"] / 28 * 7)
    assert sug2["saving_kg_per_week_all_sold"] == pytest.approx(per_tray * 400 * 7, rel=0.05)
    t = s2["totals"]
    assert t["suggestions_with_plates_sold"] == 1
    assert t["suggested_saving_kg_per_year_all_sold"] > t["suggested_saving_kg_per_year"]
    # 0 clears it
    assert c.patch(f"/api/menu/{sug['menu_item_id']}", json={"plates_per_day": 0}).json()["plates_per_day"] is None
    assert any(x["plates_per_day"] is None for x in c.get("/api/menu").json())


def test_a_scale_correction_keeps_the_sampling_margin():
    # after a site correction the app passes a zero bias, not None: the readings are still a model's, so
    # the serving is set from the upper end of the 85th percentile's sampling range, never deeper
    waste = [400 - (250 + 3 * i) for i in range(30)]
    (point,) = cuts(stats.suggestions([dish_with(waste)], days=7))
    (kept,) = cuts(stats.suggestions([dish_with(waste)], days=7, bias_at=lambda g: 0.0))
    assert kept["bias_allowance_g"] == 0
    assert kept["suggested_portion_g"] >= point["suggested_portion_g"]


def test_ranking_uses_every_plate_sold_only_when_all_suggested_dishes_have_it(make_client):
    c = make_client()
    seed.simulate(c.app.state.conn, days=28)
    first = c.get("/api/stats?days=28").json()["suggestions"]
    assert len(first) >= 2
    ids = [s["menu_item_id"] for s in first]
    # only the last card's dish has a sales count, scaled up hugely: the order must not change on that alone
    c.patch(f"/api/menu/{ids[-1]}", json={"plates_per_day": 5000})
    assert [s["menu_item_id"] for s in c.get("/api/stats?days=28").json()["suggestions"]] == ids
    # once every suggested dish has one, cards rank by the saving across every plate sold
    for i in ids[:-1]:
        c.patch(f"/api/menu/{i}", json={"plates_per_day": 100})
    now = c.get("/api/stats?days=28").json()["suggestions"]
    assert now[0]["menu_item_id"] == ids[-1]
    sold = [s["saving_kg_per_week_all_sold"] for s in now]
    assert sold == sorted(sold, reverse=True)


def test_scan_page_shows_a_daily_target_for_a_dish_just_changed(make_client):
    c = make_client(mass=FakeMass())
    dish = chicken_rice_id(c)
    post_tray(c, menu_item_id=dish)
    assert c.get("/api/quota").json()["daily_target_today"] == {}
    c.patch(f"/api/menu/{dish}", json={"portion_g": 300})  # has a tray, so a real change is logged
    q = c.get("/api/quota").json()
    assert q["daily_target_today"] == {str(dish): 1} and q["needed_per_day"] == 20


def test_a_dish_picked_for_the_pilot_gets_the_daily_target_before_any_change(make_client):
    c = make_client(mass=FakeMass())
    menu = c.get("/api/menu").json()
    dish = menu[0]["id"]
    assert c.patch(f"/api/menu/{dish}", json={"watch": True}).json()["watch_since"]
    assert c.get("/api/quota").json()["daily_target_today"] == {str(dish): 0}
    assert c.get("/api/menu").json()[0]["watch_since"] is not None
    c.patch(f"/api/menu/{dish}", json={"watch": False})
    assert c.get("/api/quota").json()["daily_target_today"] == {}


def test_making_the_change_ends_watch_first(make_client):
    c = make_client(mass=FakeMass())
    dish = chicken_rice_id(c)
    post_tray(c, menu_item_id=dish)
    c.patch(f"/api/menu/{dish}", json={"watch": True})
    # a real change: the flag goes, and the 14-day after-change target takes over
    m = c.patch(f"/api/menu/{dish}", json={"portion_g": 300}).json()
    assert m["logged_change"] and m["watch_since"] is None
    assert c.get("/api/quota").json()["daily_target_today"] == {str(dish): 1}
    # a small serving added for a watched dish ends it too; so does taking a dish off the menu
    other = next(x for x in c.get("/api/menu").json() if x["id"] != dish)
    c.patch(f"/api/menu/{other['id']}", json={"watch": True})
    small = c.post("/api/menu", json={"name": f"{other['name']} (small)", "portion_g": other["portion_g"] / 2,
                                      "small_of": other["id"]})
    assert small.status_code == 201
    assert next(x for x in c.get("/api/menu").json() if x["id"] == other["id"])["watch_since"] is None
    # ...and both the standard and the small dish get the daily target for the after weeks
    target = c.get("/api/quota").json()["daily_target_today"]
    assert str(other["id"]) in target and str(small.json()["id"]) in target
    third = next(x for x in c.get("/api/menu").json() if x["id"] not in (dish, other["id"], small.json()["id"]))
    c.patch(f"/api/menu/{third['id']}", json={"watch": True})
    c.delete(f"/api/menu/{third['id']}")
    assert str(third["id"]) not in c.get("/api/quota").json()["daily_target_today"]
