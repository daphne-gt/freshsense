"""API tests: python -m pytest tests -q   (run from repo root)

Fixtures are three images cropped from the dataset preview (results/clara_run/dataset_examples.png).
"""
import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app.backend.main as m

FIX = Path(__file__).parent / "fixtures"


def _img(rgb):
    b = io.BytesIO(); Image.new("RGB", (120, 120), rgb).save(b, "PNG"); return b.getvalue()


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "STORE", tmp_path / "inv.json")
    return TestClient(m.app)


@pytest.mark.skipif(m.vision.clf is None, reason="trained CNN not available")
def test_cnn_predictions_and_safety_override(client):
    def analyze(name):
        r = client.post("/api/analyze", files={"image": (name, (FIX / name).read_bytes(), "image/jpeg")},
                        data={"storage_location": "fridge", "days_since_purchase": "2"})
        assert r.status_code == 200, r.text
        return r.json()
    apple, banana, orange = analyze("fresh_apple.jpg"), analyze("rotten_banana.jpg"), analyze("rotten_orange.jpg")
    assert (apple["food"], apple["freshness"]) == ("apple", "fresh") and apple["remaining_days"] > 0
    for it, food in ((banana, "banana"), (orange, "orange")):
        assert (it["food"], it["freshness"]) == (food, "spoiled")
        assert it["remaining_days"] == 0.0 and it["urgency"]["level"] == "discard"
    inv = client.get("/api/inventory").json()
    assert inv[-1]["food"] == "apple"                      # spoiled items are listed first
    assert all(r["uses"] != ["banana"] for r in client.get("/api/recipes").json())  # never cook spoiled food


def test_heuristic_fallback_flow(client, monkeypatch):
    monkeypatch.setattr(m.vision, "clf", None)
    r = client.post("/api/analyze", files={"image": ("banana.png", _img((235, 210, 50)), "image/png")},
                    data={"storage_location": "counter", "days_since_purchase": "2"})
    it = r.json()
    assert it["food"] == "banana" and it["freshness"] == "fresh" and it["remaining_days"] >= 0
    client.post("/api/inventory/demo")
    inv = client.get("/api/inventory").json()
    ranks = [i["urgency"]["rank"] for i in inv]
    assert ranks == sorted(ranks)
    recs = client.get("/api/recipes").json()
    assert recs and all(r["uses"] for r in recs)
    assert client.delete(f"/api/inventory/{inv[0]['id']}").status_code == 200
