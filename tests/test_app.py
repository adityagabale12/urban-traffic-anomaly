"""The web app, from upload to report, on a real clip."""

import time

import cv2
import numpy as np
import pytest
from conftest import ROOT
from fastapi.testclient import TestClient

from traffic_anomaly.api import create_app

CLIP = ROOT / "data" / "samples" / "street-staged.mp4"


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    with TestClient(create_app(tmp_path_factory.mktemp("data"))) as c:
        yield c


def wait(client, cid, limit=180):
    for _ in range(limit * 4):
        c = client.get(f"/api/checks/{cid}").json()
        if c["status"] in ("done", "failed"):
            return c
        time.sleep(0.25)
    raise AssertionError("took too long")


@pytest.fixture(scope="module")
def done(client):
    with open(CLIP, "rb") as f:
        r = client.post("/api/checks", files={"file": ("street.mp4", f)}, data={"place": "  Test <b>road</b> ", "limit": "50", "filmed": "2026-12-01T09:30"})
    assert r.status_code == 201, r.text
    c = wait(client, r.json()["id"])
    assert c["status"] == "done", c["error"]
    return c


def test_staged_incidents_are_found_in_real_video(client, done):
    r = client.get(f"/api/checks/{done['id']}/result").json()
    types = [e["type"] for e in r["incidents"]]
    assert "wrong_way" in types and "stalled" in types and len(types) <= 4
    wrong = next(e for e in r["incidents"] if e["type"] == "wrong_way")
    assert 11 <= wrong["start"] <= 15.5
    assert done["place"] == "Test <b>road</b>"  # stored as typed, escaped by the page


def test_media_is_served(client, done):
    base = f"/api/checks/{done['id']}"
    assert client.get(f"{base}/video", headers={"Range": "bytes=0-99"}).status_code == 206
    for p in ("frame.jpg", "shots/1.jpg"):
        assert client.get(f"{base}/{p}").headers["content-type"] == "image/jpeg"


def test_marking_the_road_is_quick(client, done):
    marks = dict(corners=[[245, 130], [340, 130], [560, 330], [260, 330]], width=7, length=25)
    t = time.time()
    r = client.post(f"/api/checks/{done['id']}/adjust", json=dict(limit=40, marks=marks))
    assert r.status_code == 200 and r.json()["road"]["source"] == "marked" and time.time() - t < 8
    assert client.post(f"/api/checks/{done['id']}/adjust", json=dict(limit=50, marks=None)).json()["road"]["source"] == "estimated"


def test_bad_marks_explain_themselves(client, done):
    marks = dict(corners=[[0, 0], [100, 100], [100, 0], [0, 100]], width=7, length=25)
    r = client.post(f"/api/checks/{done['id']}/adjust", json=dict(marks=marks))
    assert r.status_code == 422 and "corners" in r.json()["detail"]


def test_feedback_is_remembered(client, done):
    cid = done["id"]
    assert client.put(f"/api/checks/{cid}/incidents/1", json={"correct": False}).status_code == 200
    assert client.get(f"/api/checks/{cid}/result").json()["incidents"][0]["feedback"] is False
    assert client.get("/api/exam").json()["feedback"][0]["total"] == 1
    assert client.put(f"/api/checks/{cid}/incidents/999", json={"correct": True}).status_code == 404


@pytest.mark.parametrize("name,body,code", [("notes.txt", b"hello", 422), ("fake.mp4", b"not a video", 422), ("empty.mp4", b"", 422)])
def test_wrong_files_are_refused_clearly(client, name, body, code):
    before = len(client.get("/api/checks").json())
    r = client.post("/api/checks", files={"file": (name, body)}, data={"place": "x"})
    assert r.status_code == code and len(r.json()["detail"]) > 20
    assert len(client.get("/api/checks").json()) == before  # nothing half-made is left behind


def test_empty_road_and_odd_format(client, tmp_path):
    """An AVI with no vehicles: must finish, say so, and still be playable in a browser."""
    p = tmp_path / "blank.avi"
    vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    for _ in range(30):
        vw.write(np.full((240, 320, 3), 90, np.uint8))
    vw.release()
    with open(p, "rb") as f:
        cid = client.post("/api/checks", files={"file": ("blank.avi", f)}, data={"place": "Empty"}).json()["id"]
    c = wait(client, cid)
    assert (c["status"], c["level"]) == ("done", "none")
    assert client.get(f"/api/checks/{cid}/video").headers["content-type"].startswith("video/webm")
    assert client.delete(f"/api/checks/{cid}").status_code == 204
    assert client.get(f"/api/checks/{cid}").status_code == 404


@pytest.mark.parametrize("cid", ["..%2f..%2fetc", "nope", "A" * 50])
def test_strange_ids_go_nowhere(client, cid):
    assert client.get(f"/api/checks/{cid}/video").status_code == 404


def test_pages_load(client):
    assert "Traffic Anomaly Lab" in client.get("/").text
    for f in ("app.js", "methods.js", "style.css", "demo/checks.json", "demo/diagram.json"):
        assert client.get(f"/{f}").status_code == 200
