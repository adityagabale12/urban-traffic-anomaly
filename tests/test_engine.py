"""Behaviour that matters to a user, including every fault found in version 1."""

import numpy as np
import pytest
from conftest import ROOT, make, road

from traffic_anomaly import geometry, incidents, insights, words
from traffic_anomaly.features import NAMES, Scene, windows
from traffic_anomaly.kinematics import build_track
from traffic_anomaly.schema import LEARNED
from traffic_anomaly.simulate import simulate
from traffic_anomaly.tracker import Tracker


def kinds(tracks, ens, **k):
    return [(e["type"], e["track"]) for e in incidents.find(tracks, ens, **k)[0]]


# ------------------------------------------------ faults in version 1

@pytest.mark.parametrize("direction", [1, -1])
def test_ordinary_traffic_is_quiet_in_either_direction(ensemble, direction):
    """V1 assumed traffic flows left to right and called everyone else wrong-way."""
    assert kinds(road(direction), ensemble) == []


def test_steady_vehicle_has_no_phantom_braking(car):
    """V1 differentiated raw jitter and reported sudden stops on steady traffic."""
    k = car(1, (0, 0), (12, 0), noise=0.15)
    assert k.acc[5:-5].min() > -2.5


@pytest.mark.parametrize("fps", [5, 10, 25])
def test_speed_does_not_depend_on_frame_rate(fps):
    """V1 doubled every speed when frames were skipped."""
    k = make(3, (0, 0), (10, 0), fps=fps)
    assert np.median(k.speed) == pytest.approx(10, rel=0.04)


# ------------------------------------------------ what it must find

@pytest.mark.parametrize("speed,cls", [(5, "motorcycle"), (11, "car")])
def test_wrong_side_is_found_and_named(ensemble, speed, cls):
    """Slow scooter or fast car: V2's first draft only knew the slow one."""
    tracks = road() + [make(99, (40, 0.5), (-speed, 0), 78 / speed, cls=cls, t0=8)]
    found = kinds(tracks, ensemble)
    assert ("wrong_way", 99) in found
    assert {t for t, _ in found} <= {"wrong_way", "near_miss"}


def test_breakdown_is_found(ensemble):
    stop = lambda t: (-40 + 10 * min(t, 4) + (10 * (min(t, 5.5) - 4) - 3.33 * (min(t, 5.5) - 4) ** 2 if t > 4 else 0), 0.0)  # noqa: E731
    tracks = [k for k in road(n=20) if k.id % 2 == 0] + [make(99, None, None, 24, path=stop, t0=4)]
    assert ("stalled", 99) in kinds(tracks, ensemble)


def test_speeding_uses_the_posted_limit(ensemble):
    tracks = road(speed=9) + [make(99, (-40, 0), (21, 0), 3.8, t0=9)]
    assert ("speeding", 99) in kinds(tracks, ensemble, limit_kmh=50)


def test_near_miss_needs_real_danger():
    a = make(1, (-20, 0), (9, 0), 5)
    b = make(2, (0, -22), (0, 10), 5, cls="motorcycle")
    assert [e["type"] for e in incidents.near_misses([a, b])] == ["near_miss"]
    late = make(3, (0, -60), (0, 10), 9, cls="motorcycle")
    assert incidents.near_misses([a, late]) == []


def test_oncoming_lane_is_not_a_near_miss():
    a, b = make(1, (-40, 0), (10, 0)), make(2, (40, 3.4), (-10, 0))
    assert incidents.near_misses([a, b]) == []


def test_quiet_simulated_junction_stays_quiet(ensemble):
    """Queues at a red light are the hardest ordinary thing to get right."""
    found = [k for seed in (901, 902, 903) for k, _ in kinds(simulate("cross", 60, 0.4, (), seed).tracks, ensemble) if k in LEARNED]
    assert len(found) <= 2


# ------------------------------------------------ parts

def test_marked_road_gives_true_metres():
    g = geometry.from_marked([[400, 200], [600, 200], [800, 600], [200, 600]], 7, 30)
    assert np.allclose(g.to_metres([[400, 200], [800, 600]]), [[0, 30], [7, 0]], atol=1e-6)


@pytest.mark.parametrize("bad", [[[0, 0], [100, 100], [100, 0], [0, 100]], [[0, 0], [1, 0], [1, 1], [0, 1]]])
def test_impossible_marks_are_refused(bad):
    with pytest.raises(ValueError):
        geometry.from_marked(bad, 7, 20)


def test_camera_height_is_recovered():
    """Boxes made for a camera 6 m up with the horizon at row 100 of a 720p frame."""
    rng = np.random.default_rng(0)
    y = rng.uniform(220, 700, 200)
    h = 1.55 * (y - 100) / 6 * rng.normal(1, 0.06, 200)
    x = rng.uniform(100, 1100, 200)
    g = geometry.estimate(np.c_[x, y - h, x + h, y], ["car"] * 200, 1280, 720)
    assert g.source == "estimated"
    assert g.horizon == pytest.approx(100, abs=25)
    assert 1 / (g.H[2, 1] / g.H[0, 0]) == pytest.approx(6, rel=0.12)


def test_no_vehicles_still_gives_a_scale():
    assert geometry.estimate(np.zeros((0, 4)), [], 640, 360).source == "flat"


def test_tracker_keeps_ids_through_a_gap():
    tr = Tracker()
    for i in range(40):
        t = i / 10
        a, b = [100 + 12 * i, 100, 160 + 12 * i, 140], [700 - 10 * i, 220, 760 - 10 * i, 260]
        boxes = np.array([a, b] if not 15 <= i < 21 else [b], float)
        tr.step(t, boxes, np.full(len(boxes), 0.8), np.full(len(boxes), 2))
    assert len(tr.finish()) == 2


def test_person_and_vehicle_never_swap():
    tr = Tracker()
    for i in range(20):
        tr.step(i / 10, np.array([[100.0, 100, 130, 180]]), np.array([0.8]), np.array([0 if i < 10 else 2]))
    assert len({k.votes.most_common(1)[0][0] for k in tr.finish()}) == 2


def test_own_track_never_votes_for_itself():
    lone = make(1, (-20, 0), (10, 0), 4)
    s = Scene([lone]).spot(1, lone.xy[10:12], np.array([1.0, 0]))
    assert s["agree"] == 0 and s["oppose"] == 0


def test_window_layout_matches_names():
    tracks = road(n=6)
    f = next(windows(Scene(tracks), tracks[2]))
    assert len(f[2]) == len(NAMES) and f[3].shape == (32, 6) and np.isfinite(f[2]).all()


def test_short_or_broken_tracks_are_dropped():
    assert build_track(1, "car", [0, 0.1, 0.2], np.zeros((3, 2))) is None


def test_crossing_wait_grows_with_traffic():
    calm, busy = road(n=8), road(n=8) + [make(50 + i, (-40, 0), (10, 0), 8, t0=0.8 + i * 1.7) for i in range(8)]
    a, b = (insights.crossing(t, Scene(t), 30) for t in (calm, busy))
    assert b["typical_wait"] >= a["typical_wait"] and 0 <= b["safe_share"] <= 1


def test_headlines_read_naturally():
    e = lambda k: dict(type=k, severity=3)  # noqa: E731
    assert words.headline([], 38, 12) == ("clear", "Nothing dangerous seen in 38 seconds")
    assert words.headline([e("wrong_way"), e("stalled")], 38, 9)[1] == "1 wrong-side vehicle and 1 vehicle stopped on the road in 38 seconds"
    assert words.headline([], 38, 0)[0] == "none"


def test_models_do_not_need_pickle():
    names = {p.suffix for p in (ROOT / "models").iterdir()}
    assert names <= {".onnx", ".npz", ".json"}


def test_lost_vehicle_is_rejoined():
    from traffic_anomaly.kinematics import stitch

    a, b = make(1, (0, 0), (10, 0), 4), make(2, (50, 0), (10, 0), 4, t0=5)
    other = make(3, (0, 3.5), (10, 0), 9)
    joined, alias = stitch([a, b, other])
    assert sorted(k.id for k in joined) == [1, 3] and alias[2] == 1
    assert len(joined[0]) == pytest.approx(90, abs=2)


def test_swapped_ids_do_not_become_a_u_turn():
    from traffic_anomaly import video

    t = np.arange(0, 6, 0.1)
    x = np.where(t < 3, 100 + 120 * t, 460 - 120 * (t - 3))
    box = np.c_[x, np.full(60, 100.0), x + 40, np.full(60, 120.0)]
    clip = video.Clip("", 1280, 720, 10, 60, 6.0)
    g = geometry.Ground(np.diag([0.1, -0.1, 1.0]), "flat")
    parts = video.to_tracks([video.Observation(1, "car", t, box, np.ones(60))], g, clip)
    assert len(parts) == 2 and len({k.id for k in parts}) == 2
