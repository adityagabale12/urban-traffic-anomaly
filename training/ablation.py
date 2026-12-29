"""What if the classifier has never seen a kind of incident?

    python training/ablation.py  ->  adds "novelty" to models/evaluation.json

For each type we retrain the Random Forest with that type removed, then ask every judge
to pick it out of normal traffic. This is why the two judges that only know *normal*
motion stay in the ensemble although the classifier beats them on familiar types.
"""

import json
from pathlib import Path

import numpy as np
from data import load
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

from traffic_anomaly.models import Ensemble
from traffic_anomaly.schema import LEARNED

MODELS = Path(__file__).resolve().parents[1] / "models"


def main(scenes=220, tune=90):
    F, _, y = load("train", scenes)
    Ft, St, yt = load("tune", tune)
    v = Ensemble(MODELS).judge(Ft, St)
    rng = np.random.default_rng(0)
    out = {}
    for i, name in enumerate(LEARNED[1:], 1):
        keep = (y != i) & ((y > 0) | (rng.random(len(y)) < 0.25))
        rf = RandomForestClassifier(n_estimators=80, min_samples_leaf=6, max_depth=14, class_weight="balanced_subsample", n_jobs=-1, random_state=0).fit(F[keep], y[keep])
        m = (yt == 0) | (yt == i)
        blind = 1 - rf.predict_proba(Ft[m])[:, 0]
        t = yt[m] == i
        ap = lambda s: round(float(average_precision_score(t, s)), 3)  # noqa: E731
        J = v.judges[m]
        out[name] = dict(windows=int(t.sum()), classifier_blind=ap(blind), classifier=ap(J[:, 3]), forest=ap(J[:, 1]), sequence=ap(J[:, 2]), rules=ap(J[:, 0]))
        print(name, out[name], flush=True)
    p = MODELS / "evaluation.json"
    d = json.loads(p.read_text()) if p.exists() else {}
    d["novelty"] = out
    p.write_text(json.dumps(d, indent=1))


if __name__ == "__main__":
    main()
