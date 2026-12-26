"""Save the frozen FD001 model in LightGBM's native format, and predict from the saved files.

`python -m rul.artifact` rebuilds it. Serving needs neither the training data nor scikit-learn.
"""
import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import lightgbm
import pandas as pd

from rul.data import RAW
from rul.features import build_features
from rul.metrics import AT_RISK, RUL_CAP, widen

ROOT = Path(__file__).parents[1]
VERSION = "fd001-v1"
ARTIFACT = ROOT / "artifacts" / VERSION
PARTS = {"point": "lightgbm", "low": "lightgbm_low", "high": "lightgbm_high"}


class Artifact:
    def __init__(self, folder=ARTIFACT):
        self.meta = json.loads((folder / "metadata.json").read_text())
        self.config = SimpleNamespace(**self.meta["features"])
        self.boosters = {part: lightgbm.Booster(model_file=folder / f"{part}.txt")
                         for part in PARTS}

    def features(self, history):
        return build_features(history, self.meta["sensors"], self.config)

    def predict(self, features):
        """One row per feature row: point estimate, widened range and early-warning value."""
        raw = {part: pd.Series(booster.predict(features, num_threads=1), index=features.index)
               .clip(0, RUL_CAP) for part, booster in self.boosters.items()}
        low, high = widen(raw["low"], raw["high"], self.meta["conformal_margin"])
        return pd.DataFrame({"predicted": raw["point"], "low": low, "high": high,
                             "warning": raw["low"].clip(upper=raw["point"])})

    def contributions(self, features):
        """Cycles added or removed by each sensor for one row, and the starting value."""
        values = self.boosters["point"].predict(features, pred_contrib=True, num_threads=1)[0]
        groups = [column.split("_")[0] for column in features.columns]
        by_sensor = pd.Series(values[:-1]).groupby(groups).sum()
        return by_sensor, float(values[-1])


def build(folder=ARTIFACT):
    from rul.data import fetch, load_train
    from rul.features import informative_sensors
    from rul.models import FINAL, make_model

    fetch()
    train = load_train()
    sensors = informative_sensors(train)
    features = build_features(train, sensors, FINAL)
    folder.mkdir(parents=True, exist_ok=True)
    for part, name in PARTS.items():
        model = make_model(name, FINAL).fit(features, train["RUL"].clip(upper=RUL_CAP))
        model.booster_.save_model(folder / f"{part}.txt")
    margin = json.loads((ROOT / "results" / "validation.json").read_text())["range"]["margin"]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
                            capture_output=True, text=True).stdout.strip()
    (folder / "metadata.json").write_text(json.dumps({
        "version": VERSION, "git_commit": commit, "sensors": sensors,
        "features": {"window": FINAL.window, "slope": FINAL.slope, "cycle": FINAL.cycle},
        "lightgbm": FINAL.lightgbm, "rul_cap": RUL_CAP, "alert_below": AT_RISK,
        "conformal_margin": margin, "lightgbm_version": lightgbm.__version__,
        "training_sha256": hashlib.sha256((RAW / "train_FD001.txt").read_bytes()).hexdigest(),
    }, indent=2) + "\n")


if __name__ == "__main__":
    build()
