import json

import pandas as pd
import pytest

import run
from rul.artifact import Artifact
from rul.data import RAW, load_test


@pytest.fixture(scope="module")
def artifact():
    return Artifact()


@pytest.fixture(scope="module")
def test_engines():
    if not (RAW / "test_FD001.txt").exists():
        pytest.skip("needs the NASA data: run `python run.py` once")
    return load_test()[0]


def test_saved_model_reproduces_the_published_predictions(artifact, test_engines):
    last = test_engines.groupby("unit")["cycle"].idxmax()
    predicted = artifact.predict(artifact.features(test_engines).loc[last]).round(2)
    published = pd.read_json(run.SITE / "engines.json")[predicted.columns]
    pd.testing.assert_frame_equal(predicted.reset_index(drop=True), published, atol=0.0051)


def test_contributions_add_up_to_the_prediction(artifact, test_engines):
    row = artifact.features(test_engines[test_engines["unit"] == 40]).tail(1)
    by_sensor, start = artifact.contributions(row)
    assert by_sensor.sum() + start == pytest.approx(artifact.boosters["point"].predict(row)[0])
    assert set(by_sensor.index) == {*artifact.meta["sensors"], "cycle"}


def test_metadata_matches_the_published_margin(artifact):
    validation = json.loads((run.RESULTS / "validation.json").read_text())
    assert artifact.meta["conformal_margin"] == validation["range"]["margin"]
