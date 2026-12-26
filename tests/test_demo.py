import json

import pytest

from rul import data
from scripts import build_demo


def load(name):
    return json.loads((build_demo.OUT / name).read_text())


def test_recording_is_what_the_api_says_now():
    recording = load("recording.json")
    assert recording["scenario"] == build_demo.SCENARIO
    assert recording["reply"] == build_demo.reply(load("engines.json"), recording["scenario"])


@pytest.mark.skipif(not all((data.RAW / f).exists() for f in data.FILES), reason="no NASA files")
def test_demo_engines_match_the_nasa_files():
    assert load("engines.json") == build_demo.engines()


def test_demo_data_stays_small():
    assert sum(f.stat().st_size for f in build_demo.OUT.iterdir()) < 400_000
