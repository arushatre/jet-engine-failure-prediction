"""A feed file link is tried again before the live check fails it."""
import hashlib
import http.client
import json

import pytest

from scripts import verify_live

GOOD = 200, b"file", {}
DIGEST = hashlib.sha256(b"file").hexdigest()


def run(monkeypatch, replies):
    queue, waits = iter(replies), []
    monkeypatch.setattr(verify_live, "fetch", lambda url: next(queue))
    monkeypatch.setattr(verify_live.time, "sleep", waits.append)
    return verify_live.fetch_file("url", DIGEST), waits


def test_a_link_that_recovers_passes(monkeypatch, capsys):
    reply, waits = run(monkeypatch, [(0, b"timed out", {}), (503, b"", {}), GOOD])
    assert reply == GOOD and waits == [10, 30]
    assert "HTTP 0: timed out" in capsys.readouterr().out


def test_a_wrong_file_is_still_wrong_after_every_try(monkeypatch):
    wrong = 200, b"changed", {}
    reply, waits = run(monkeypatch, [wrong] * 4)
    assert reply == wrong and waits == [10, 30, 60]


def test_a_reply_cut_off_midway_is_a_failure_and_not_a_crash(monkeypatch):
    def cut_off(*args, **kwargs):
        raise http.client.IncompleteRead(b"half")

    monkeypatch.setattr(verify_live.urllib.request, "urlopen", cut_off)
    assert verify_live.fetch("https://example.com")[0] == 0


@pytest.mark.parametrize("forecasts, mark", [([], "FAIL"), ([{"folder": "x", "files": {}}], "ok  ")])
def test_an_empty_feed_fails(monkeypatch, capsys, forecasts, mark):
    feed = json.dumps({"schema": 1, "forecasts": forecasts}).encode()
    monkeypatch.setattr(verify_live, "fetch", lambda url, body=None: (
        (200, feed, {"Access-Control-Allow-Origin": "*"}) if url.endswith("/forecasts.json")
        else (0, b"", {})))
    assert verify_live.main("https://host", light=True) > 0
    assert f"{mark} feed lists a forecast" in capsys.readouterr().out
