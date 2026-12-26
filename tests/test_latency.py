"""The timed request is a real one, so it gets the full answer."""
import pytest
from fastapi.testclient import TestClient

from api.index import app
from scripts import latency

client = TestClient(app)


def answer(url, body=None):
    path = url.removeprefix("https://host")
    reply = client.post(path, content=body, headers={"content-type": "application/json"}) if body else client.get(path)
    assert reply.status_code == 200, reply.text
    return 1.0, reply.json()


def test_every_timed_call_gets_a_prediction_and_its_contributions(monkeypatch, capsys):
    replies = []

    def call(url, body=None):
        ms, reply = answer(url, body)
        replies.append(reply)
        return ms, reply

    monkeypatch.setattr(latency, "CALLS", 2)
    monkeypatch.setattr(latency, "call", call)
    latency.main("https://host")
    assert [r["state"] for r in replies[1:]] == ["TRUST"] * 2
    assert all("contributions" in r for r in replies[1:])
    assert '"calls": 2' in capsys.readouterr().out


def test_a_reply_without_a_prediction_is_an_error(monkeypatch):
    def refused(url, body=None):
        return 1.0, {"instance_age_s": 9, "predicted": None, "state": "DONT_TRUST", "latency_ms": 1}

    monkeypatch.setattr(latency, "call", refused)
    with pytest.raises(SystemExit, match="no prediction"):
        latency.main("https://host")
