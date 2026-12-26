"""A feed file link is tried again before the live check fails it."""
import hashlib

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
