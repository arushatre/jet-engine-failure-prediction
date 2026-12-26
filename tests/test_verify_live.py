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


RAW = "https://raw.githubusercontent.com/me/repo/refs/tags/t1/forecasts/x/a.csv"
API = "https://api.github.com/repos/me/repo/contents/forecasts/x/a.csv?ref=refs/tags/t1"


@pytest.mark.parametrize("raw, api, status, asked", [
    ((503, b"", {}), GOOD, 200, True),            # the host is down, the file is there
    ((0, b"timed out", {}), GOOD, 200, True),
    ((429, b"", {}), GOOD, 200, True),
    ((503, b"", {}), (404, b"", {}), 404, True),  # the file is really gone
    ((404, b"", {}), GOOD, 404, False),           # a broken link is never excused
    ((200, b"changed", {}), GOOD, 200, False),    # nor is a changed file
])
def test_only_a_host_that_is_down_is_replaced_by_the_api(monkeypatch, raw, api, status, asked):
    calls = []

    def fetch(url, body=None, headers=None):
        calls.append((url, headers))
        return api if url == API else raw

    monkeypatch.setattr(verify_live, "fetch", fetch)
    monkeypatch.setattr(verify_live.time, "sleep", lambda wait: None)
    monkeypatch.setenv("GITHUB_TOKEN", "secret")
    reply = verify_live.fetch_file(RAW, DIGEST)
    assert reply[0] == status and (reply == GOOD) == (asked and status == 200)
    assert (API in [url for url, _ in calls]) == asked
    # The token goes to the API and nowhere else.
    assert all("secret" not in str(headers) for url, headers in calls if url != API)


def test_the_token_does_not_follow_a_redirect(monkeypatch):
    sent = []

    def urlopen(request, timeout):
        sent.append(request)
        raise OSError("stop")

    monkeypatch.setattr(verify_live.urllib.request, "urlopen", urlopen)
    verify_live.fetch(API, headers={"Authorization": "Bearer secret"})
    assert sent[0].get_header("Authorization") == "Bearer secret"
    after = verify_live.urllib.request.HTTPRedirectHandler().redirect_request(
        sent[0], None, 302, "Found", {}, "https://elsewhere.example/a.csv")
    assert not after.has_header("Authorization")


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
