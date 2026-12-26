import io
import urllib.error
import zipfile
from types import SimpleNamespace

import pytest

from drives import source


@pytest.fixture
def server(monkeypatch):
    """A stand-in for the web server that serves a small zip by byte range."""
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as zipped:
        zipped.writestr("data_Q1/2025-01-02.csv", "model,failure\nB,1\n")
        zipped.writestr("data_Q1/2025-01-01.csv", "model,failure\nA,0\n" * 5000)
        zipped.writestr("__MACOSX/data_Q1/._2025-01-01.csv", "junk")
    content, state = data.getvalue(), SimpleNamespace(failures=0, status=206, requests=[])

    class Response(io.BytesIO):
        def __init__(self, body, span):
            super().__init__(body)
            self.status, self.headers = state.status, {"Content-Range": span}

    def urlopen(request, timeout):
        if state.failures:
            state.failures -= 1
            raise OSError("connection dropped")
        first, last = map(int, request.headers["Range"].removeprefix("bytes=").split("-"))
        state.requests.append((first, last))
        return Response(content[first:last + 1], f"bytes {first}-{last}/{len(content)}")

    monkeypatch.setattr(source.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(source.time, "sleep", lambda seconds: None)
    return state


def test_reads_days_in_order_and_survives_dropped_connections(server):
    server.failures = 2
    quarter = source.Quarter("Q1_2025")
    assert list(quarter.days) == ["2025-01-01", "2025-01-02"]
    server.failures = 2
    assert quarter.open("2025-01-01").read().count(b"A,0") == 5000


def test_stops_if_the_server_sends_the_whole_file(server):
    server.status = 200
    with pytest.raises(OSError, match="ignored the range"):
        source.Quarter("Q1_2025")


def test_unreleased_quarter_is_not_public_but_other_errors_are_raised(monkeypatch):
    def refuse(code):
        def urlopen(request, timeout):
            raise urllib.error.HTTPError(request.full_url, code, "", None, None)
        return urlopen
    monkeypatch.setattr(source.urllib.request, "urlopen", refuse(404))
    assert not source.is_public("Q4_2026")
    monkeypatch.setattr(source.urllib.request, "urlopen", refuse(403))
    with pytest.raises(urllib.error.HTTPError):
        source.is_public("Q4_2026")
