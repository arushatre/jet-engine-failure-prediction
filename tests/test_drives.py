import io
import urllib.error
import zipfile
from types import SimpleNamespace

import pandas as pd
import pytest

from drives import source
from drives.choose import WARNINGS, summary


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


def test_a_day_keeps_our_models_and_fills_columns_it_lacks():
    from drives.extract import MODELS, SMART, read_day
    header = "date,serial_number,model,capacity_bytes,failure,smart_5_raw\n"
    rows = f"2025-01-01,Z2,{MODELS[0]},1,1,8\n2025-01-01,A1,{MODELS[0]},1,0,\n2025-01-01,X,Other,1,0,3\n"
    day = read_day(io.BytesIO((header + rows).encode())).to_pandas()
    assert day["serial_number"].tolist() == ["A1", "Z2"]
    assert day["failure"].tolist() == [0, 1] and day["smart_5_raw"].iloc[1] == 8
    assert day[[c for c in SMART if c != "smart_5_raw"]].isna().all(axis=None)


def test_a_day_without_serial_numbers_is_refused():
    from drives.extract import read_day
    with pytest.raises(ValueError, match="serial_number"):
        read_day(io.BytesIO(b"date,model,failure\n2025-01-01,Other,0\n"))


def test_choice_summary_counts_failures_exits_and_gaps():
    days = {"ok": [0, 1, 2, 3], "failed": [0, 1], "left": [0, 1], "gap": [0, 3]}
    rows = pd.DataFrame([{"serial_number": s, "day": d, "failure": int(s == "failed" and d == 1),
                          "smart_9_raw": d, "smart_194_raw": 30, **dict.fromkeys(WARNINGS, 0)}
                         for s, ds in days.items() for d in ds])
    result = summary(rows, last=3)
    assert (result["drives"], result["failures"], result["left_without_failure"]) == (4, 1, 1)
    assert (result["drives_with_a_gap"], result["failed_drives_seen_again"]) == (1, 0)
