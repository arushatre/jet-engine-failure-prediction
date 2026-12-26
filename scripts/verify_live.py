"""Check the public site: `python scripts/verify_live.py [url]`. Exits non-zero on any failure."""
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parents[1]
SITE = "https://jet-engine-failure-prediction.vercel.app"


def fetch(url, body=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def main(site):
    sys.path.insert(0, str(ROOT))
    from scripts.build_demo import OUT, requests

    failed = []

    def check(name, passed):
        print("ok  " if passed else "FAIL", name)
        if not passed:
            failed.append(name)

    for path in sorted(p for p in (ROOT / "site").rglob("*") if p.is_file()):
        name = path.relative_to(ROOT / "site").as_posix()
        check(f"{name} is the local file", fetch(f"{site}/{name}") == (200, path.read_bytes()))
    check("home page", fetch(site)[0] == 200)
    check("health", json.loads(fetch(f"{site}/api/health")[1]).get("status") == "ok")
    recordings = json.loads((OUT / "recordings.json").read_text())
    files = json.loads((OUT / "engines.json").read_text())
    bodies = requests(files, [r["scenario"] for r in recordings.values()])
    for (name, recording), body in zip(recordings.items(), bodies):
        status, reply = fetch(f"{site}/api/predict", body)
        reply = json.loads(reply)
        reply.pop("latency_ms", None)
        check(f"live prediction equals the {name} recording",
              (status, reply) == (200, recording["reply"]))
    check("bad input is refused", fetch(f"{site}/api/predict", {"cycles": []})[0] == 422)
    return len(failed)


if __name__ == "__main__":
    sys.exit(1 if main(*(sys.argv[1:] or [SITE])) else 0)
