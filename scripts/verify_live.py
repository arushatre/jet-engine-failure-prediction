"""Check the public site: `python scripts/verify_live.py [--light] [url]`.

Exits non-zero on any failure. `--light` is for the daily check, when this checkout may be newer than
the site: it skips comparing the site's files with the local ones, and replays the site's own demo.
"""
import hashlib
import json
import subprocess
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
            return response.status, response.read(), response.headers
    except urllib.error.HTTPError as error:
        return error.code, error.read(), error.headers
    except OSError as error:  # down, refused or timed out
        return 0, str(error).encode(), {}


def parsed(raw):
    """The reply as a dict, or an empty one when a page or an error came back instead."""
    try:
        return json.loads(raw)
    except ValueError:
        return {}


def main(site, light=False):
    sys.path.insert(0, str(ROOT))
    from scripts.build_demo import requests

    site = site.rstrip("/")
    failed = []

    def check(name, passed):
        print("ok  " if passed else "FAIL", name)
        if not passed:
            failed.append(name)

    listed = subprocess.run(["git", "-C", str(ROOT), "ls-files", "site"], check=True,
                            capture_output=True, text=True).stdout.split()
    for path in (ROOT / name for name in listed if not light):
        name = path.relative_to(ROOT / "site").as_posix()
        status, served, _ = fetch(f"{site}/{name}")
        ok = status in ((200, 404) if name == "404.html" else (200,))
        check(f"{name} is the local file", ok and served == path.read_bytes())
    status, served, headers = fetch(f"{site}/forecasts.json")
    feed = parsed(served)
    check("feed is JSON and open to other sites",
          status == 200 and feed.get("schema") == 1
          and headers.get("Access-Control-Allow-Origin") == "*")
    for entry in feed.get("forecasts", []):
        for name, file in entry["files"].items():
            local = hashlib.sha256((ROOT / "forecasts" / entry["folder"] / name).read_bytes())
            status, served, _ = fetch(file["url"])
            check(f"feed link to {entry['folder']}/{name} serves the published file",
                  status == 200 and hashlib.sha256(served).hexdigest()
                  == file["sha256"] == local.hexdigest())
    check("home page", fetch(site)[0] == 200)
    check("health", parsed(fetch(f"{site}/api/health")[1]).get("status") == "ok")
    recordings, files = (
        parsed(fetch(f"{site}/{name}")[1] if light else (ROOT / "site" / name).read_bytes())
        for name in ("demo/recordings.json", "demo/engines.json"))
    check("demo data", recordings and files)
    bodies = requests(files, [r["scenario"] for r in recordings.values()]) if files else []
    for (name, recording), body in zip(recordings.items(), bodies):
        status, reply, _ = fetch(f"{site}/api/predict", body)
        reply = parsed(reply)
        reply.pop("latency_ms", None)
        check(f"live prediction equals the {name} recording",
              (status, reply) == (200, recording["reply"]))
    check("bad input is refused", fetch(f"{site}/api/predict", {"cycles": []})[0] == 422)
    return len(failed)


if __name__ == "__main__":
    urls = [a for a in sys.argv[1:] if a != "--light"]
    sys.exit(1 if main(*(urls or [SITE]), light="--light" in sys.argv) else 0)
