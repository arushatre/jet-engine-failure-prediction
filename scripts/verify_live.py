"""Check the public site: `python scripts/verify_live.py [--light] [url]`.

Exits non-zero on any failure. `--light` is for the daily check, when this checkout may be newer than
the site: it skips comparing the site's files with the local ones, and replays the site's own demo.
"""
import hashlib
import http.client
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parents[1]
SITE = "https://jet-engine-failure-prediction.vercel.app"
WAITS = (10, 30, 60)  # seconds before each new try of a file link


def fetch(url, body=None, headers=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    for name, value in (headers or {}).items():  # a token must not follow a redirect to another host
        request.add_unredirected_header(name, value)
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, response.read(), response.headers
    except urllib.error.HTTPError as error:
        return error.code, error.read(), error.headers
    except (OSError, http.client.HTTPException) as error:  # down, refused, timed out or cut off
        return 0, repr(error).encode(), {}


def described(reply):
    """The HTTP status of a reply, and the error text when there was no HTTP reply."""
    status, raw = reply[:2]
    return f"HTTP {status}" + ("" if status else f": {raw.decode(errors='replace')}")


def fetch_file(url, digest):
    """A feed file link. GitHub's raw file host at times answers its own runners with 503 for minutes,
    so it is tried again, and if it stays down the same tagged file is read through GitHub's API."""
    for wait in WAITS:
        reply = fetch(url)
        if reply[0] == 200 and hashlib.sha256(reply[1]).hexdigest() == digest:
            return reply
        print(f"     {described(reply)}, trying again in {wait} s: {url}")
        time.sleep(wait)
    reply = fetch(url)
    raw = "https://raw.githubusercontent.com/"
    if url.startswith(raw) and (reply[0] in (0, 429) or reply[0] >= 500):
        print(f"     {described(reply)}, reading the file through GitHub's API: {url}")
        owner, repo, refs, tags, tag, path = url.removeprefix(raw).split("/", 5)
        token = os.environ.get("GITHUB_TOKEN")
        return fetch(f"https://api.github.com/repos/{owner}/{repo}/contents/{path}?ref={refs}/{tags}/{tag}",
                     headers={"Accept": "application/vnd.github.raw+json",
                              **({"Authorization": f"Bearer {token}"} if token else {})})
    return reply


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

    def check(name, passed, *replies):
        print("ok  " if passed else "FAIL", name)
        if not passed:
            failed.append(name)
            for reply in replies:
                print("    ", described(reply))

    listed = subprocess.run(["git", "-C", str(ROOT), "ls-files", "site"], check=True,
                            capture_output=True, text=True).stdout.split()
    for path in (ROOT / name for name in listed if not light):
        name = path.relative_to(ROOT / "site").as_posix()
        status, served, _ = reply = fetch(f"{site}/{name}")
        ok = status in ((200, 404) if name == "404.html" else (200,))
        check(f"{name} is the local file", ok and served == path.read_bytes(), reply)
    status, served, headers = reply = fetch(f"{site}/forecasts.json")
    feed = parsed(served)
    check("feed is JSON and open to other sites",
          status == 200 and feed.get("schema") == 1
          and headers.get("Access-Control-Allow-Origin") == "*", reply)
    check("feed lists a forecast", feed.get("forecasts"), reply)
    for entry in feed.get("forecasts", []):
        for name, file in entry["files"].items():
            local = hashlib.sha256((ROOT / "forecasts" / entry["folder"] / name).read_bytes())
            status, served, _ = reply = fetch_file(file["url"], file["sha256"])
            check(f"feed link to {entry['folder']}/{name} serves the published file",
                  status == 200 and hashlib.sha256(served).hexdigest()
                  == file["sha256"] == local.hexdigest(), reply)
    reply = fetch(site)
    check("home page", reply[0] == 200, reply)
    reply = fetch(f"{site}/api/health")
    check("health", parsed(reply[1]).get("status") == "ok", reply)
    names = "demo/recordings.json", "demo/engines.json"
    replies = [fetch(f"{site}/{name}") for name in names] if light else []
    recordings, files = map(parsed, [r[1] for r in replies] if light else
                            [(ROOT / "site" / name).read_bytes() for name in names])
    check("demo data", recordings and files, *replies)
    bodies = requests(files, [r["scenario"] for r in recordings.values()]) if files else []
    for (name, recording), body in zip(recordings.items(), bodies):
        status, served, _ = reply = fetch(f"{site}/api/predict", body)
        answer = parsed(served)
        answer.pop("latency_ms", None)
        check(f"live prediction equals the {name} recording",
              (status, answer) == (200, recording["reply"]), reply)
    reply = fetch(f"{site}/api/predict", {"cycles": []})
    check("bad input is refused", reply[0] == 422, reply)
    return len(failed)


if __name__ == "__main__":
    urls = [a for a in sys.argv[1:] if a != "--light"]
    sys.exit(1 if main(*(urls or [SITE]), light="--light" in sys.argv) else 0)
