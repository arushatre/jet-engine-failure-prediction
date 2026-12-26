"""The page shell: links and assets resolve, safe headers, nothing inline or third party."""
import json
import re
from html.parser import HTMLParser
from pathlib import Path

from fastapi.testclient import TestClient

from api.index import app

ROOT = Path(__file__).parents[1]
SITE = ROOT / "site"
HOME = "https://jet-engine-failure-prediction.vercel.app/"


class Tags(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.tags, self.inline_scripts, self.script = [], 0, False
        self.feed(path.read_text())

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        self.tags.append((tag, attrs))
        self.script = tag == "script" and "src" not in attrs

    def handle_data(self, data):
        self.inline_scripts += self.script and bool(data.strip())

    def handle_endtag(self, tag):
        self.script = False


PAGES = {path.name: Tags(path) for path in SITE.glob("*.html")}


def links(page):
    """Every address a page points at, with our own absolute URLs made local."""
    for tag, a in PAGES[page].tags:
        meta = a.get("content") if a.get("property", a.get("name")) in (
            "og:url", "og:image", "twitter:image") else None
        for url in (a.get("href"), a.get("src"), meta):
            if url:
                yield tag, a, url.replace(HOME, "/")


def test_every_local_link_asset_and_anchor_exists():
    routes = {route.path for route in app.routes}
    ids = {page: {a["id"] for _, a in tags.tags if "id" in a} for page, tags in PAGES.items()}
    for page in PAGES:
        for tag, _, url in links(page):
            if re.match(r"https?:", url):
                assert tag == "a" or url.startswith("https://"), url
                continue
            path, _, anchor = url.partition("#")
            if path.startswith("/api/"):
                assert path in routes, url
                continue
            target = page if not path else path.lstrip("/") or "index.html"
            assert (SITE / target).is_file(), f"{page}: {url}"
            assert not anchor or anchor in ids[target], f"{page}: {url}"
    for name in re.findall(r"(?:fetch\(|from )'([^'$]+\.(?:js|json))'",
                           "".join(p.read_text() for p in SITE.glob("*.js"))):
        assert (SITE / name).is_file(), name


def test_no_inline_script_or_handler():
    for page, tags in PAGES.items():
        assert not tags.inline_scripts, page
        assert not [k for _, a in tags.tags for k in a if k.startswith("on")], page


def test_nothing_is_loaded_from_another_site():
    for page in PAGES:
        for tag, a, url in links(page):
            if tag in ("script", "img") or (tag == "link" and a["rel"] != "canonical"):
                assert not re.match(r"(https?:)?//", url), url
    code = "".join(p.read_text() for p in [*SITE.glob("*.js"), *SITE.glob("*.html")])
    assert not re.search(r"""(fetch|import)\s*\(\s*['"`](https?:)?//|@import|url\(\s*['"]?http""",
                         code)
    assert not re.search(r"gtag|googletagmanager|analytics|sendBeacon|document\.cookie", code, re.IGNORECASE)


def test_vercel_sends_safe_headers_on_every_route():
    rules = json.loads((ROOT / "vercel.json").read_text())["headers"]
    assert [r["source"] for r in rules] == ["/forecasts.json", "/((?!api/docs).*)",
                                             "/api/docs(.*)"]
    feed, strict, docs = ({h["key"]: h["value"] for h in r["headers"]} for r in rules)
    # Only the public feed may be read from other sites. The strict rule matches it too.
    assert set(feed) == {"Access-Control-Allow-Origin", "Cache-Control"}
    assert "Access-Control-Allow-Origin" not in strict | docs
    for headers in (strict, docs):
        assert headers["X-Content-Type-Options"] == "nosniff"
        assert headers["Referrer-Policy"] and headers["Permissions-Policy"]
        assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]
        assert "Cache-Control" not in headers  # an old drives.json must never meet a new page
    csp = strict["Content-Security-Policy"]
    for part in ("default-src 'self'", "base-uri 'none'", "form-action 'self'"):
        assert part in csp
    assert "script-src" not in csp and "http" not in csp  # so scripts fall back to 'self'
    assert "https://cdn.jsdelivr.net" in docs["Content-Security-Policy"]


def test_share_image_is_the_size_the_tags_say():
    png = (SITE / "share.png").read_bytes()
    assert (int.from_bytes(png[16:20]), int.from_bytes(png[20:24])) == (1200, 630)
    assert len(png) < 300_000


def test_unknown_api_paths_are_a_json_404():
    reply = TestClient(app).get("/api/nope")
    assert (reply.status_code, reply.json()) == (404, {"detail": "Not Found"})
