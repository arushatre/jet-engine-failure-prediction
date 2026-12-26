"""Read Backblaze's quarterly drive data one day at a time, without saving the zip."""
import http.client
import io
import re
import time
import urllib.error
import urllib.request
import zipfile

URL = "https://f001.backblazeb2.com/file/Backblaze-Hard-Drive-Data/data_{}.zip"
CHUNK = 1 << 22


class RemoteFile(io.RawIOBase):
    """A seekable file read over HTTP range requests."""

    def __init__(self, url):
        self.url, self.position = url, 0
        self.size = int(self._get("bytes=0-0").headers["Content-Range"].split("/")[1])

    def _get(self, span, attempts=5):
        request = urllib.request.Request(self.url, headers={"Range": span})
        for attempt in range(1, attempts + 1):
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    if response.status != 206:
                        raise OSError("the server ignored the range request")
                    self.data = response.read()
                    return response
            except urllib.error.HTTPError as error:
                if error.code < 500 or attempt == attempts:
                    raise
            except (OSError, http.client.HTTPException):
                if attempt == attempts:
                    raise
            time.sleep(2**attempt)

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset + (0, self.position, self.size)[whence]
        return self.position

    def readinto(self, buffer):
        if self.position >= self.size:
            return 0
        end = min(self.position + len(buffer), self.size) - 1
        self._get(f"bytes={self.position}-{end}")
        buffer[:len(self.data)] = self.data
        self.position += len(self.data)
        return len(self.data)


def is_public(quarter):
    try:
        RemoteFile(URL.format(quarter))
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return False
        raise
    return True


class Quarter:
    """The daily CSV files of one quarter, such as Q1_2025."""

    def __init__(self, quarter):
        self.zip = zipfile.ZipFile(io.BufferedReader(RemoteFile(URL.format(quarter)), CHUNK))
        found = {name: re.search(r"(?:^|/)(\d{4}-\d\d-\d\d)\.csv$", name)
                 for name in self.zip.namelist() if not name.startswith("__MACOSX")}
        self.days = dict(sorted((match[1], name) for name, match in found.items() if match))

    def open(self, day):
        return io.BufferedReader(self.zip.open(self.days[day]), CHUNK)
