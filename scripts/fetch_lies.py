"""Download the lies players sent, for `python scripts/learn_game.py --lies data/lies.jsonl`.

`vercel env pull` first, then `set -a; . ./.env.local; set +a; python scripts/fetch_lies.py`.
Every line is judged again when it is trained on, so a file edited in the store cannot claim a win.
"""
import json
from pathlib import Path

from vercel.blob import sync as blob

OUT = Path(__file__).parents[1] / "data" / "lies.jsonl"


def main():
    rows = [json.loads(blob.get_blob(item.pathname, access="private").body)
            for item in blob.query_blobs(prefix="lies/")]
    OUT.write_text("".join(json.dumps(row) + "\n" for row in rows))
    print(f"{len(rows)} lies, {sum(row['fooled'] for row in rows)} of them worked: {OUT}")


if __name__ == "__main__":
    main()
