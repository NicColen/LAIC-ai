"""Select or replay a small, observer-disjoint iNaturalist Open Data cohort."""
import argparse
from collections import Counter
from datetime import date
from io import BytesIO
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

from PIL import Image, ImageOps, UnidentifiedImageError

from bioclip.features import FORMAT, digest, manifest, packed

SPECIES = {
    6930: "Anas platyrhynchos", 7089: "Branta canadensis",
    4956: "Ardea herodias", 144455: "Ardea alba",
    4940: "Egretta thula", 5020: "Butorides virescens",
}
START, END = "2025-09-01", "2026-06-30"
N = 8  # each partition, per species
LOCK = Path(__file__).with_name("waterbirds-v1.json")
API = "https://api.inaturalist.org/v1/observations"
AWS = "https://inaturalist-open-data.s3.amazonaws.com/photos/"
AGENT = "LAIC-ai/1.0 (https://github.com/NicColen/LAIC-ai)"
LOCK_FIELDS = {"taxon", "observation", "photo", "split", "sha256"}


def request(url, limit):
    for attempt in range(3):
        try:
            if url.startswith(API):
                time.sleep(1.1)
            with urlopen(Request(url, headers={"User-Agent": AGENT}), timeout=45) as response:
                data = response.read(limit + 1)
                if len(data) > limit:
                    raise ValueError("Unexpected response size")
                return data
        except (URLError, TimeoutError) as exc:
            if attempt == 2 or (isinstance(exc, HTTPError) and exc.code < 500 and exc.code != 429):
                raise
            time.sleep(5 * (attempt + 1))


def observations(**params):
    url = API + "?" + urlencode(params)
    return json.loads(request(url, 32 * 1024 * 1024))["results"]


def eligible(record, taxon, photo_id=None):
    """Return only whitelisted metadata. Never persist coordinates or user profiles."""
    species = record.get("taxon") or {}
    user_id = (record.get("user") or {}).get("id")
    observed = record.get("observed_on") or ""
    uploaded = (record.get("created_at") or "")[:10]
    if (taxon not in SPECIES or species.get("id") != taxon or species.get("name") != SPECIES[taxon]
            or record.get("quality_grade") != "research" or record.get("captive")
            or record.get("license_code") != "cc0" or not START <= observed <= END
            or uploaded < START or not isinstance(user_id, int) or not isinstance(record.get("id"), int)):
        return None
    for photo in record.get("photos") or []:
        pid = photo.get("id")
        if (photo.get("license_code") != "cc0" or photo.get("hidden") or not isinstance(pid, int)
                or (photo_id is not None and pid != photo_id)):
            continue
        suffix = Path(urlsplit(photo.get("url") or "").path).suffix
        if suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        return {"taxon": taxon, "observation": record["id"], "photo": pid,
                "observer": user_id, "suffix": suffix}
    return None


def priority(row):
    return digest(packed(["waterbirds-v1", row["observation"]]))


def candidates(taxon):
    pool = {}
    for page in range(1, 4):
        records = observations(taxon_id=taxon, d1=START, d2=END, photos="true",
                               quality_grade="research", license="cc0", photo_license="cc0",
                               order_by="id", order="asc", page=page, per_page=200)
        for record in records:
            row = eligible(record, taxon)
            if row:
                pool[row["observation"]] = row
        if len(records) < 200 or len({r["observer"] for r in pool.values()}) >= 4 * N:
            break
    print(SPECIES[taxon], "eligible records", len(pool), "observers",
          len({r["observer"] for r in pool.values()}), flush=True)
    return sorted(pool.values(), key=priority)


def photo_bytes(row):
    url = AWS + str(row["photo"]) + "/medium" + row["suffix"]
    return request(url, 5 * 1024 * 1024)


def fingerprint(data):
    with Image.open(BytesIO(data), formats=["JPEG", "PNG"]) as image:
        if max(image.size) > 1024 or getattr(image, "n_frames", 1) != 1:
            raise ValueError("Expected a single medium-sized photo")
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        return digest(packed(rgb.size) + rgb.tobytes())


def select(pool, root, locked=None):
    observers, photos, pixels, observations_seen = set(), set(), set(), set()
    counts = Counter()
    selected = []
    for row in pool:
        taxon = row["taxon"]
        if counts[taxon] == 2 * N:
            continue
        if (row["observer"] in observers or row["photo"] in photos
                or row["observation"] in observations_seen):
            if locked is not None:
                raise ValueError("Snapshot contains a repeated observer, photo or observation")
            continue
        try:
            data = photo_bytes(row)
            signature = fingerprint(data)
        except (HTTPError, UnidentifiedImageError) as exc:
            if locked is not None or (isinstance(exc, HTTPError) and exc.code not in (403, 404, 410)):
                raise
            continue
        if signature in pixels:
            if locked is not None:
                raise ValueError("Repeated decoded image in snapshot")
            continue
        split = "support" if counts[taxon] < N else "query"
        item = {key: row[key] for key in ("taxon", "observation", "photo")}
        item.update(split=split, sha256=digest(data))
        if locked is not None and locked[len(selected)] != item:
            raise ValueError("Observation, label, split or image bytes changed. No automatic replacement.")
        (root / str(row["photo"])).write_bytes(data)
        observers.add(row["observer"])
        photos.add(row["photo"])
        observations_seen.add(row["observation"])
        pixels.add(signature)
        counts[taxon] += 1
        selected.append(item)
    if counts != Counter({taxon: 2 * N for taxon in SPECIES}):
        raise ValueError(f"Insufficient coverage for the fixed panel: {dict(counts)}")
    return selected


def replay(locked):
    if len(locked) != len(SPECIES) * N * 2 or any(
        set(entry) != LOCK_FIELDS or entry["taxon"] not in SPECIES or
        any(type(entry[key]) is not int for key in ("taxon", "observation", "photo")) or
        not re.fullmatch("[0-9a-f]{64}", entry["sha256"]) for entry in locked
    ):
        raise ValueError("Invalid benchmark snapshot")
    current = {}
    # Keep observation-detail requests below the API's default 30-record page.
    batch_size = 24
    for start in range(0, len(locked), batch_size):
        ids = ",".join(str(r["observation"]) for r in locked[start:start + batch_size])
        metadata = json.loads(request(f"{API}/{ids}", 32 * 1024 * 1024))
        current.update({r["id"]: r for r in metadata["results"]})
    pool = []
    for entry in locked:
        record = current.get(entry["observation"], {})
        row = eligible(record, entry["taxon"], entry["photo"])
        if row is None:
            raise ValueError("An observation is unavailable or its eligibility changed")
        pool.append(row)
    return pool


def prepare(root, discover=False):
    root.mkdir(parents=True, exist_ok=False)
    if discover:
        if LOCK.exists():
            raise ValueError("A snapshot exists. Use replay instead of overwriting its cohort.")
        pools = {taxon: candidates(taxon) for taxon in SPECIES}
        order = sorted(pools, key=lambda t: (len({r["observer"] for r in pools[t]}), t))
        selected = select((row for t in order for row in pools[t]), root)
    else:
        locked = json.loads(LOCK.read_bytes())
        selected = select(replay(locked), root, locked)

    rows = []
    for r in selected:
        # 'local' is the v0.2 engine's target-query flag. Both splits are public.
        rows.append({"id": str(r["observation"]), "label": SPECIES[r["taxon"]],
                     "imageId": str(r["photo"]), "group": str(r["observation"]),
                     "split": r["split"], "source": "external" if r["split"] == "support" else "local",
                     "revision": "inat-medium-v1", "path": str(r["photo"]), "sha256": r["sha256"]})
    path = root / "manifest.json"
    path.write_bytes(packed({"format": FORMAT, "kind": "research", "rows": rows}))
    manifest(path)
    (root / "snapshot.json").write_bytes(packed(selected))
    print("iNaturalist Open Data, CC0 observations and photos, accessed", date.today())
    print("Selected", len(selected), "distinct observers. Snapshot SHA-256", digest(packed(selected)))
    if discover:
        for entry in selected:
            print("PUBLIC_CC0", packed(entry).decode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--discover", action="store_true", help="Initial selection before locking")
    args = parser.parse_args()
    prepare(args.directory, args.discover)
