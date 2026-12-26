"""Validate a pre-cropped cohort, then cache only label-free unit vectors."""
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import tempfile
from time import perf_counter

from PIL import Image, ImageOps

from . import encoder

FIELDS = {"id", "label", "group", "split", "source", "imageId", "revision", "path", "sha256"}
FORMAT = "laic-ai/crops-v1"
BUNDLE = "laic-ai/features-v1"


def packed(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def digest(data):
    return sha256(data).hexdigest()


def manifest(path):
    raw = path.read_bytes()
    doc = json.loads(raw)
    if set(doc) != {"format", "kind", "rows"} or doc["format"] != FORMAT:
        raise ValueError("Invalid crops manifest")
    if doc["kind"] not in ("synthetic", "research") or not isinstance(doc["rows"], list):
        raise ValueError("Invalid input kind or rows")
    groups, originals, ids, hashes = {}, {}, set(), set()
    external = defaultdict(set)
    queries = 0
    for row in doc["rows"]:
        if not isinstance(row, dict) or set(row) != FIELDS or any(
            not isinstance(x, str) or not x.strip() or x != x.strip() for x in row.values()
        ):
            raise ValueError("Invalid crop row")
        split, source, group = row["split"], row["source"], row["group"]
        if (split, source) not in {("support", "external"), ("support", "local"), ("query", "local")}:
            raise ValueError("Invalid split or source. Protected test data are forbidden.")
        if groups.setdefault(group, (split, source)) != (split, source):
            raise ValueError("Shared group across partitions")
        if originals.setdefault(row["imageId"], group) != group:
            raise ValueError("Original image assigned to multiple groups")
        if row["id"] in ids or row["sha256"] in hashes:
            raise ValueError("Duplicate ID or crop bytes")
        if not re.fullmatch("[0-9a-f]{64}", row["sha256"]):
            raise ValueError("Invalid crop digest")
        if Path(row["path"]).is_absolute() or ".." in Path(row["path"]).parts:
            raise ValueError("Use paths relative to the manifest directory")
        ids.add(row["id"])
        hashes.add(row["sha256"])
        candidates = external[row["label"]]
        if source == "external":
            candidates.add(group)
        queries += split == "query"
    if not queries or len(external) < 2 or any(len(g) < 5 for g in external.values()):
        raise ValueError("Need queries and at least two labels with five external groups each")
    return doc, digest(raw)


def crop(root, row):
    path = (root / row["path"]).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Crop outside the manifest directory")
    data = path.read_bytes()
    if digest(data) != row["sha256"]:
        raise ValueError("Crop content changed")
    with Image.open(BytesIO(data), formats=["PNG", "JPEG"]) as image:
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError("Expected a single still image")
        return ImageOps.exif_transpose(image).convert("RGB")


def check_vector(v):
    if (not isinstance(v, list) or len(v) != encoder.DIM
            or any(type(x) not in (float, int) or not math.isfinite(x) for x in v)
            or abs(math.fsum(x * x for x in v) - 1.0) > 1e-5):
        raise ValueError("Invalid 768-dimensional unit vector")


def cache_key(row, recipe_digest):
    # Labels, groups and splits always come from the current validated manifest.
    return digest(packed([recipe_digest, row["sha256"], row["revision"]]))


def read_cache(path, key):
    entry = json.loads(path.read_bytes())
    vector = entry["vector"]
    check_vector(vector)
    if entry["key"] != key or entry["digest"] != digest(packed([key, vector])):
        raise ValueError("Cache integrity check failed")
    return vector


def publish(path, payload):
    # A partial file must never look like a completed feature bundle or cache hit.
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp) / "pending"
        with pending.open("xb") as f:
            f.write(payload)
        pending.chmod(0o600)
        os.link(pending, path)


def extract(path, checkpoint, cache, out, batch_size=4):
    started = perf_counter()
    if type(batch_size) is not int or not 1 <= batch_size <= 128:
        raise ValueError("Use a batch size between 1 and 128")
    if out.exists():
        raise FileExistsError("Choose a new output file")
    doc, manifest_digest = manifest(path)
    rows = doc["rows"]
    root = path.parent.resolve()
    # Preflight the entire cohort before creating the model or writing any cache.
    pixels = set()
    for row in rows:
        image = crop(root, row)
        fingerprint = digest(packed(image.size) + image.tobytes())
        if fingerprint in pixels:
            raise ValueError("Duplicate decoded crop")
        pixels.add(fingerprint)

    encoder.verify(checkpoint)
    recipe = encoder.recipe(batch_size)
    recipe["loader"] = digest(Path(__file__).read_bytes())
    recipe_digest = digest(packed(recipe))
    keys = [cache_key(row, recipe_digest) for row in rows]
    paths = [cache / (key + ".json") for key in keys]
    vectors = [None] * len(rows)
    misses = []
    for i, entry in enumerate(paths):
        if entry.exists():
            vectors[i] = read_cache(entry, keys[i])
        else:
            misses.append(i)

    before_model = perf_counter()
    model = encoder.FrozenEncoder(checkpoint) if misses else None
    before_encode = perf_counter()
    for pos in range(0, len(misses), batch_size):
        indices = misses[pos:pos + batch_size]
        batch = model([crop(root, rows[i]) for i in indices])
        for i, vector in zip(indices, batch, strict=True):
            check_vector(vector)
            entry = {"key": keys[i], "vector": vector, "digest": digest(packed([keys[i], vector]))}
            try:
                publish(paths[i], packed(entry))
            except FileExistsError:
                # Another process completed this entry first.
                vector = read_cache(paths[i], keys[i])
            vectors[i] = vector

    output = [{**{k: v for k, v in row.items() if k != "path"}, "vector": vector}
              for row, vector in zip(rows, vectors, strict=True)]
    blob = packed({"format": BUNDLE, "kind": doc["kind"], "manifestSha256": manifest_digest,
                   "encoder": recipe, "rows": output})
    publish(out, blob)
    return {"sha256": digest(blob), "hits": len(rows) - len(misses), "encoded": len(misses),
            "preflightSeconds": before_model - started, "modelLoadSeconds": before_encode - before_model,
            "encodeAndWriteSeconds": perf_counter() - before_encode}
