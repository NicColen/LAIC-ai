"""End-to-end test with the real frozen model and generated geometric images."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from .__main__ import demo
from .features import extract


def smoke(checkpoint, root):
    manifest = demo(root / "images")
    cache = root / "cache"
    cold = extract(manifest, checkpoint, cache, root / "cold.json")
    warm = extract(manifest, checkpoint, cache, root / "warm.json")
    print("Cold extraction", json.dumps(cold), flush=True)
    print("Warm extraction", json.dumps(warm), flush=True)
    if (cold["encoded"], cold["hits"], warm["encoded"], warm["hits"]) != (34, 0, 0, 34):
        raise RuntimeError("Unexpected cache counts")
    if cold["sha256"] != warm["sha256"]:
        raise RuntimeError("Cache replay changed the feature bundle")
    bundle = json.loads((root / "cold.json").read_bytes())
    if len({tuple(row["vector"]) for row in bundle["rows"]}) < 4:
        raise RuntimeError("Embeddings collapsed")
    for name in ("cold", "warm"):
        subprocess.run([
            "node", "src/evaluate.mjs", "--features", str(root / (name + ".json")),
            "--sha256", cold["sha256"], "--out", str(root / name), "--draws", "2",
        ], check=True)
    for file in ("summary.json", "draws.jsonl"):
        if (root / "cold" / file).read_bytes() != (root / "warm" / file).read_bytes():
            raise RuntimeError("Classifier replay mismatch")
    report = json.loads((root / "cold" / "summary.json").read_bytes())
    if (len(report["curve"]), len(report["comparisons"]), len(report["queryIds"])) != (12, 6, 8):
        raise RuntimeError("Incomplete evaluation")
    print("Verified real BioCLIP 2 extraction, 34 cache hits and identical few-shot replay.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    with tempfile.TemporaryDirectory() as directory:
        smoke(parser.parse_args().checkpoint, Path(directory))
