"""Execute the fixed public pilot against a verified manifest."""
import argparse
import json
from pathlib import Path
import subprocess

from bioclip.features import extract, digest, manifest, packed
from .analysis import learning
from .waterbirds import N, SPECIES, LOCK


def run(root, checkpoint, discover=False):
    path = root / "manifest.json"
    doc, manifest_digest = manifest(path)
    snapshot = json.loads((root / "snapshot.json").read_bytes())
    if not discover and snapshot != json.loads(LOCK.read_bytes()):
        raise ValueError("Use the frozen waterbirds-v1 cohort")
    if discover and LOCK.exists():
        raise ValueError("A frozen panel already exists")
    if len(snapshot) != len(SPECIES) * 2 * N or len(doc["rows"]) != len(snapshot):
        raise ValueError("Unexpected size")
    for row, source in zip(doc["rows"], snapshot, strict=True):
        if (row["id"] != str(source["observation"]) or row["sha256"] != source["sha256"]
                or row["group"] != row["id"] or row["imageId"] != str(source["photo"])
                or row["label"] != SPECIES[source["taxon"]] or row["split"] != source["split"]
                or (row["split"] == "support" and row["source"] != "external")):
            raise ValueError("Manifest does not match the public cohort")
    features, out = root / "vectors.json", root / "results"
    stats = extract(path, checkpoint, root / "cache", features)
    print("Extraction", json.dumps(stats), flush=True)
    subprocess.run([
        "node", "src/evaluate.mjs", "--features", str(features), "--sha256", stats["sha256"],
        "--out", str(out), "--seed", "42", "--draws", "50",
    ], check=True)
    summary = json.loads((out / "summary.json").read_bytes())
    raw = (out / "draws.jsonl").read_bytes()
    if summary["manifestSha256"] != manifest_digest or digest(raw) != summary["drawsSha256"]:
        raise ValueError("Evaluation inputs or predictions changed")
    records = [json.loads(line) for line in raw.splitlines()]
    by_id = {r["id"]: r["label"] for r in doc["rows"] if r["split"] == "query"}
    if sorted(by_id) != summary["queryIds"] or summary["comparisons"]:
        raise ValueError("Unexpected query panel or local substitution")
    labels = [by_id[k] for k in summary["queryIds"]]
    result = learning(records, labels, ["cl2n", "cosine", "linear"], [1, 2, 3, 5], 50)
    for row in summary["curve"]:
        entry = result["heads"][row["head"]]["curve"][str(row["shots"])]
        if abs(entry["mean"] - row["macroRecall"]) > 1e-10:
            raise ValueError("Recomputed recall differs from the Node evaluator")
        entry.update(top3=row["top3"], distinctSupports=row["distinctSupports"])
    result.update(snapshotSha256=digest(packed(snapshot)), seed=42, primary="cl2n",
                  modelRevision=summary["encoder"]["revision"], sourceSha256=summary["sourceSha256"],
                  encoderVersions=summary["encoder"]["versions"], runtime=summary["runtime"])
    (out / "learning.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print("PUBLIC_LEARNING", packed(result).decode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--discover", action="store_true")
    args = parser.parse_args()
    run(args.directory, args.checkpoint, args.discover)
