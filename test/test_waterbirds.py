"""Offline public-benchmark checks. No API calls or photo downloads."""
import json
import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch

from benchmark import waterbirds as birds
from benchmark.analysis import learning


def example():
    return {"id": 5, "taxon": {"id": 6930, "name": "Anas platyrhynchos"},
            "user": {"id": 27}, "observed_on": "2025-11-01", "created_at": "2025-11-03T00:00:00",
            "quality_grade": "research", "license_code": "cc0",
            "photos": [{"license_code": "cc-by-nc", "id": 1, "url": "square.jpg"},
                       {"license_code": "cc0", "id": 2, "url": "square.JPG"}]}


class PublicBenchmark(unittest.TestCase):
    def test_require_observation_and_photo_licenses(self):
        row = birds.eligible(example(), 6930)
        self.assertEqual((row["photo"], row["suffix"]), (2, ".JPG"))
        self.assertIsNone(birds.eligible(example(), 6930, 1))
        for key, val in (("license_code", "cc-by"), ("quality_grade", "casual"),
                         ("observed_on", "2024-02-01"), ("created_at", "2024-03-02"),
                         ("captive", True), ("taxon", {"id": 6930, "name": "Another"})):
            self.assertIsNone(birds.eligible({**example(), key: val}, 6930))

    def test_observer_disjoint_and_locked_bytes(self):
        pool = [{"taxon": 6930, "photo": i, "observation": i, "observer": observer}
                for i, observer in enumerate([7, 7, 8, 9])]
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(birds, "N", 1), patch.object(birds, "SPECIES", {6930: "Mallard"}), \
                patch.object(birds, "photo_bytes", side_effect=lambda r: bytes([r["photo"]])), \
                patch.object(birds, "fingerprint", side_effect=lambda b: b):
            rows = birds.select(pool, Path(tmp))
            self.assertEqual([r["photo"] for r in rows], [0, 2])
            self.assertEqual([r["split"] for r in rows], ["support", "query"])
            self.assertNotIn("observer", rows[0])
            with self.assertRaisesRegex(ValueError, "observer"):
                birds.select(pool, Path(tmp), rows)
            rows[0]["sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "changed"):
                birds.select(pool, Path(tmp), rows)

    def test_snapshot_integrity_and_missing_records(self):
        rows = json.loads(birds.LOCK.read_bytes())
        result = json.loads(birds.LOCK.with_name("results.json").read_bytes())
        self.assertEqual(birds.digest(birds.packed(rows)), result["snapshotSha256"])
        self.assertEqual(len(rows), 96)
        for field in ("photo", "observation", "sha256"):
            self.assertEqual(len({r[field] for r in rows}), 96)
        for taxon in birds.SPECIES:
            for split in ("support", "query"):
                self.assertEqual(sum(r["taxon"] == taxon and r["split"] == split for r in rows), 8)
        with patch.object(birds, "request", return_value=b'{"results":[]}') as request:
            with self.assertRaisesRegex(ValueError, "unavailable"):
                birds.replay(rows)
        batches = [call.args[0].split("/")[-1].split(",") for call in request.call_args_list]
        self.assertTrue(all(1 <= len(ids) <= 30 for ids in batches))
        self.assertEqual([int(value) for ids in batches for value in ids],
                         [row["observation"] for row in rows])

    def test_paired_recall_weights_classes_and_draws_separately(self):
        labels = ["A", "A", "B", "B", "B"]
        records = [
            {"draw": d, "shots": k, "head": "h", "condition": "external", "ranks": ranks}
            for d, k, ranks in [(0, 1, [1, 2, 2, 2, 2]), (0, 5, [1, 1, 2, 2, 2]),
                                (1, 1, [1, 1, 2, 2, 2]), (1, 5, [1, 2, 2, 2, 2])]
        ]
        def score(data):
            return learning(data, labels, ["h"], [1, 5], 2)["heads"]["h"]
        stats = score(records[::-1])
        self.assertEqual(stats["curve"]["1"]["mean"], 0.375)
        self.assertEqual(stats["fiveMinusOne"], 0)
        self.assertEqual(stats["pairedSD"], 0.25)
        self.assertEqual(stats["leaveOneQueryOut"], [0, 0])
        self.assertEqual((stats["wins"], stats["ties"], stats["losses"]), (1, 0, 1))
        with self.assertRaises(ValueError):
            score(records[:-1])
        with self.assertRaises(ValueError):
            score(records + records[:1])
