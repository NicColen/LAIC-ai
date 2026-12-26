"""Offline cache and leakage checks. The fake encoder exercises no neural weights."""
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from bioclip import encoder
from bioclip.__main__ import demo
from bioclip.features import check_vector, digest, extract, manifest


class FeatureTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = demo(self.root / "images")
        self.doc = json.loads(self.path.read_bytes())
        self.rows = self.doc["rows"]
        self.cache = self.root / "cache"
        self.weights = self.root / "dummy.safetensors"
        self.weights.write_bytes(b"invalid")

    def save(self):
        self.path.write_text(json.dumps(self.doc))

    def run_fake(self, name, batch=4):
        self.save()
        with patch.object(encoder, "verify") as verify, \
                patch.object(encoder, "version", return_value="stub"), \
                patch.object(encoder, "FrozenEncoder") as factory:
            factory.return_value.side_effect = lambda images: [[1.] + [0.] * 767 for _ in images]
            result = extract(self.path, self.weights, self.cache, self.root / name, batch)
            verify.assert_called_once_with(self.weights)
            self.assertEqual(factory.call_count, int(result["encoded"] > 0))
            return result

    def test_untrusted_weights_even_on_cache_hit(self):
        self.run_fake("one")
        with self.assertRaisesRegex(ValueError, "safetensors"):
            extract(self.path, self.weights, self.cache, self.root / "two")
        with patch.object(encoder, "SIZE", self.weights.stat().st_size):
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                encoder.verify(self.weights)

    def test_warm_cache_and_label_correction(self):
        a = self.run_fake("one")
        b = self.run_fake("two")
        self.assertEqual((a["encoded"], b["hits"], b["encoded"]), (34, 34, 0))
        self.assertEqual(a["sha256"], b["sha256"])
        self.rows[-1]["label"] = "A"
        c = self.run_fake("three")
        self.assertEqual(c["hits"], 34)
        self.assertNotEqual(c["sha256"], b["sha256"])
        record = json.loads((self.root / "three").read_bytes())["rows"][-1]
        self.assertEqual(record["label"], "A")
        self.assertNotIn("path", record)

    def test_revision_bytes_recipe_and_batch_invalidate_cache(self):
        self.run_fake("one")
        self.rows[0]["revision"] = "2"
        self.assertEqual(self.run_fake("two")["encoded"], 1)
        path = self.path.parent / self.rows[0]["path"]
        Image.new("RGB", (80, 70), "red").save(path)
        with self.assertRaisesRegex(ValueError, "content changed"):
            self.run_fake("stale")
        self.rows[0]["sha256"] = digest(path.read_bytes())
        self.assertEqual(self.run_fake("three")["encoded"], 1)
        self.assertEqual(self.run_fake("four", batch=2)["encoded"], 34)
        with patch.object(encoder, "REVISION", "different"):
            self.assertEqual(self.run_fake("five")["encoded"], 34)

    def test_tampered_cache_and_existing_outputs_fail(self):
        self.run_fake("one")
        with self.assertRaises(FileExistsError):
            self.run_fake("one")
        item = next(self.cache.glob("*.json"))
        data = json.loads(item.read_bytes())
        data["vector"].reverse()  # Still a valid unit vector, but no longer the saved one.
        item.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "integrity"):
            self.run_fake("two")
        self.assertFalse((self.root / "two").exists())

    def test_reject_test_before_opening_any_crop(self):
        self.rows[-1]["split"] = "test"
        self.save()
        with patch("bioclip.features.crop") as crop, self.assertRaisesRegex(ValueError, "test"):
            extract(self.path, self.weights, self.cache, self.root / "out")
        crop.assert_not_called()
        self.assertFalse(self.cache.exists())

    def test_manifest_guards(self):
        for key, val in (("imageId", self.rows[0]["imageId"]), ("group", self.rows[0]["group"]),
                         ("id", self.rows[0]["id"]), ("sha256", self.rows[0]["sha256"]),
                         ("path", "../crop.png"), ("label", "novel"), ("source", "external")):
            with self.subTest(key=key):
                old = self.rows[-1][key]
                self.rows[-1][key] = val
                self.save()
                with self.assertRaises(ValueError):
                    manifest(self.path)
                self.rows[-1][key] = old
        for row in self.rows[:3]:
            row["group"] = "burst"
        self.save()
        with self.assertRaisesRegex(ValueError, "five external"):
            manifest(self.path)

    def test_duplicate_pixels_reencoded(self):
        path = self.path.parent / self.rows[-1]["path"]
        with Image.open(self.path.parent / self.rows[0]["path"]) as image:
            image.save(path, compress_level=0)
        self.rows[-1]["sha256"] = digest(path.read_bytes())
        with self.assertRaisesRegex(ValueError, "decoded"):
            self.run_fake("duplicate")

    def test_invalid_vectors(self):
        for vector in ([0.] * 768, [1.], [math.nan] * 768, [True] + [0.] * 767):
            with self.assertRaises(ValueError):
                check_vector(vector)
