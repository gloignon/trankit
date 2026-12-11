# Added for this fork of Trankit (https://github.com/nlp-uoregon/trankit), Apache License 2.0.
import hashlib
import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path


class TestModelFetch(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        os.environ["TRANKIT_MODEL_HOME"] = str(self.tmp / "home")
        os.environ["TRANKIT_MODEL_REGISTRY"] = str(self.tmp / "reg.json")
        import importlib
        from trankit.service import models
        self.models = importlib.reload(models)

    def _registry(self, zip_path, sha):
        (self.tmp / "reg.json").write_text(json.dumps({"m": {
            "version": "1", "url": zip_path.as_uri(), "sha256": sha, "embedding": "e", "category": "c"}}))

    def _zip(self, member):
        z = self.tmp / "m.zip"
        with zipfile.ZipFile(z, "w") as f:
            f.writestr(member, "x")
        return z, hashlib.sha256(z.read_bytes()).hexdigest()

    def test_fetch_ok(self):
        z, sha = self._zip("e/c/file")
        self._registry(z, sha)
        d = self.models.fetch("m")
        self.assertTrue((d / "e" / "c" / "file").exists())
        self.assertEqual(self.models.fetch("m"), d)  # cached

    def test_bad_checksum_refused(self):
        z, _ = self._zip("e/c/file")
        self._registry(z, "0" * 64)
        with self.assertRaises(SystemExit):
            self.models.fetch("m")

    def test_unreleased_refused(self):
        z, _ = self._zip("e/c/file")
        self._registry(z, None)
        with self.assertRaises(SystemExit):
            self.models.fetch("m")

    def test_zip_slip_refused(self):
        z, sha = self._zip("../evil")
        self._registry(z, sha)
        with self.assertRaises(RuntimeError):
            self.models.fetch("m")


if __name__ == "__main__":
    unittest.main()
