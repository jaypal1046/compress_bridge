"""Offline checks for official-split corpus selection and metadata."""
import json
import tempfile
import unittest
from pathlib import Path

from fetch_tinystories import write_splits


class CorpusTest(unittest.TestCase):
    def test_no_overlap_and_manifest(self):
        train = [{"text": "A\n shared story"}, {"text": "Train one"}, {"text": "Train   one"}, {"text": "Train two"}]
        val = [{"text": "A shared story"}, {"text": "Validation one"}]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            write_splits(train, val, output, 2, 2, "test-revision")
            self.assertEqual((output / "train.txt").read_text().splitlines(), ["Train one", "Train two"])
            self.assertEqual((output / "validation.txt").read_text().splitlines(), ["A shared story", "Validation one"])
            self.assertEqual(json.loads((output / "dataset_manifest.json").read_text())["revision"], "test-revision")


if __name__ == "__main__":
    unittest.main()
