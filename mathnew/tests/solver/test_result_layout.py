"""Saved-run readers and repeated organization preserve numerical data."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from mathnew.scripts.result_layout import artifact_path, organize_run


class ResultLayoutTests(unittest.TestCase):
    def test_saved_controls_history_and_links_survive_organization(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            controls = np.arange(74.).reshape(2, 37)
            np.savez(directory / "curves.npz", final=controls)
            np.savez(directory / "accepted_iterates.npz", parameters=controls[None])
            (directory / "results.json").write_text(json.dumps({
                "seconds": 12.3, "iterations": 7, "value": 4.5,
                "accepted_iterates_file": "accepted_iterates.npz",
            }))
            (directory / "paths_2.png").write_bytes(b"unchanged image")
            (directory / "motion_2.mp4").write_bytes(b"unchanged animation")
            (directory / "REPORT.md").write_text(
                "[Paths](paths_2.png) [Movie](motion_2.mp4)"
            )
            original = (directory / "curves.npz").read_bytes()
            organize_run(directory)
            result = json.loads((directory / "results.json").read_text())
            self.assertEqual((directory / "curves.npz").read_bytes(), original)
            self.assertEqual(result["seconds"], 12.3)
            self.assertEqual(result["iterations"], 7)
            with np.load(directory / result["accepted_iterates_file"]) as history:
                np.testing.assert_array_equal(history["parameters"][0], controls)
            self.assertEqual(artifact_path(directory, "paths_2.png").read_bytes(), b"unchanged image")
            self.assertIn("animations/motion_2.mp4", (directory / "REPORT.md").read_text())
            self.assertEqual(organize_run(directory), {})
            self.assertEqual(artifact_path(directory, result["accepted_iterates_file"]),
                             directory / "history/accepted_iterates.npz")

    def test_legacy_directory_and_conflicting_artifact(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self.assertEqual(artifact_path(directory, "motion_2.mp4"), directory / "motion_2.mp4")
            np.savez(directory / "curves.npz", final=np.zeros((2, 37)))
            (directory / "paths_2.png").write_bytes(b"new")
            (directory / "plots").mkdir()
            (directory / "plots/paths_2.png").write_bytes(b"existing")
            with self.assertRaises(FileExistsError):
                organize_run(directory)
            self.assertEqual((directory / "plots/paths_2.png").read_bytes(), b"existing")


if __name__ == "__main__":
    unittest.main()
