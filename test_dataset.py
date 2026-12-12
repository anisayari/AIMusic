import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from audio_features import save_table
from construct_dataset import MEASUREMENTS, recording_path, update_dataset


class DatasetUpdates(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.file = self.root / "example.csv"
        self.audio = self.root / "audio"
        self.audio.joinpath("folk").mkdir(parents=True)
        self.recording = self.audio / "folk/0005.mp3"
        self.recording.touch()
        features = dict.fromkeys(MEASUREMENTS, 1)
        self.measured = features | {"spec_cent": 440, "spec_rolloff": 460}
        self.table = pd.DataFrame(
            [
                features | {"style": "folk", "uuid": "0005", "spec_rolloff": ""},
                features | {"style": "folk", "uuid": "0006", "spec_rolloff": "0"},
            ]
        )
        self.table.to_csv(self.file, sep=";", index=False)

    @patch("construct_dataset.measure_recording")
    def test_remeasure_incomplete_rows_and_keep_valid_rows_after_resume(self, measure):
        measure.return_value = self.measured
        source = self.file.read_bytes()
        destination = self.root / "export" / "updated.csv"
        count = update_dataset(self.file, self.audio, output=destination)
        self.assertEqual(count, 1)
        self.assertEqual(self.file.read_bytes(), source)
        rows = pd.read_csv(destination, sep=";", dtype=str)
        self.assertEqual(list(rows.uuid), ["0005", "0006"])
        self.assertEqual(list(rows.spec_rolloff), ["460", "0"])
        original = destination.read_bytes()
        self.assertEqual(update_dataset(destination, self.audio), 0)
        self.assertEqual(destination.read_bytes(), original)
        measure.assert_called_once_with(self.recording)

    @patch("construct_dataset.measure_recording")
    def test_rejected_measurements_do_not_edit_the_file(self, measure):
        before = self.file.read_bytes()
        for result in (None, {}, self.measured | {"mfcc": float("nan")}):
            measure.return_value = result
            with patch("construct_dataset.save_table") as save:
                self.assertEqual(update_dataset(self.file, self.audio), 0)
                save.assert_not_called()
            self.assertEqual(self.file.read_bytes(), before)

    def test_interrupted_replacement_preserves_old_table_and_cleans_temp(self):
        previous = self.file.read_bytes()
        contents = set(self.root.iterdir())
        with (
            patch("audio_features.os.replace", side_effect=OSError("disk unavailable")),
            self.assertRaises(OSError),
        ):
            save_table(self.table.iloc[:1], self.file)
        self.assertEqual(self.file.read_bytes(), previous)
        self.assertEqual(set(self.root.iterdir()), contents)

    def test_invalid_folders_are_skipped(self):
        for style in (None, " ", "..", "../different"):
            self.assertIsNone(recording_path({"style": style, "uuid": "1"}, self.audio))
