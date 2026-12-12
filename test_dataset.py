import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from audio_features import read_table, save_table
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
    def test_same_output_resumes_without_rereading_or_discarding_tracks(self, measure):
        source = self.table[["style", "uuid"]]
        source.to_csv(self.file, sep=";", index=False)
        original = self.file.read_bytes()
        destination = self.root / "separate.csv"
        measure.return_value = self.measured
        self.assertEqual(update_dataset(self.file, self.audio, output=destination), 1)
        saved = destination.read_bytes()
        with patch("construct_dataset.save_table") as save:
            self.assertEqual(
                update_dataset(self.file, self.audio, output=destination), 0
            )
            self.recording.unlink()
            self.assertEqual(
                update_dataset(self.file, self.audio, output=destination), 0
            )
            save.assert_not_called()
        self.assertEqual(destination.read_bytes(), saved)
        self.assertEqual(self.file.read_bytes(), original)
        measure.assert_called_once_with(self.recording)

    @patch("construct_dataset.measure_recording")
    def test_keyboard_interrupt_saves_whole_rows_and_retries_only_the_rest(
        self, measure
    ):
        destination = self.root / "progress.csv"
        original = self.file.read_bytes()
        second = self.audio / "folk/0006.mp3"
        second.touch()
        measure.side_effect = [self.measured, KeyboardInterrupt(), self.measured]
        with self.assertRaises(KeyboardInterrupt):
            update_dataset(self.file, self.audio, output=destination)
        partial = pd.read_csv(destination, sep=";", dtype=str)
        self.assertEqual(list(partial.spec_rolloff), ["460", "0"])
        self.assertEqual(update_dataset(self.file, self.audio, output=destination), 1)
        complete = pd.read_csv(destination, sep=";", dtype=str)
        self.assertEqual(list(complete.spec_rolloff), ["460", "460"])
        self.assertEqual(self.file.read_bytes(), original)
        self.assertEqual(
            [call.args[0] for call in measure.call_args_list],
            [self.recording, second, second],
        )

    @patch("construct_dataset.measure_recording")
    def test_different_output_metadata_is_never_overwritten(self, measure):
        destination = self.root / "other.csv"
        self.table.iloc[::-1].to_csv(destination, sep=";", index=False)
        original = destination.read_bytes()
        with self.assertRaisesRegex(ValueError, "different track metadata"):
            update_dataset(self.file, self.audio, output=destination)
        self.assertEqual(destination.read_bytes(), original)
        measure.assert_not_called()

    @patch("construct_dataset.measure_recording")
    def test_complete_source_wins_and_cache_fills_only_missing_rows(self, measure):
        destination = self.root / "prior.csv"
        previous = self.table.assign(spec_cent=225, spec_rolloff=300)
        previous.to_csv(destination, sep=";", index=False)
        self.table.loc[0, ["spec_cent", "spec_rolloff"]] = [440, "460"]
        self.table.to_csv(self.file, sep=";", index=False)
        self.assertEqual(update_dataset(self.file, self.audio, output=destination), 0)
        restored = read_table(destination)
        self.assertEqual(restored.spec_cent.tolist(), ["440", "225"])
        self.assertEqual(restored.spec_rolloff.tolist(), ["460", "300"])
        measure.assert_not_called()

    @patch("construct_dataset.measure_recording")
    def test_interrupted_and_uninterrupted_exports_are_identical(self, measure):
        self.table[["style", "uuid"]].to_csv(self.file, sep=";", index=False)
        (self.audio / "folk/0006.mp3").touch()
        destination = self.root / "complete.csv"
        features = self.measured | {"mfcc": np.float32(0.103532612)}
        measure.return_value = features
        update_dataset(self.file, self.audio, output=destination)
        measure.side_effect = [features, KeyboardInterrupt(), features]
        with self.assertRaises(KeyboardInterrupt):
            update_dataset(self.file, self.audio)
        self.assertEqual(update_dataset(self.file, self.audio), 1)
        self.assertEqual(self.file.read_bytes(), destination.read_bytes())
        self.assertEqual(
            float(read_table(self.file).mfcc.iloc[1]), float(features["mfcc"])
        )

    @patch("construct_dataset.measure_recording")
    def test_interrupt_before_first_result_does_not_create_output(self, measure):
        destination = self.root / "empty.csv"
        measure.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            update_dataset(self.file, self.audio, output=destination)
        self.assertFalse(destination.exists())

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

    def test_strict_csv_preserves_literal_ids_and_quoted_fields(self):
        self.file.write_text(
            'style;uuid;metadata\r\nNA;0005;"text;line\r\ntwo"\r\n',
            encoding="utf-8-sig",
            newline="",
        )
        table = read_table(self.file)
        self.assertEqual(list(table.iloc[0]), ["NA", "0005", "text;line\r\ntwo"])

    def test_malformed_csv_is_not_shifted_or_replaced(self):
        for invalid in (
            "style;uuid\nfolk;0005;extra\n",
            "style;uuid\nfolk\n",
            'style;uuid\nfolk;"0005\n',
            "style;uuid;uuid\nfolk;0005;0006\n",
        ):
            self.file.write_bytes(invalid.encode())
            with self.subTest(csv=invalid), self.assertRaises(ValueError):
                update_dataset(self.file, self.audio)
            self.assertEqual(self.file.read_bytes(), invalid.encode())
