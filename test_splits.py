import unittest

import numpy as np
import pandas as pd

from audio_features import FEATURES
from training import prepare_data, train_and_predict


def track(index, style, **metadata):
    return {**dict.fromkeys(FEATURES, index + 1), "style": style, **metadata}


class FeatureSplits(unittest.TestCase):
    def test_rare_genres_are_present_in_both_partitions(self):
        tracks = pd.DataFrame(
            [track(index, "rare" if index < 2 else "common") for index in range(100)]
        )
        train, test, y_train, y_test, scaler, _ = prepare_data(tracks)
        self.assertEqual(len(train), 80)
        self.assertEqual(len(test), 20)
        self.assertEqual(set(y_train), {0, 1})
        self.assertEqual(set(y_test), {0, 1})
        self.assertEqual(scaler.n_samples_seen_, len(train))
        self.assertFalse(set(map(tuple, train)) & set(map(tuple, test)))
        np.testing.assert_array_equal(test, prepare_data(tracks)[1])

    def test_conflicts_propagate_across_linked_recording_keys(self):
        tracks = pd.DataFrame(
            [
                track(0, "a", videoID_youtube=" sample "),
                track(1, "a", videoID_youtube="sample"),
                track(1, "b", uuid="same-take"),
                track(2, "b", uuid="same-take"),
                track(3, "  "),
                track(4, "a ", videoID_youtube="missing"),
                track(5, "a", videoID_youtube=" MISSING "),
                track(6, "b", uuid=""),
                track(7, "b", uuid=" "),
            ],
            index=[1] * 9,
        )
        original = tracks.copy()
        train, test, _, _, scaler, encoder = prepare_data(tracks)
        self.assertEqual(list(encoder.classes_), ["a", "b"])
        restored = scaler.inverse_transform(np.vstack([train, test]))
        np.testing.assert_allclose(sorted(restored[:, 0]), [5, 6, 7, 8])
        pd.testing.assert_frame_equal(original, tracks)

    def test_only_complete_prediction_rows_are_accepted(self):
        table = pd.DataFrame([track(i, "a" if i < 3 else "b") for i in range(6)])
        invalid = (
            (table.drop(columns=["zcr"]), "zcr"),
            (table.iloc[:0], "at least one"),
            (table.assign(spec_cent=0), "positive centroid"),
            (table.assign(mfcc=np.inf), "finite"),
            (table.assign(spec_bw="invalid"), "finite"),
        )
        for samples, message in invalid:
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                train_and_predict(table, samples, backend="sklearn")
        with self.assertRaisesRegex(ValueError, "style"):
            prepare_data(table.drop(columns="style"))
