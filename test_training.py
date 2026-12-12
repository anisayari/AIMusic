import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from audio_features import FEATURES, extract_features_from_a_song
from training import ROOT, prepare_data, train_and_predict


class TrainingTest(unittest.TestCase):
    def setUp(self):
        self.tracks = pd.read_csv(ROOT / "data/tracks_list.csv", sep=";")

    def test_split_is_deterministic_without_duplicates(self):
        train, test, _, _, scaler, labels = prepare_data(self.tracks)
        self.assertEqual(len(labels.classes_), 2)
        self.assertEqual(scaler.n_samples_seen_, len(train))
        self.assertTrue(set(map(tuple, train)).isdisjoint(map(tuple, test)))
        np.testing.assert_array_equal(train, prepare_data(self.tracks)[0])

    def test_prediction_uses_training_column_order(self):
        samples = pd.read_csv(ROOT / "oldtown.csv", sep=";")
        _, first = train_and_predict(self.tracks, samples, backend="sklearn")
        _, reordered = train_and_predict(
            self.tracks, samples[FEATURES[::-1]], backend="sklearn"
        )
        np.testing.assert_array_equal(first, reordered)
        self.assertIn(first[0], self.tracks["style"].unique())

    def test_centroid_and_rolloff_are_different_measurements(self):
        librosa = Mock()
        for name in (
            "chroma_stft",
            "mfcc",
            "spectral_centroid",
            "spectral_bandwidth",
            "zero_crossing_rate",
        ):
            getattr(librosa.feature, name).return_value = [1]
        librosa.feature.spectral_rolloff.return_value = [2, 4]
        with patch.dict("sys.modules", librosa=librosa):
            result = extract_features_from_a_song([0, 0], 22050)
        self.assertEqual(result["spec_rolloff"], 3)
        self.assertEqual(result["spec_cent"], 1)
