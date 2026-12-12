import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from audio_features import FEATURES, extract_features_from_a_song
from training import prepare_data, train_and_predict


class TrainingTest(unittest.TestCase):
    def setUp(self):
        # Tests stay independent of the location and contents of local recordings.
        self.tracks = pd.DataFrame(
            [
                {
                    "style": "high" if index >= 10 else "low",
                    "uuid": f"{index:04d}",
                    **{
                        name: index + column + 1 for column, name in enumerate(FEATURES)
                    },
                }
                for index in range(20)
            ]
        )
        self.samples = self.tracks.iloc[[1, 18]][FEATURES]
        self.tracks = pd.concat([self.tracks, self.tracks.iloc[[0]]], ignore_index=True)

    def test_split_is_deterministic_without_duplicates(self):
        train, test, _, _, scaler, labels = prepare_data(self.tracks)
        self.assertEqual(len(train) + len(test), 20)
        self.assertEqual(len(labels.classes_), 2)
        self.assertEqual(scaler.n_samples_seen_, len(train))
        self.assertTrue(set(map(tuple, train)).isdisjoint(map(tuple, test)))
        np.testing.assert_array_equal(train, prepare_data(self.tracks)[0])

    def test_prediction_uses_training_column_order(self):
        samples = self.samples
        _, first = train_and_predict(self.tracks, samples, backend="sklearn")
        _, reordered = train_and_predict(
            self.tracks, samples[FEATURES[::-1]], backend="sklearn"
        )
        np.testing.assert_array_equal(first, reordered)
        self.assertIn(first[0], self.tracks["style"].unique())

    def test_float32_overflow_rejected_before_training(self):
        samples = self.samples.assign(spec_cent=1e140)
        with self.assertRaisesRegex(ValueError, "float32"):
            train_and_predict(self.tracks, samples)

    def test_invalid_predictions_do_not_become_a_genre(self):
        keras = Mock()
        model = keras.Sequential.return_value
        model.evaluate.return_value = (0.25, 0.75)
        with patch.dict("sys.modules", keras=keras):
            for probabilities in (
                [[np.nan, np.nan], [0, 1]],
                [[0, 1]],
                [[-1, 2], [0, 1]],
                [[0, 0], [1, 0]],
            ):
                model.predict.return_value = np.array(probabilities)
                with self.assertRaisesRegex(ValueError, "invalid probabilities"):
                    train_and_predict(self.tracks, self.samples)
            model.evaluate.return_value = (np.nan, 0.7)
            with self.assertRaisesRegex(ValueError, "non-finite"):
                train_and_predict(self.tracks, self.samples)

    @unittest.skipUnless(
        find_spec("tensorflow") and find_spec("keras"),
        "Optional Keras / TensorFlow backend",
    )
    def test_keras_with_synthetic_measurements(self):
        with redirect_stdout(StringIO()):
            score, predictions = train_and_predict(
                self.tracks, self.samples[FEATURES[::-1]], backend="keras"
            )
        self.assertTrue(0 <= score <= 1)
        self.assertEqual(len(predictions), 2)
        self.assertTrue(set(predictions).issubset({"low", "high"}))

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
