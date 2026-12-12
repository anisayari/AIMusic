"""Shared feature definitions for collection and prediction."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

# Historical CSVs mix real rolloff and copies of the centroid. Do not feed
# this inconsistent column to a model trained on the shipped data.
FEATURES = ["chroma_stft", "mfcc", "spec_cent", "spec_bw", "zcr"]


def extract_features_from_a_song(x, sr, name_of_song=None):
    import librosa

    return {
        "chroma_stft": np.mean(librosa.feature.chroma_stft(y=x, sr=sr)),
        "mfcc": np.mean(librosa.feature.mfcc(y=x, sr=sr)),
        "spec_cent": np.mean(librosa.feature.spectral_centroid(y=x, sr=sr)),
        "spec_bw": np.mean(librosa.feature.spectral_bandwidth(y=x, sr=sr)),
        "zcr": np.mean(librosa.feature.zero_crossing_rate(y=x)),
        "spec_rolloff": np.mean(librosa.feature.spectral_rolloff(y=x, sr=sr)),
    }


def save_table(table, output_file):
    """Replace the previous CSV only after all rows have reached disk."""
    output = Path(output_file)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(
            "w", encoding="utf-8", newline="", dir=output.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            table.to_csv(stream, sep=";", index=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
