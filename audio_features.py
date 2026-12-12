"""Shared feature definitions for collection and prediction."""

import csv
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

# Historical CSVs mix real rolloff and copies of the centroid. Do not feed
# this inconsistent column to a model trained on the shipped data.
FEATURES = ["chroma_stft", "mfcc", "spec_cent", "spec_bw", "zcr"]


def read_table(path):
    """Keep literal IDs and reject shifted fields before measuring or training."""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, delimiter=";", strict=True)
        try:
            header = next((row for row in reader if row), None)
            if not header or len(header) != len(set(header)):
                raise ValueError("Provide a CSV header with unique column names")
            rows = []
            for row in reader:
                if not row:
                    continue
                if len(row) != len(header):
                    raise ValueError(
                        f"Unexpected field count on line {reader.line_num}"
                    )
                rows.append(row)
        except csv.Error as error:
            raise ValueError(f"Invalid CSV on line {reader.line_num}") from error
    return pd.DataFrame(rows, columns=header, dtype=object)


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
