"""Train a genre classifier and predict from a table of measured features."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from audio_features import (
    FEATURES,
    extract_features_from_a_song,
    read_table,
    save_table,
)

ROOT = Path(__file__).resolve().parent
SEED = 42


def run_on_oldtow():
    """Regenerate the sample from a local recording, without zero placeholders."""
    import librosa

    x, sr = librosa.load("Old_Town_Road.mp3")
    result = pd.DataFrame([extract_features_from_a_song(x, sr)])
    save_table(result, "oldtown.csv")
    return result


def _feature_matrix(table, required=FEATURES):
    missing = [key for key in required if key not in table]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    if not table.columns.is_unique:
        raise ValueError("Provide unique column names")
    matrix = table[FEATURES].apply(pd.to_numeric, errors="coerce").astype(float)
    valid = np.isfinite(matrix).all(axis=1) & (matrix["spec_cent"] > 0)
    return matrix, valid


def _distinct_recordings(tracks):
    """Treat linked IDs and identical measurements as one recording."""
    parent = list(range(len(tracks)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    identifiers = {}
    for key in ("videoID_youtube", "uuid"):
        if key in tracks:
            identifiers[key] = (
                tracks[key].astype("string").fillna("").str.strip().tolist()
            )
    seen = {}
    for index, values in enumerate(tracks[FEATURES].itertuples(index=False, name=None)):
        keys = [("features", values)]
        for field, column in identifiers.items():
            value = column[index]
            if value and value.lower() != "missing":
                keys.append((field, value))
        for key in keys:
            previous = seen.setdefault(key, index)
            parent[root(index)] = root(previous)

    groups = pd.Series([root(i) for i in range(len(tracks))], index=tracks.index)
    conflicts = tracks.groupby(groups)["style"].transform("nunique") > 1
    return tracks.loc[~conflicts & ~groups.duplicated()]


def _split_indices(labels, class_count):
    train, test = train_test_split(
        np.arange(len(labels)),
        test_size=max(class_count, int(np.ceil(len(labels) * 0.2))),
        stratify=labels,
        random_state=SEED,
    )
    # Proportional rounding can put both examples of a rare genre in training.
    # Both partitions have room for every genre. Swap a surplus row if needed.
    for target, source in ((test, train), (train, test)):
        counts = np.bincount(labels[target], minlength=class_count)
        for missing in np.flatnonzero(counts == 0):
            donor = counts.argmax()
            give = np.flatnonzero(labels[target] == donor)[0]
            take = np.flatnonzero(labels[source] == missing)[0]
            target[give], source[take] = source[take], target[give]
            counts[donor] -= 1
            counts[missing] += 1
    return train, test


def prepare_data(table):
    tracks = table.reset_index(drop=True).copy()
    features, valid = _feature_matrix(tracks, [*FEATURES, "style"])
    tracks[FEATURES] = features
    tracks["style"] = tracks["style"].astype("string").str.strip()
    tracks = tracks.loc[valid & tracks["style"].notna() & tracks["style"].ne("")]
    tracks = _distinct_recordings(tracks)
    counts = tracks["style"].value_counts()
    if len(counts) < 2 or counts.min() < 2:
        raise ValueError(
            "Provide at least two genres with two distinct recordings each"
        )
    encoder = LabelEncoder()
    labels = encoder.fit_transform(tracks["style"])
    train_rows, test_rows = _split_indices(labels, len(counts))
    train = tracks[FEATURES].iloc[train_rows]
    test = tracks[FEATURES].iloc[test_rows]
    y_train, y_test = labels[train_rows], labels[test_rows]
    scaler = StandardScaler().fit(train)
    return (
        scaler.transform(train),
        scaler.transform(test),
        y_train,
        y_test,
        scaler,
        encoder,
    )


def train_and_predict(table, examples, backend="keras"):
    train, test, y_train, y_test, scaler, encoder = prepare_data(table)
    # The same columns and fitted scaler must be used at inference.
    values, valid = _feature_matrix(examples)
    if values.empty:
        raise ValueError("Provide at least one recording for prediction")
    if not valid.all():
        raise ValueError("Prediction features must be finite with a positive centroid")
    samples = scaler.transform(values)
    if not np.isfinite(samples).all():
        raise ValueError("Prediction features must be finite after scaling")

    if backend == "keras":
        # Keras normally converts these float64 matrices to float32. Finite
        # values outside that range would silently turn into infinities.
        limit = np.finfo(np.float32).max
        if any(
            not np.all(np.abs(matrix) <= limit) for matrix in (train, test, samples)
        ):
            raise ValueError(
                "Scaled features exceed the finite float32 range for Keras"
            )
        from keras import Input, Sequential, layers, utils

        utils.set_random_seed(SEED)
        model = Sequential(
            [
                Input(shape=(train.shape[1],)),
                layers.Dense(256, activation="relu"),
                layers.Dense(128, activation="relu"),
                layers.Dense(64, activation="relu"),
                layers.Dense(len(encoder.classes_), activation="softmax"),
            ]
        )
        model.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        model.fit(train, y_train, epochs=15, batch_size=128)
        loss, accuracy = model.evaluate(test, y_test, verbose=0)
        if not np.isfinite(loss):
            raise ValueError("Keras returned a non-finite evaluation loss")
        probabilities = model.predict(samples, verbose=0)
    elif backend == "sklearn":
        from sklearn.linear_model import LogisticRegression

        model = LogisticRegression(max_iter=500, random_state=SEED).fit(train, y_train)
        accuracy = model.score(test, y_test)
        probabilities = model.predict_proba(samples)
    else:
        raise ValueError("Unknown classifier backend")
    if not np.isfinite(accuracy) or not 0 <= accuracy <= 1:
        raise ValueError("Invalid held-out accuracy")
    # argmax alone returns a class even for a row of NaNs.
    probabilities = np.asarray(probabilities)
    if (
        probabilities.shape != (len(samples), len(encoder.classes_))
        or not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or (probabilities > 1).any()
        or not np.allclose(probabilities.sum(axis=1), 1)
    ):
        raise ValueError("Classifier returned invalid probabilities")
    predictions = encoder.inverse_transform(probabilities.argmax(axis=1))
    return accuracy, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracks", type=Path, default=ROOT / "data/tracks_list.csv")
    parser.add_argument("--examples", type=Path, default=ROOT / "oldtown.csv")
    parser.add_argument("--backend", choices=["keras", "sklearn"], default="keras")
    args = parser.parse_args()
    try:
        accuracy, predictions = train_and_predict(
            read_table(args.tracks),
            read_table(args.examples),
            args.backend,
        )
    except (OSError, ValueError, ImportError) as error:
        parser.error(str(error))
    print(f"Held-out accuracy: {accuracy:.2%}")
    for genre in predictions:
        print(genre)


if __name__ == "__main__":
    main()
