"""Train a genre classifier and predict from a table of measured features."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from audio_features import FEATURES, extract_features_from_a_song

ROOT = Path(__file__).resolve().parent
SEED = 42


def run_on_oldtow():
    """Regenerate the sample from a local recording, without zero placeholders."""
    import librosa

    x, sr = librosa.load("Old_Town_Road.mp3")
    result = pd.DataFrame([extract_features_from_a_song(x, sr)])
    result.to_csv("oldtown.csv", index=False, sep=";")
    return result


def prepare_data(table):
    tracks = table.copy()
    tracks[FEATURES] = tracks[FEATURES].apply(pd.to_numeric, errors="coerce")
    valid = np.isfinite(tracks[FEATURES]).all(axis=1) & (tracks["spec_cent"] > 0)
    tracks = tracks.loc[valid & tracks["style"].notna()].copy()
    # Remove ambiguous examples rather than choosing an arbitrary genre.
    for keys in (["videoID_youtube"], FEATURES):
        if not set(keys).issubset(tracks.columns):
            continue
        known = tracks[keys].notna().all(axis=1) & tracks[keys].ne("missing").all(
            axis=1
        )
        labels = tracks.loc[known].groupby(keys)["style"].transform("nunique")
        tracks = tracks.drop(labels[labels > 1].index)
        duplicates = tracks.loc[known.reindex(tracks.index)].duplicated(keys)
        tracks = tracks.drop(duplicates[duplicates].index)

    counts = tracks["style"].value_counts()
    if len(counts) < 2 or counts.min() < 2:
        raise ValueError(
            "Provide at least two genres with two distinct recordings each"
        )
    encoder = LabelEncoder()
    labels = encoder.fit_transform(tracks["style"])
    train, test, y_train, y_test = train_test_split(
        tracks[FEATURES],
        labels,
        test_size=max(len(counts), int(np.ceil(len(labels) * 0.2))),
        stratify=labels,
        random_state=SEED,
    )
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
    samples = scaler.transform(examples[FEATURES].astype(float))
    if not np.isfinite(samples).all():
        raise ValueError("Prediction features must be finite")

    if backend == "keras":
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
        _, accuracy = model.evaluate(test, y_test, verbose=0)
        probabilities = model.predict(samples, verbose=0)
    elif backend == "sklearn":
        from sklearn.linear_model import LogisticRegression

        model = LogisticRegression(max_iter=500, random_state=SEED).fit(train, y_train)
        accuracy = model.score(test, y_test)
        probabilities = model.predict_proba(samples)
    else:
        raise ValueError("Unknown classifier backend")
    predictions = encoder.inverse_transform(probabilities.argmax(axis=1))
    return accuracy, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracks", type=Path, default=ROOT / "data/tracks_list.csv")
    parser.add_argument("--examples", type=Path, default=ROOT / "oldtown.csv")
    parser.add_argument("--backend", choices=["keras", "sklearn"], default="keras")
    args = parser.parse_args()
    accuracy, predictions = train_and_predict(
        pd.read_csv(args.tracks, sep=";"),
        pd.read_csv(args.examples, sep=";"),
        args.backend,
    )
    print(f"Held-out accuracy: {accuracy:.2%}")
    for genre in predictions:
        print(genre)


if __name__ == "__main__":
    main()
