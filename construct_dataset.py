"""Prepare the local tracks table. Importing this module never starts collection."""

import argparse
import csv
import math
import os
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from audio_features import (
    FEATURES,
    extract_features_from_a_song,
    read_table,
    save_table,
)


def normalize(x, axis=0):
    from sklearn.preprocessing import minmax_scale

    return minmax_scale(x, axis=axis)


def create_waveform_image(x, sr, uuid):
    import librosa.display
    import matplotlib.pyplot as plt

    Path("data/images/waveform").mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(14, 5))
    librosa.display.waveshow(x, sr=sr)
    plt.savefig(f"data/images/waveform/waveform_{uuid}.png")
    plt.close()


def create_spectrogram_image(x, sr, uuid):
    import librosa.display
    import matplotlib.pyplot as plt

    Path("data/images/spectogram").mkdir(parents=True, exist_ok=True)
    X = librosa.stft(x)
    Xdb = librosa.amplitude_to_db(abs(X))
    plt.figure(figsize=(14, 5))
    librosa.display.specshow(Xdb, sr=sr, x_axis="time", y_axis="hz")
    plt.colorbar()
    plt.savefig(f"data/images/spectogram/spectrogram_{uuid}.png")
    plt.close()


MEASUREMENTS = [*FEATURES, "spec_rolloff"]


def recording_path(row, music_dir):
    parts = []
    for field in ("style", "uuid"):
        raw = row[field]
        if pd.isna(raw):
            return None
        value = str(raw).strip()
        if not value or value in {".", ".."} or "/" in value or "\\" in value:
            return None
        parts.append(value)
    root = Path(music_dir)
    recording = root / parts[0] / f"{parts[1]}.mp3"
    return recording if recording.resolve().is_relative_to(root.resolve()) else None


def valid_measurements(row):
    try:
        values = {key: float(row[key]) for key in MEASUREMENTS}
    except (KeyError, ValueError, TypeError, OverflowError):
        return False
    return (
        all(math.isfinite(value) for value in values.values())
        and values["spec_cent"] > 0
        and values["spec_rolloff"] > 0
    )


def measure_recording(audio_path):
    import librosa
    from audioread.exceptions import DecodeError
    from librosa.util.exceptions import ParameterError

    try:
        x, sr = librosa.load(audio_path)
        return extract_features_from_a_song(x, sr)
    except (OSError, ValueError, OverflowError, DecodeError, ParameterError) as error:
        detail = str(error) or type(error).__name__
        print(f"Cannot analyse {audio_path.name}: {detail}")
        return None


def reusable_measurements(row):
    return valid_measurements(row) and float(row["spec_cent"]) != float(
        row["spec_rolloff"]
    )


def get_data_from_sound(row, music_dir="data/music"):
    if reusable_measurements(row):
        return row
    audio_path = recording_path(row, music_dir)
    if audio_path is None or not audio_path.is_file():
        return row
    features = measure_recording(audio_path)
    if features is None or not valid_measurements(features):
        return row
    updated = row.copy()
    for name in MEASUREMENTS:
        updated[name] = features[name]
    return updated


def get_youtube_music(row, music_dir="data/music"):
    import youtube_dl

    recording = recording_path(row, music_dir)
    if recording is None:
        return
    path = str(recording)
    exists = os.path.isfile(path)
    if exists:
        print("Already exist {}".format(row["uuid"]))
        return
    if row["videoID_youtube"] != "missing":
        try:
            videoID = row["videoID_youtube"]
            ydl_opts = {
                "outtmpl": path,
                "format": "bestaudio/best",
                "postprocessors": [
                    {"key": "FFmpegExtractAudio", "preferredcodec": "mp3"}
                ],
            }
            with youtube_dl.YoutubeDL(ydl_opts) as ydl:
                ydl.download([f"https://www.youtube.com/watch?v={videoID}"])
        except youtube_dl.utils.DownloadError:
            print("Cannot find Youtube Video for {}".format(str(row["uuid"])))


def build_dataset_by_tag(tag_list, output_file, df=None, df_passed=False):
    import pylast

    network = pylast.LastFMNetwork(
        api_key=os.environ["LASTFM_API_KEY"],
        api_secret=os.environ["LASTFM_API_SECRET"],
        username=os.environ["LASTFM_USERNAME"],
    )
    if not df_passed:
        df = pd.DataFrame(columns=["artist", "title_music"])
    existing = set(zip(df["artist"].astype(str), df["title_music"].astype(str)))
    rows = []
    for style in tag_list:
        for track in network.get_tag(style).get_top_tracks(limit=1000):
            artist = track.item.get_artist()
            key = (str(artist), str(track.item.get_name()))
            if key in existing:
                continue
            existing.add(key)
            rows.append(
                {
                    "style": style,
                    "artist": key[0],
                    "title_music": key[1],
                    "lastfm_music_url": track.item.get_url(),
                    "lastfm_artist_url": artist.get_url(),
                    "videoID_youtube": "missing",
                    "uuid": str(uuid.uuid4())[:8],
                    "chroma_stft": 0,
                    "mfcc": 0,
                    "spec_cent": 0,
                    "spec_rolloff": 0,
                    "spec_bw": 0,
                    "zcr": 0,
                }
            )
    combined = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
    save_table(combined, output_file)
    return combined


def get_video_id_from_parser(df):
    from bs4 import BeautifulSoup

    def get_info_from_parse(row):
        if row["videoID_youtube"] == "missing":
            query = str(row["artist"] + " " + row["title_music"])
            query = urllib.parse.quote(query)
            url = "https://www.youtube.com/results?search_query=" + query
            try:
                with urllib.request.urlopen(url, timeout=15) as response:
                    html = response.read()
                soup = BeautifulSoup(html, "html.parser")
                video_id_list = []
                for vid in soup.findAll(attrs={"class": "yt-uix-tile-link"}):
                    if "watch" in vid["href"]:
                        video_id_list.append(vid["href"].replace("/watch?v=", ""))
            except (urllib.error.URLError, TimeoutError):
                print("Cannot Access the Request")
                return row
            if not video_id_list:
                return row
            videoID = video_id_list[0]
            row["videoID_youtube"] = videoID
            print(
                "VideoID ok for {}".format(
                    str(row["artist"] + " " + row["title_music"])
                )
            )
            with open("data/videoid.csv", "a", newline="") as writeFile:
                writer = csv.writer(writeFile)
                try:
                    writer.writerow([row["artist"], row["title_music"], videoID])
                except (OSError, csv.Error):
                    print("[ERROR] Cannot write in csv video ID")
        else:
            print(
                "VideoID already exist {}".format(
                    str(row["artist"] + " " + row["title_music"])
                )
            )
        return row

    tqdm.pandas()
    df = df.progress_apply(get_info_from_parse, axis=1)
    return df


def get_video_id_from_youtube(df):
    import googleapiclient.discovery
    import googleapiclient.errors

    api_service_name = "youtube"
    api_version = "v3"
    youtube = googleapiclient.discovery.build(
        api_service_name, api_version, developerKey=os.environ["YOUTUBE_API_KEY"]
    )

    def get_info_from_youtube(row):
        print(str(row["artist"] + " " + row["title_music"]))
        if row["videoID_youtube"] == "missing":
            query = str(row["artist"] + " " + row["title_music"])
            request = youtube.search().list(
                part="snippet", maxResults=1, type="video", q=query
            )
            try:
                response = request.execute()
                time.sleep(1)
            except googleapiclient.errors.HttpError:
                print("Cannot Access the Youtube API")
                return row
            if not response.get("items"):
                return row
            videoID = response["items"][0]["id"]["videoId"]
            row["videoID_youtube"] = videoID
            with open("data/videoid.csv", "a", newline="") as writeFile:
                writer = csv.writer(writeFile)
                writer.writerow([row["artist"], row["title_music"], videoID])
        else:
            print(
                "VideoID already exist {}".format(
                    str(row["artist"] + " " + row["title_music"])
                )
            )
        return row

    tqdm.pandas()
    df = df.progress_apply(get_info_from_youtube, axis=1)
    return df


def _restore_measurements(table, previous):
    """Reuse a separate export only when every source row still matches."""
    metadata = table.drop(columns=MEASUREMENTS, errors="ignore")
    saved = previous.drop(columns=MEASUREMENTS, errors="ignore")
    if not metadata.equals(saved):
        raise ValueError(
            "Existing output contains different track metadata or row order. "
            "Choose a new --output path."
        )
    if table.empty or not all(name in previous for name in MEASUREMENTS):
        return
    for name in MEASUREMENTS:
        if name not in table:
            table[name] = ""
    cached = previous[MEASUREMENTS].apply(reusable_measurements, axis=1)
    needed = ~table[MEASUREMENTS].apply(reusable_measurements, axis=1)
    restore = cached & needed
    table.loc[restore, MEASUREMENTS] = previous.loc[restore, MEASUREMENTS]


def update_dataset(tracks_file, music_dir="data/music", *, download=False, output=None):
    """Keep identifiers and unavailable recordings intact, including leading zeroes."""
    tracks_file = Path(tracks_file)
    destination = tracks_file if output is None else Path(output)
    table = read_table(tracks_file)
    required = ["style", "uuid"] + (["videoID_youtube"] if download else [])
    missing = [key for key in required if key not in table]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")

    separate = destination.resolve() != tracks_file.resolve()
    previous = None
    if separate and destination.exists():
        previous = read_table(destination)
        _restore_measurements(table, previous)

    completed = {}

    def save_progress():
        # Commit entire rows only. A keyboard interrupt during extraction
        # must not leave the active recording with a mix of old and new values.
        for index, measurements in completed.items():
            for key, value in measurements.items():
                table.at[index, key] = value
        save_table(table, destination)

    try:
        for index, row in tqdm(table.iterrows(), total=len(table)):
            if download:
                get_youtube_music(row, music_dir)
            updated = get_data_from_sound(row, music_dir)
            if updated is not row:
                # Preserve the exact value of float32 descriptors regardless
                # of whether pandas just created or reloaded the CSV column.
                completed[index] = {
                    key: repr(float(updated[key])).removesuffix(".0")
                    for key in MEASUREMENTS
                }
    except KeyboardInterrupt:
        if completed:
            save_progress()
        raise
    if completed or (separate and not table.equals(previous)):
        save_progress()
    return len(completed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracks", type=Path, default=Path("data/tracks_list.csv"))
    parser.add_argument("--music-dir", type=Path, default=Path("data/music"))
    parser.add_argument("--output", type=Path, help="Save a separate CSV")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Fetch missing recordings before analysis",
    )
    args = parser.parse_args()
    try:
        count = update_dataset(
            args.tracks, args.music_dir, download=args.download, output=args.output
        )
    except KeyboardInterrupt:
        parser.exit(
            130, "Interrupted. Repeat the command to reuse saved measurements.\n"
        )
    except (OSError, ValueError, ImportError) as error:
        parser.error(str(error))
    print(f"Updated recordings: {count}")
