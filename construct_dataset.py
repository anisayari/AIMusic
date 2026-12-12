"""Prepare the local tracks table. Importing this module never starts collection."""

import argparse
import csv
import os
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from audio_features import extract_features_from_a_song


def normalize(x, axis=0):
    from sklearn.preprocessing import minmax_scale

    return minmax_scale(x, axis=axis)


def create_waveform_image(x, sr, uuid):
    import librosa.display
    import matplotlib.pyplot as plt

    Path("data/images/waveform").mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(14, 5))
    librosa.display.waveshow(x, sr=sr)
    plt.savefig("data/images/waveform/waveform_{}.png".format(uuid))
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
    plt.savefig("data/images/spectogram/spectrogram_{}.png".format(uuid))
    plt.close()


def get_data_from_sound(row):
    audio_path = Path("data/music") / row["style"] / f"{row['uuid']}.mp3"
    if not audio_path.is_file() or (
        row["spec_cent"] > 0 and row["spec_cent"] != row["spec_rolloff"]
    ):
        return row

    import librosa

    try:
        x, sr = librosa.load(audio_path)
        features = extract_features_from_a_song(x, sr)
    except (OSError, ValueError, OverflowError) as error:
        print(f"Cannot analyse {row['uuid']}: {error}")
        return row
    for name, value in features.items():
        row[name] = value
    return row


def get_youtube_music(row):
    import youtube_dl

    path = "data/music/{}/{}.mp3".format(row["style"], str(row["uuid"]))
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
                ydl.download(["https://www.youtube.com/watch?v={}".format(videoID)])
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
    combined.to_csv(output_file, sep=";", index=False)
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download",
        action="store_true",
        help="Fetch missing recordings before analysis",
    )
    args = parser.parse_args()
    output_file = "data/tracks_list.csv"
    df = pd.read_csv(output_file, sep=";", header=0)
    tqdm.pandas()
    if args.download:
        df.progress_apply(get_youtube_music, axis=1)
    df = df.progress_apply(get_data_from_sound, axis=1)
    df.to_csv(output_file, sep=";", header=True, index=False)
