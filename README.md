# AIMusic

Predict musical genres from the supplied semicolon-delimited feature tables.
For a lightweight offline check, install `numpy pandas scikit-learn tqdm` and run

```sh
python -m unittest test_training
python training.py --backend sklearn
```

The default `python training.py` trains the neural network and requires Keras
with a supported backend. Both classifiers use the same stratified split and
fit the scaler on training rows only. Duplicate recordings are kept out of
the test split and recordings with conflicting labels are dropped. Predictions
are printed as genre names.

Pass `--examples path/to/examples.csv` to predict on other measurements.
The required columns are `chroma_stft`, `mfcc`, `spec_cent`, `spec_bw` and
`zcr`. The shipped recordings contain a mixture of true rolloff measurements
and duplicated centroids. Training omits `spec_rolloff` until the dataset has
been remeasured.

## Optional data preparation

With librosa installed, `python construct_dataset.py` updates the local CSV
from available `data/music/<style>/<uuid>.mp3` recordings. Back up the table
first. The optional `--download` flag requires youtube-dl and FFmpeg.
Only process material you have permission to use. Optional API helpers read
`LASTFM_API_KEY`, `LASTFM_API_SECRET`, `LASTFM_USERNAME` and `YOUTUBE_API_KEY`
from the environment.
