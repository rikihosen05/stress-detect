# Data placement

```text
data/raw/DEAP/data_preprocessed_python/s01.dat ... s32.dat
 data/raw/DEAP/face_videos/<subject>/<trial video files>  # optional; later phase
 data/raw/SEED/                                           # optional; EEG-only checks
 data/raw/FER2013/fer2013.csv                             # later face-CNN phase
```

DEAP's preprocessed Python files are standard pickle files containing `data` (trials x 40 channels x 8064 samples) and `labels` (trials x 4: valence, arousal, dominance, liking). The first 32 channels are EEG. The first 3 seconds are baseline. Do not upload or redistribute DEAP data contrary to its EULA. The project does not download datasets automatically.

Missing DEAP files produce an actionable error from `src.eeg.loader`.
