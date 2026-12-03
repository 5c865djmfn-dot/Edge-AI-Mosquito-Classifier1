
import csv
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from math import gcd

csv_path = Path("results/dataset_split.csv")

with open(csv_path, encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))

print("Total samples:", len(rows))

# Test the first five audio files
for row in rows[:5]:
    path = Path(row["path"])

    sample_rate, audio = wavfile.read(path)

    # Convert audio to float
    audio = audio.astype(np.float32)

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    # Normalize integer PCM audio
    if np.issubdtype(wavfile.read(path)[1].dtype, np.integer):
        peak = max(abs(np.iinfo(wavfile.read(path)[1].dtype).min),
                   np.iinfo(wavfile.read(path)[1].dtype).max)
        audio /= peak

    # Resample to 8000 Hz
    target_rate = 8000

    if sample_rate != target_rate:
        factor = gcd(sample_rate, target_rate)
        audio = resample_poly(
            audio,
            target_rate // factor,
            sample_rate // factor
        )

    print("\nFile:", path.name)
    print("Label:", row["label"])
    print("Original sample rate:", sample_rate)
    print("New sample rate:", target_rate)
    print("Duration:", round(len(audio) / target_rate, 2), "seconds")
    print("Samples:", len(audio))

print("\nAudio test completed successfully!")
