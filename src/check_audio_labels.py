
import csv
from pathlib import Path
from collections import Counter

csv_path = Path(
    "data/raw/metadata/neurips_2021_zenodo_0_0_1.csv"
)
audio_dir = Path("data/raw/audio")

total = 0
found = 0
missing = []
labels = Counter()

with open(csv_path, encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)

    for row in reader:
        total += 1

        audio_id = row["id"].strip()
        label = row["sound_type"].strip().lower()

        wav_path = audio_dir / f"{audio_id}.wav"

        if wav_path.is_file():
            found += 1
            labels[label] += 1
        else:
            if len(missing) < 10:
                missing.append(str(wav_path))

print("Total metadata rows:", total)
print("Matched WAV files:", found)
print("Unmatched rows:", total - found)

print("\nMatched sound types:")
for label, count in labels.most_common():
    print(f"  {label}: {count}")
if missing:
    print("\nFirst missing paths:")
    for path in missing:
        print(path)

if found == total:
    print("\nSUCCESS: All metadata IDs match WAV files!")
else:
    print("\nWARNING: Some metadata IDs do not match.")
