
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

random.seed(42)

metadata_path = Path(
    "data/raw/metadata/neurips_2021_zenodo_0_0_1.csv"
)
output_path = Path("results/dataset_split.csv")
audio_dir = Path("data/raw/audio")

rows = []
with open(metadata_path, encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)

    for row in reader:
        label = row["sound_type"].strip().lower()

        if label not in ("mosquito", "background"):
            continue

        wav_path = audio_dir / (row["id"].strip() + ".wav")
        if not wav_path.is_file():
            continue

        rows.append({
            "id": row["id"].strip(),
            "path": str(wav_path),
            "label": label,
            "source_name": row["name"].strip(),
            "species": row["species"].strip()
        })

# Group by original source recording.
groups = defaultdict(list)
for row in rows:
    groups[row["source_name"]].append(row)

group_names = list(groups)
random.shuffle(group_names)

n = len(group_names)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

split_map = {}
for i, name in enumerate(group_names):
    if i < train_end:
        split_map[name] = "train"
    elif i < val_end:
        split_map[name] = "val"
    else:
        split_map[name] = "test"

output_path.parent.mkdir(parents=True, exist_ok=True)

with open(output_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "id", "path", "label",
            "source_name", "species", "split"
        ]
    )
    writer.writeheader()

    for row in rows:
        row["split"] = split_map[row["source_name"]]
        writer.writerow(row)

print("Dataset prepared successfully!")
print("Total labelled samples:", len(rows))
print("Unique source recordings:", len(groups))

for split in ("train", "val", "test"):
    subset = [r for r in rows if r["split"] == split]
    counts = Counter(r["label"] for r in subset)
    print(f"\n{split.upper()}: {len(subset)} samples")
    print("  Mosquito:", counts["mosquito"])
    print("  Background:", counts["background"])

print("\nSaved to:", output_path)
