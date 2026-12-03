
import csv
from collections import defaultdict
from pathlib import Path

from scipy.io import wavfile

csv_path = Path("results/dataset_split.csv")

stats = defaultdict(list)
errors = []

with open(csv_path, encoding="utf-8", newline="") as f:
    reader = csv.DictReader(f)

    for row in reader:
        path = Path(row["path"])
        label = row["label"]

        try:
            sample_rate, audio = wavfile.read(path)
            duration = len(audio) / sample_rate
            stats[label].append(duration)
        except Exception as e:
            errors.append((str(path), str(e)))

for label, durations in stats.items():
    durations.sort()
    n = len(durations)

    print(f"\nCLASS: {label}")
    print("Total files:", n)
    print("Minimum:", round(durations[0], 3), "seconds")
    print("Median:", round(durations[n // 2], 3), "seconds")
    print("Maximum:", round(durations[-1], 3), "seconds")
    print("Shorter than 1 sec:",
          sum(d < 1 for d in durations))
    print("1 to 5 sec:",
          sum(1 <= d <= 5 for d in durations))
    print("Longer than 5 sec:",
          sum(d > 5 for d in durations))

print("\nRead errors:", len(errors))
for path, error in errors[:5]:
    print(path, error)

print("\nDuration analysis completed!")
