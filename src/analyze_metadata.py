
import csv
from collections import Counter
from pathlib import Path

metadata_dir = Path("data/raw/metadata")
csv_files = list(metadata_dir.rglob("*.csv"))

if not csv_files:
    print("CSV files not found!")
    raise SystemExit(1)

for csv_path in csv_files:
    print(f"\nFILE: {csv_path}")

    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    print("Total metadata rows:", len(rows))
    print("Columns:", reader.fieldnames)

    if "sound_type" in (reader.fieldnames or []):
        counts = Counter(
            row["sound_type"].strip().lower()
            for row in rows
        )
        print("\nSound types:")
        for label, count in counts.most_common():
            print(f"  {label or 'unknown'}: {count}")

    if "species" in (reader.fieldnames or []):
        species = Counter(
            row["species"].strip().lower()
            for row in rows
            if row["species"].strip()
        )
        print("\nTop 15 species:")
        for name, count in species.most_common(15):
            print(f"  {name}: {count}")

    if "name" in (reader.fieldnames or []):
        unique_names = {
            row["name"].strip()
            for row in rows
            if row["name"].strip()
        }
        print("\nUnique filenames:", len(unique_names))
