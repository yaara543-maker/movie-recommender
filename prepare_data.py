"""Create a reproducible, manageable user sample from MovieLens 32M."""

import csv
import random
from pathlib import Path


ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data" / "ml-32m"
if not (DATA_DIR / "movies.csv").exists() and (DATA_DIR / "ml-32m" / "movies.csv").exists():
    DATA_DIR = DATA_DIR / "ml-32m"
RATINGS_FILE = DATA_DIR / "ratings.csv"
MOVIES_FILE = DATA_DIR / "movies.csv"
SAMPLE_FILE = DATA_DIR / "ratings-sample.csv"
SAMPLE_SIZE = 5_000
SEED = 42


def main():
    if not RATINGS_FILE.exists() or not MOVIES_FILE.exists():
        raise FileNotFoundError("First run: python download_data.py")
    if SAMPLE_FILE.exists():
        raise FileExistsError(
            f"{SAMPLE_FILE} already exists, so it will not be overwritten. "
            "Review or rename that file before preparing a new sample."
        )

    print("Pass 1 of 2: finding the dataset's user IDs...")
    user_ids = set()
    with RATINGS_FILE.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            user_ids.add(int(row["userId"]))

    sample_size = min(SAMPLE_SIZE, len(user_ids))
    selected_users = set(random.Random(SEED).sample(sorted(user_ids), sample_size))
    print(f"Pass 2 of 2: keeping ratings from {sample_size:,} users...")
    kept = 0
    with RATINGS_FILE.open(encoding="utf-8", newline="") as source, SAMPLE_FILE.open(
        "w", encoding="utf-8", newline=""
    ) as destination:
        reader = csv.DictReader(source)
        writer = csv.DictWriter(destination, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            if int(row["userId"]) in selected_users:
                writer.writerow(row)
                kept += 1

    print(f"Saved {kept:,} ratings to {SAMPLE_FILE}")
    print("The sample is reproducible: running this script again selects the same users.")


if __name__ == "__main__":
    main()
