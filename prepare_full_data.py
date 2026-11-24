"""Build a compact, indexed SQLite database from all MovieLens 32M ratings."""

import csv
import sqlite3
from pathlib import Path


ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data" / "ml-32m"
if not (DATA_DIR / "ratings.csv").exists() and (DATA_DIR / "ml-32m" / "ratings.csv").exists():
    DATA_DIR = DATA_DIR / "ml-32m"

SOURCE_FILE = DATA_DIR / "ratings.csv"
DATABASE_FILE = DATA_DIR / "ratings-full.sqlite3"
BUILD_FILE = DATA_DIR / "ratings-full.sqlite3.building"
BATCH_SIZE = 100_000


def main():
    if not SOURCE_FILE.exists():
        raise FileNotFoundError(
            f"Full MovieLens ratings file not found: {SOURCE_FILE}. "
            "Download and extract the official ml-32m.zip archive first."
        )
    if DATABASE_FILE.exists():
        print(f"Full ratings index already exists; leaving it unchanged: {DATABASE_FILE}")
        return
    if BUILD_FILE.exists():
        raise FileExistsError(
            f"An unfinished build file already exists: {BUILD_FILE}. "
            "Review it before removing it and retrying."
        )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("Preparing an indexed copy of all 32M ratings. This runs once and may take several minutes.")
    print(f"Source: {SOURCE_FILE}")
    print(f"New database: {DATABASE_FILE}")

    connection = sqlite3.connect(BUILD_FILE)
    try:
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        connection.execute("PRAGMA cache_size=-65536")
        connection.execute(
            """
            CREATE TABLE ratings (
                user_id INTEGER NOT NULL,
                movie_id INTEGER NOT NULL,
                rating REAL NOT NULL,
                PRIMARY KEY (user_id, movie_id)
            ) WITHOUT ROWID
            """
        )

        batch = []
        user_ids = set()
        rating_count = 0
        with SOURCE_FILE.open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                user_id = int(row["userId"])
                batch.append((user_id, int(row["movieId"]), float(row["rating"])))
                user_ids.add(user_id)
                if len(batch) >= BATCH_SIZE:
                    connection.executemany(
                        "INSERT INTO ratings (user_id, movie_id, rating) VALUES (?, ?, ?)",
                        batch,
                    )
                    rating_count += len(batch)
                    batch.clear()
                    connection.commit()
                    if rating_count % 1_000_000 == 0:
                        print(f"Indexed {rating_count:,} ratings...")

        if batch:
            connection.executemany(
                "INSERT INTO ratings (user_id, movie_id, rating) VALUES (?, ?, ?)",
                batch,
            )
            rating_count += len(batch)
            connection.commit()

        print("Building movie lookup index and full-catalog averages...")
        connection.execute(
            "CREATE INDEX ratings_by_movie ON ratings (movie_id, user_id, rating)"
        )
        connection.execute(
            """
            CREATE TABLE movie_stats (
                movie_id INTEGER PRIMARY KEY,
                average REAL NOT NULL,
                count INTEGER NOT NULL
            )
            """
        )
        connection.execute(
            """
            INSERT INTO movie_stats (movie_id, average, count)
            SELECT movie_id, AVG(rating), COUNT(*)
            FROM ratings
            GROUP BY movie_id
            """
        )
        connection.execute(
            "CREATE TABLE dataset_info (name TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        connection.executemany(
            "INSERT INTO dataset_info (name, value) VALUES (?, ?)",
            [
                ("ratings", str(rating_count)),
                ("users", str(len(user_ids))),
                ("movies", str(connection.execute("SELECT COUNT(*) FROM movie_stats").fetchone()[0])),
            ],
        )
        connection.commit()
        connection.execute("PRAGMA optimize")
        connection.close()
        BUILD_FILE.replace(DATABASE_FILE)
        print(
            f"Ready: {rating_count:,} ratings from {len(user_ids):,} users. "
            f"Saved full index to {DATABASE_FILE}"
        )
    except Exception:
        connection.close()
        if BUILD_FILE.exists():
            BUILD_FILE.unlink()
        raise


if __name__ == "__main__":
    main()
