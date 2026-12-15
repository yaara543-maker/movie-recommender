"""Compare user-based collaborative-filtering similarity measures on MovieLens 32M."""

import argparse
import csv
import math
import random
import sqlite3
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data" / "ml-32m"
if not (DATA_DIR / "ratings-full.sqlite3").exists():
    DATA_DIR = DATA_DIR / "ml-32m"
DATABASE = DATA_DIR / "ratings-full.sqlite3"
DEFAULT_OUTPUT_DIR = ROOT / "results"
METHODS = ("pearson_with_fallback", "raw_cosine", "msd")
K_NEIGHBORS = 50
MIN_COMMON_FILMS = 2
RELEVANT_RATING = 4.0
RECOMMENDATION_COUNT = 3
TRAIN_FRACTION = 0.8


def chunks(values, size=400):
    values = list(values)
    for start in range(0, len(values), size):
        yield values[start : start + size]


def cosine(left, right):
    dot = sum(a * b for a, b in zip(left, right))
    norm_left = math.sqrt(sum(a * a for a in left))
    norm_right = math.sqrt(sum(b * b for b in right))
    if not norm_left or not norm_right:
        return 0.0
    return dot / (norm_left * norm_right)


def load_profiles(connection, user_count, seed):
    user_ids = [row[0] for row in connection.execute("SELECT DISTINCT user_id FROM ratings")]
    if user_count > len(user_ids):
        raise ValueError(f"Requested {user_count:,} users, but only {len(user_ids):,} exist.")

    random.Random(seed).shuffle(user_ids)
    target_user_ids = user_ids[:user_count]
    connection.execute("CREATE TEMP TABLE evaluation_users (user_id INTEGER PRIMARY KEY)")
    connection.executemany(
        "INSERT INTO evaluation_users (user_id) VALUES (?)",
        ((user_id,) for user_id in target_user_ids),
    )

    profiles = {}
    excluded_movie_totals = defaultdict(lambda: [0.0, 0])
    for index, user_id in enumerate(target_user_ids, start=1):
        ratings = [
            (int(movie_id), float(rating))
            for movie_id, rating in connection.execute(
                "SELECT movie_id, rating FROM ratings WHERE user_id = ?", (user_id,)
            )
        ]
        if len(ratings) < 5:
            continue

        split_random = random.Random(seed + user_id)
        split_random.shuffle(ratings)
        train_count = max(1, min(len(ratings) - 1, int(len(ratings) * TRAIN_FRACTION)))
        train_ratings = dict(ratings[:train_count])
        test_ratings = dict(ratings[train_count:])
        profiles[user_id] = (train_ratings, test_ratings)
        for movie_id, rating in ratings:
            excluded_movie_totals[movie_id][0] += rating
            excluded_movie_totals[movie_id][1] += 1

        if index % 50 == 0:
            print(f"Prepared {index:,} of {user_count:,} real MovieLens users...")

    return profiles, excluded_movie_totals


def load_training_movie_stats(connection, excluded_movie_totals):
    stats = {}
    for movie_id, full_average, full_count in connection.execute(
        "SELECT movie_id, average, count FROM movie_stats"
    ):
        excluded_sum, excluded_count = excluded_movie_totals.get(movie_id, (0.0, 0))
        training_count = int(full_count) - excluded_count
        if training_count <= 0:
            continue
        training_sum = float(full_average) * int(full_count) - excluded_sum
        stats[int(movie_id)] = (training_sum / training_count, training_count)
    return stats


def collect_neighbor_evidence(connection, user_ratings):
    evidence = defaultdict(dict)
    movie_ids = sorted(user_ratings)
    for movie_chunk in chunks(movie_ids):
        placeholders = ",".join("?" for _ in movie_chunk)
        query = f"""
            SELECT ratings.user_id, ratings.movie_id, ratings.rating
            FROM ratings
            WHERE ratings.movie_id IN ({placeholders})
              AND NOT EXISTS (
                  SELECT 1 FROM evaluation_users
                  WHERE evaluation_users.user_id = ratings.user_id
              )
        """
        for user_id, movie_id, rating in connection.execute(query, movie_chunk):
            evidence[int(user_id)][int(movie_id)] = float(rating)
    return evidence


def calculate_neighbors(user_ratings, evidence):
    neighbors_by_method = {method: [] for method in METHODS}
    target_movie_ids = set(user_ratings)

    for other_user_id, other_ratings in evidence.items():
        common = target_movie_ids.intersection(other_ratings)
        if len(common) < MIN_COMMON_FILMS:
            continue

        common = sorted(common)
        target_values = [user_ratings[movie_id] for movie_id in common]
        other_values = [other_ratings[movie_id] for movie_id in common]
        target_mean = sum(target_values) / len(common)
        other_mean = sum(other_values) / len(common)

        centered_target = [value - target_mean for value in target_values]
        centered_other = [value - other_mean for value in other_values]
        pearson = cosine(centered_target, centered_other)
        if pearson == 0:
            rmse = math.sqrt(
                sum((left - right) ** 2 for left, right in zip(target_values, other_values))
                / len(common)
            )
            pearson = 1 / (1 + rmse)

        raw_cosine = cosine(target_values, other_values)
        mean_squared_difference = sum(
            (left - right) ** 2 for left, right in zip(target_values, other_values)
        ) / len(common)
        msd_similarity = 1 / (1 + mean_squared_difference)
        shrinkage = len(common) / (len(common) + 5)

        similarities = {
            "pearson_with_fallback": pearson,
            "raw_cosine": raw_cosine,
            "msd": msd_similarity,
        }
        for method, similarity in similarities.items():
            similarity *= shrinkage
            if similarity > 0:
                neighbors_by_method[method].append(
                    (similarity, other_user_id, other_mean, common)
                )

    for neighbors in neighbors_by_method.values():
        neighbors.sort(key=lambda row: (row[0], row[1]), reverse=True)
        del neighbors[K_NEIGHBORS:]
    return neighbors_by_method


def load_neighbor_profiles(connection, neighbors_by_method):
    neighbor_ids = sorted(
        {
            user_id
            for neighbors in neighbors_by_method.values()
            for _, user_id, _, _ in neighbors
        }
    )
    profiles = defaultdict(dict)
    for user_chunk in chunks(neighbor_ids):
        placeholders = ",".join("?" for _ in user_chunk)
        query = f"""
            SELECT user_id, movie_id, rating
            FROM ratings
            WHERE user_id IN ({placeholders})
        """
        for user_id, movie_id, rating in connection.execute(query, user_chunk):
            profiles[int(user_id)][int(movie_id)] = float(rating)
    return profiles


def recommend(neighbors, neighbor_profiles, user_ratings, movie_stats):
    weighted_changes = defaultdict(float)
    total_weights = defaultdict(float)

    for similarity, neighbor_id, neighbor_mean, _ in neighbors:
        for movie_id, rating in neighbor_profiles[neighbor_id].items():
            if movie_id in user_ratings or movie_id not in movie_stats:
                continue
            weighted_changes[movie_id] += similarity * (rating - neighbor_mean)
            total_weights[movie_id] += abs(similarity)

    predictions = []
    for movie_id, weighted_change in weighted_changes.items():
        average, count = movie_stats[movie_id]
        estimate = max(0.5, min(5.0, average + weighted_change / total_weights[movie_id]))
        predictions.append((estimate, count, movie_id))
    predictions.sort(reverse=True)
    return [movie_id for _, _, movie_id in predictions[:RECOMMENDATION_COUNT]]


def evaluate_top_three(recommended_ids, test_ratings):
    relevant = {movie_id for movie_id, rating in test_ratings.items() if rating >= RELEVANT_RATING}
    hits = sum(movie_id in relevant for movie_id in recommended_ids)
    precision = hits / RECOMMENDATION_COUNT
    if not relevant:
        return None, precision

    dcg = sum(
        1 / math.log2(rank + 1)
        for rank, movie_id in enumerate(recommended_ids, start=1)
        if movie_id in relevant
    )
    ideal_hits = min(len(relevant), RECOMMENDATION_COUNT)
    ideal_dcg = sum(1 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / ideal_dcg, precision


def bootstrap_interval(values, seed, repetitions=2000):
    if not values:
        return 0.0, 0.0, 0.0
    generator = random.Random(seed)
    means = []
    for _ in range(repetitions):
        sample = generator.choices(values, k=len(values))
        means.append(sum(sample) / len(sample))
    means.sort()
    low = means[int(0.025 * repetitions)]
    high = means[min(int(0.975 * repetitions), repetitions - 1)]
    return sum(values) / len(values), low, high


def run_experiment(user_count, seed, output_dir):
    if not DATABASE.exists():
        raise FileNotFoundError(
            f"Full MovieLens index not found at {DATABASE}. "
            "Prepare the official MovieLens 32M data first."
        )

    requested_output_dir = output_dir
    suffix = 2
    while output_dir.exists() and any(output_dir.iterdir()):
        output_dir = requested_output_dir.with_name(
            f"{requested_output_dir.name}_{suffix}"
        )
        suffix += 1
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving this experiment to {output_dir}")
    connection = sqlite3.connect(DATABASE)
    try:
        profiles, excluded_totals = load_profiles(connection, user_count, seed)
        movie_stats = load_training_movie_stats(connection, excluded_totals)
        per_user = {method: [] for method in METHODS}
        relevant_user_count = 0

        for index, (user_id, (user_ratings, test_ratings)) in enumerate(profiles.items(), start=1):
            evidence = collect_neighbor_evidence(connection, user_ratings)
            neighbors_by_method = calculate_neighbors(user_ratings, evidence)
            neighbor_profiles = load_neighbor_profiles(connection, neighbors_by_method)
            has_relevant_test_item = any(
                rating >= RELEVANT_RATING for rating in test_ratings.values()
            )
            relevant_user_count += int(has_relevant_test_item)

            for method in METHODS:
                recommendations = recommend(
                    neighbors_by_method[method],
                    neighbor_profiles,
                    user_ratings,
                    movie_stats,
                )
                ndcg, precision = evaluate_top_three(recommendations, test_ratings)
                per_user[method].append((user_id, ndcg, precision, len(recommendations)))

            if index % 10 == 0 or index == len(profiles):
                print(f"Evaluated {index:,} of {len(profiles):,} real MovieLens users...")

    finally:
        connection.close()

    summary_path = output_dir / "similarity_experiment_summary.csv"
    detail_path = output_dir / "similarity_experiment_per_user.csv"
    summary_rows = []
    for method_index, method in enumerate(METHODS):
        ndcg_values = [row[1] for row in per_user[method] if row[1] is not None]
        precision_values = [row[2] for row in per_user[method]]
        ndcg_mean, ndcg_low, ndcg_high = bootstrap_interval(ndcg_values, seed + method_index)
        precision_mean, precision_low, precision_high = bootstrap_interval(
            precision_values, seed + 100 + method_index
        )
        summary_rows.append(
            {
                "method": method,
                "target_users": len(per_user[method]),
                "users_with_relevant_test_ratings": len(ndcg_values),
                "mean_ndcg_at_3": f"{ndcg_mean:.6f}",
                "ndcg_95pct_ci_low": f"{ndcg_low:.6f}",
                "ndcg_95pct_ci_high": f"{ndcg_high:.6f}",
                "mean_precision_at_3": f"{precision_mean:.6f}",
                "precision_95pct_ci_low": f"{precision_low:.6f}",
                "precision_95pct_ci_high": f"{precision_high:.6f}",
            }
        )

    with summary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    with detail_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["user_id", "method", "ndcg_at_3", "precision_at_3", "recommendation_count"])
        for method in METHODS:
            for user_id, ndcg, precision, recommendation_count in per_user[method]:
                writer.writerow(
                    [
                        user_id,
                        method,
                        "" if ndcg is None else f"{ndcg:.6f}",
                        f"{precision:.6f}",
                        recommendation_count,
                    ]
                )

    pearson_by_user = {
        user_id: ndcg
        for user_id, ndcg, _, _ in per_user["pearson_with_fallback"]
        if ndcg is not None
    }
    difference_rows = []
    for method_index, method in enumerate(("raw_cosine", "msd")):
        method_by_user = {
            user_id: ndcg
            for user_id, ndcg, _, _ in per_user[method]
            if ndcg is not None
        }
        paired_differences = [
            method_by_user[user_id] - pearson_by_user[user_id]
            for user_id in sorted(set(pearson_by_user) & set(method_by_user))
        ]
        mean_difference, low, high = bootstrap_interval(
            paired_differences, seed + 200 + method_index
        )
        difference_rows.append(
            {
                "comparison": f"{method} minus pearson_with_fallback",
                "paired_users": len(paired_differences),
                "mean_ndcg_difference": f"{mean_difference:.6f}",
                "difference_95pct_ci_low": f"{low:.6f}",
                "difference_95pct_ci_high": f"{high:.6f}",
            }
        )

    difference_path = output_dir / "similarity_experiment_paired_differences.csv"
    with difference_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(difference_rows[0]))
        writer.writeheader()
        writer.writerows(difference_rows)

    metadata_path = output_dir / "similarity_experiment_metadata.txt"
    metadata_path.write_text(
        "MovieLens 32M user-similarity comparison\n"
        f"Target users sampled from the full dataset: {len(profiles)}\n"
        f"Dataset users held out from the neighbor pool: {len(profiles)}\n"
        f"Random seed: {seed}\n"
        f"Per-user split: {TRAIN_FRACTION:.0%} profile ratings and {1 - TRAIN_FRACTION:.0%} held-out ratings\n"
        f"Relevant held-out rating threshold: {RELEVANT_RATING:g}/5\n"
        f"Recommendation list length: {RECOMMENDATION_COUNT}\n"
        f"Users with at least one relevant held-out rating: {relevant_user_count}\n"
        f"Neighbor limit: {K_NEIGHBORS}\n"
        f"Minimum shared films: {MIN_COMMON_FILMS}\n"
        "Shared-evidence shrinkage: n / (n + 5)\n"
        "The target users and all their ratings are excluded from the reference ratings and movie averages.\n"
        "Methods: current centered-cosine Pearson implementation with its RMSE fallback, raw cosine, and MSD.\n",
        encoding="utf-8",
    )

    print("\nResults")
    for row in summary_rows:
        print(
            f"{row['method']}: NDCG@3 {row['mean_ndcg_at_3']} "
            f"(95% CI {row['ndcg_95pct_ci_low']}–{row['ndcg_95pct_ci_high']}), "
            f"Precision@3 {row['mean_precision_at_3']} "
            f"(95% CI {row['precision_95pct_ci_low']}–{row['precision_95pct_ci_high']})"
        )
    print(f"\nSaved summary to {summary_path}")
    print(f"Saved per-user results to {detail_path}")
    print(f"Saved paired comparisons to {difference_path}")
    print(f"Saved experiment details to {metadata_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--users", type=int, default=200, help="Number of target users to evaluate")
    parser.add_argument("--seed", type=int, default=42, help="Seed for reproducible sampling and splitting")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    arguments = parser.parse_args()
    run_experiment(arguments.users, arguments.seed, arguments.output_dir)


if __name__ == "__main__":
    main()
