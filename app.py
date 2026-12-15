from __future__ import annotations

import csv
import math
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

import streamlit as st


ROOT = Path(__file__).parent
HISTORY_DB = ROOT / "movie_history.sqlite3"
DATA_DIR = ROOT / "data" / "ml-32m"
# The app also accepts the nested folder created by the first extraction attempt.
if not (DATA_DIR / "movies.csv").exists() and (DATA_DIR / "ml-32m" / "movies.csv").exists():
    DATA_DIR = DATA_DIR / "ml-32m"
RATINGS_DB = DATA_DIR / "ratings-full.sqlite3"

MIN_RATINGS = 5
HYBRID_RANK_CANDIDATES = 100
RECOMMENDATION_POOL_SIZE = 100
APP_ALGORITHM_VERSION = 4
RATING_OPTIONS = [step / 2 for step in range(1, 11)]


@st.cache_data
def load_dataset():
    movies = {}
    with (DATA_DIR / "movies.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            movie_id = int(row["movieId"])
            title = row["title"]
            year_match = re.search(r"\((\d{4})\)\s*$", title)
            genres = [] if row["genres"] == "(no genres listed)" else row["genres"].split("|")
            movies[movie_id] = {
                "title": title,
                "display_title": re.sub(r"\s*\(\d{4}\)\s*$", "", title).strip(),
                "genres": genres,
                "year": int(year_match.group(1)) if year_match else None,
            }

    with sqlite3.connect(RATINGS_DB) as connection:
        movie_stats = {
            int(movie_id): {"average": float(average), "count": int(count)}
            for movie_id, average, count in connection.execute(
                "SELECT movie_id, average, count FROM movie_stats"
            )
        }
        dataset_info = {
            name: int(value)
            for name, value in connection.execute("SELECT name, value FROM dataset_info")
        }
    popular_ids = sorted(
        movie_stats,
        key=lambda movie_id: (movie_stats[movie_id]["count"], movie_stats[movie_id]["average"]),
        reverse=True,
    )
    return movies, movie_stats, popular_ids, dataset_info


def cosine(left, right):
    dot = sum(a * b for a, b in zip(left, right))
    norm_left = math.sqrt(sum(a * a for a in left))
    norm_right = math.sqrt(sum(b * b for b in right))
    return dot / (norm_left * norm_right) if norm_left and norm_right else 0.0


def in_year_range(movie, year_range, full_year_range):
    year = movie["year"]
    if year is None:
        return year_range == full_year_range
    return year_range[0] <= year <= year_range[1]


def movie_label(movie):
    if movie["year"] is not None:
        return f"{movie['display_title']} ({movie['year']})"
    return movie["display_title"]


def format_rating(value):
    """Show whole ratings without .0 and preserve half-star increments."""
    number = float(value)
    if number.is_integer():
        return str(int(number))
    return f"{number:.1f}"


def initialize_history_database():
    with sqlite3.connect(HISTORY_DB) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS movie_history (
                movie_id INTEGER PRIMARY KEY,
                status TEXT NOT NULL,
                rating REAL,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )


def load_movie_history():
    initialize_history_database()
    with sqlite3.connect(HISTORY_DB) as connection:
        rows = connection.execute(
            "SELECT movie_id, status, rating FROM movie_history"
        ).fetchall()
    return {
        movie_id: {"status": status, "rating": rating}
        for movie_id, status, rating in rows
    }


def save_movie_history(movie_id, status, rating=None):
    initialize_history_database()
    with sqlite3.connect(HISTORY_DB) as connection:
        connection.execute(
            """
            INSERT INTO movie_history (movie_id, status, rating)
            VALUES (?, ?, ?)
            ON CONFLICT(movie_id) DO UPDATE SET
                status = excluded.status,
                rating = COALESCE(excluded.rating, movie_history.rating),
                updated_at = CURRENT_TIMESTAMP
            """,
            (int(movie_id), status, rating),
        )


def request_rating_removal(movie_ids):
    if not isinstance(movie_ids, (list, tuple, set)):
        movie_ids = [movie_ids]
    st.session_state["pending_rating_removal"] = [int(movie_id) for movie_id in movie_ids]


def select_all_saved_ratings(movie_ids):
    st.session_state["saved_rating_selection"] = list(movie_ids)


def clear_saved_rating_selection():
    st.session_state["saved_rating_selection"] = []


def cancel_rating_removal():
    st.session_state.pop("pending_rating_removal", None)
    st.session_state["saved_rating_selection"] = []


def remove_movie_rating(movie_ids):
    if not isinstance(movie_ids, (list, tuple, set)):
        movie_ids = [movie_ids]
    movie_ids = [int(movie_id) for movie_id in movie_ids]
    initialize_history_database()
    with sqlite3.connect(HISTORY_DB) as connection:
        connection.executemany(
            "DELETE FROM movie_history WHERE movie_id = ?",
            ((movie_id,) for movie_id in movie_ids),
        )

    user_ratings = st.session_state.setdefault("user_ratings", {})
    for movie_id in movie_ids:
        user_ratings.pop(movie_id, None)
        for key in (
            f"movie_rating_choice_v6_{movie_id}",
            f"followup_rating_choice_v5_{movie_id}",
            f"followup_watched_{movie_id}",
            f"inline_rating_choice_{movie_id}",
        ):
            st.session_state.pop(key, None)

    st.session_state["movie_selection"] = [
        selected_id
        for selected_id in st.session_state.get("movie_selection", [])
        if selected_id not in movie_ids
    ]

    if st.session_state.get("inline_rating_movie_id") in movie_ids:
        st.session_state.pop("inline_rating_movie_id", None)
    if st.session_state.get("chosen_recommendation_movie_id") in movie_ids:
        st.session_state.pop("chosen_recommendation_movie_id", None)

    st.session_state.pop("pending_rating_removal", None)
    st.session_state["saved_rating_selection"] = []
    st.session_state.pop("recommendation_signature", None)
    st.session_state.pop("recommendation_results", None)
    st.session_state.pop("recommendation_pool", None)
    st.session_state.pop("recommendation_notice", None)
    if len(movie_ids) == 1:
        st.session_state["feedback_notice"] = (
            "Removed this film's rating and saved viewing status. "
            "It can be recommended again."
        )
    else:
        st.session_state["feedback_notice"] = (
            f"Removed {len(movie_ids)} saved ratings and viewing statuses. "
            "These films can be recommended again."
        )


def starter_movie_ids(popular_ids, movies):
    groups = [
        (lambda year: year is not None and year > 2018, 5),
        (lambda year: year is not None and 2000 <= year <= 2018, 3),
        (lambda year: year is not None and 1990 <= year < 2000, 2),
    ]
    selected = []
    for matches_years, amount in groups:
        bucket = [
            movie_id
            for movie_id in popular_ids
            if movie_id not in selected and matches_years(movies[movie_id]["year"])
        ]
        selected.extend(bucket[:amount])
    return selected


def content_recommendations(
    user_ratings,
    movies,
    movie_stats,
    year_range,
    full_year_range,
    top_n=3,
    exclude_ids=None,
):
    exclude_ids = set(exclude_ids or ())
    liked = [(movie_id, rating) for movie_id, rating in user_ratings.items() if rating >= 4]
    if not liked:
        liked = sorted(user_ratings.items(), key=lambda item: item[1], reverse=True)[:3]
    disliked = [(movie_id, rating) for movie_id, rating in user_ratings.items() if rating <= 2]

    positive_genre_weights = defaultdict(float)
    positive_weight_total = 0.0
    for rated_id, rating in liked:
        rated_genres = set(movies[rated_id]["genres"])
        weight = max(rating - 3.0, 0.25)
        positive_weight_total += weight
        if rated_genres:
            contribution = weight / math.sqrt(len(rated_genres))
            for genre in rated_genres:
                positive_genre_weights[genre] += contribution

    negative_genre_weights = defaultdict(float)
    negative_weight_total = 0.0
    for rated_id, rating in disliked:
        rated_genres = set(movies[rated_id]["genres"])
        weight = 3.0 - rating
        negative_weight_total += weight
        if rated_genres:
            contribution = weight / math.sqrt(len(rated_genres))
            for genre in rated_genres:
                negative_genre_weights[genre] += contribution

    scored = []
    for candidate_id, candidate in movies.items():
        if candidate_id in user_ratings or candidate_id in exclude_ids or not candidate["genres"]:
            continue
        if not in_year_range(candidate, year_range, full_year_range):
            continue

        candidate_genres = set(candidate["genres"])
        candidate_norm = math.sqrt(len(candidate_genres))
        positive_score = sum(positive_genre_weights[genre] for genre in candidate_genres)
        positive_score /= candidate_norm * positive_weight_total

        negative_score = 0.0
        if negative_weight_total:
            negative_score = sum(negative_genre_weights[genre] for genre in candidate_genres)
            negative_score /= candidate_norm * negative_weight_total

        score = positive_score - 0.35 * negative_score
        scored.append((score, candidate_id))

    scored.sort(
        key=lambda row: (row[0], movie_stats.get(row[1], {}).get("average", 0)),
        reverse=True,
    )
    results = []
    for score, movie_id in scored[:top_n]:
        candidate_genres = set(movies[movie_id]["genres"])
        matches = []
        for rated_id, rating in liked:
            rated_genres = set(movies[rated_id]["genres"])
            denominator = math.sqrt(len(candidate_genres) * len(rated_genres))
            similarity = len(candidate_genres & rated_genres) / denominator if denominator else 0.0
            weight = max(rating - 3.0, 0.25)
            matches.append((similarity, weight, rated_id, rating))
        best_matches = sorted(matches, key=lambda row: row[0] * row[1], reverse=True)[:2]
        explanations = []
        for similarity, _, rated_id, rating in best_matches:
            shared_genres = sorted(set(movies[movie_id]["genres"]) & set(movies[rated_id]["genres"]))
            if shared_genres:
                genre_text = ", ".join(shared_genres[:3])
                explanations.append(
                    f"shares {genre_text} with **{movies[rated_id]['display_title']}** "
                    f"(you rated it {rating:g}/5)"
                )
        if explanations:
            explanation = "It shares genres with films you rated highly: " + "; and ".join(explanations) + "."
        else:
            explanation = "Its genre mix is closest to the films you rated most highly."
        results.append({"movie_id": movie_id, "score": score, "explanation": explanation})
    return results


def collaborative_recommendations(
    user_ratings,
    ratings_db_path,
    movie_stats,
    movies,
    year_range,
    full_year_range,
    top_n=3,
    exclude_ids=None,
):
    exclude_ids = set(exclude_ids or ())
    neighbors = []
    user_movie_ids = set(user_ratings)
    target_ids = sorted(user_movie_ids)
    shared_by_user = defaultdict(dict)
    with sqlite3.connect(ratings_db_path) as connection:
        for start in range(0, len(target_ids), 500):
            chunk = target_ids[start : start + 500]
            placeholders = ",".join("?" for _ in chunk)
            rows = connection.execute(
                f"SELECT user_id, movie_id, rating FROM ratings WHERE movie_id IN ({placeholders})",
                chunk,
            )
            for other_id, movie_id, rating in rows:
                shared_by_user[other_id][movie_id] = float(rating)

        for other_id, other_shared_ratings in shared_by_user.items():
            common = user_movie_ids & other_shared_ratings.keys()
            if len(common) < 2:
                continue

            left_mean = sum(user_ratings[movie_id] for movie_id in common) / len(common)
            right_mean = sum(other_shared_ratings[movie_id] for movie_id in common) / len(common)
            left = [user_ratings[movie_id] - left_mean for movie_id in common]
            right = [other_shared_ratings[movie_id] - right_mean for movie_id in common]
            similarity = cosine(left, right)
            if similarity == 0:
                # Constant-rating profiles have no centered variance; compare their
                # mean rating difference so they can still contribute neighbors.
                error = sum(
                    (user_ratings[mid] - other_shared_ratings[mid]) ** 2 for mid in common
                ) / len(common)
                similarity = 1 / (1 + math.sqrt(error))
            similarity *= len(common) / (len(common) + 5)
            if similarity > 0:
                neighbors.append((similarity, len(common), other_id, right_mean, common))

    neighbors.sort(key=lambda row: row[0], reverse=True)
    neighbors = neighbors[:50]

    neighbor_profiles = defaultdict(dict)
    with sqlite3.connect(ratings_db_path) as connection:
        neighbor_ids = [row[2] for row in neighbors]
        for start in range(0, len(neighbor_ids), 500):
            chunk = neighbor_ids[start : start + 500]
            if not chunk:
                continue
            placeholders = ",".join("?" for _ in chunk)
            rows = connection.execute(
                f"SELECT user_id, movie_id, rating FROM ratings WHERE user_id IN ({placeholders})",
                chunk,
            )
            for other_id, movie_id, rating in rows:
                neighbor_profiles[other_id][movie_id] = float(rating)

    weighted_changes = defaultdict(float)
    total_weights = defaultdict(float)
    support_counts = defaultdict(int)
    shared_favorites = defaultdict(lambda: defaultdict(float))
    for similarity, _, other_id, neighbor_mean, common in neighbors:
        other_ratings = neighbor_profiles[other_id]
        shared_ratings = shared_by_user[other_id]
        liked_together = [
            movie_id
            for movie_id in common
            if user_ratings[movie_id] >= 4 and shared_ratings[movie_id] >= 4
        ]
        for movie_id, rating in other_ratings.items():
            if movie_id in user_ratings or movie_id in exclude_ids or movie_id not in movie_stats:
                continue
            if not in_year_range(movies[movie_id], year_range, full_year_range):
                continue
            weighted_changes[movie_id] += similarity * (rating - neighbor_mean)
            total_weights[movie_id] += abs(similarity)
            support_counts[movie_id] += 1
            for favorite_id in liked_together:
                shared_favorites[movie_id][favorite_id] += similarity

    predictions = []
    for movie_id, numerator in weighted_changes.items():
        denominator = total_weights[movie_id]
        sample_average = movie_stats[movie_id]["average"]
        estimate = max(0.5, min(5.0, sample_average + numerator / denominator))
        predictions.append((estimate, movie_id, support_counts[movie_id], sample_average))
    predictions.sort(key=lambda row: (row[0], movie_stats[row[1]]["count"]), reverse=True)

    results = []
    for estimate, movie_id, supporter_count, sample_average in predictions[:top_n]:
        displayed_estimate = math.floor(estimate * 2 + 0.5) / 2
        evidence_ids = sorted(
            shared_favorites[movie_id],
            key=shared_favorites[movie_id].get,
            reverse=True,
        )[:2]
        if evidence_ids:
            evidence = " and ".join(
                f"**{movies[favorite_id]['display_title']}** (you rated it {user_ratings[favorite_id]:g}/5)"
                for favorite_id in evidence_ids
            )
            explanation = (
                f"Its {format_rating(displayed_estimate)}/5 estimate starts from a {sample_average:.1f}/5 full-catalog average and is adjusted "
                f"using {supporter_count} viewers with ratings like yours. The viewers who matched your taste also "
                f"rated {evidence} highly."
            )
        else:
            explanation = (
                f"Its {format_rating(displayed_estimate)}/5 estimate starts from a {sample_average:.1f}/5 full-catalog average and is adjusted "
                f"using ratings from {supporter_count} viewers whose shared-film ratings resemble yours."
            )
        results.append({"movie_id": movie_id, "score": displayed_estimate, "explanation": explanation})
    return results, len(neighbors)


def combined_recommendations(
    user_ratings,
    movies,
    ratings_db_path,
    movie_stats,
    year_range,
    full_year_range,
    top_n=3,
    exclude_ids=None,
):
    film_results = content_recommendations(
        user_ratings,
        movies,
        movie_stats,
        year_range,
        full_year_range,
        top_n=HYBRID_RANK_CANDIDATES,
        exclude_ids=exclude_ids,
    )
    viewer_results, neighbor_count = collaborative_recommendations(
        user_ratings,
        ratings_db_path,
        movie_stats,
        movies,
        year_range,
        full_year_range,
        top_n=HYBRID_RANK_CANDIDATES,
        exclude_ids=exclude_ids,
    )
    film_by_id = {result["movie_id"]: result for result in film_results}
    viewer_by_id = {result["movie_id"]: result for result in viewer_results}
    film_ranks = {result["movie_id"]: rank for rank, result in enumerate(film_results)}
    viewer_ranks = {result["movie_id"]: rank for rank, result in enumerate(viewer_results)}
    movie_ids = set(film_by_id) | set(viewer_by_id)

    def percentile(rank, results):
        if rank is None:
            return 1.0
        return rank / max(len(results) - 1, 1)

    combined = []
    for movie_id in movie_ids:
        film_result = film_by_id.get(movie_id)
        viewer_result = viewer_by_id.get(movie_id)
        rank_score = (
            percentile(film_ranks.get(movie_id), film_results)
            + percentile(viewer_ranks.get(movie_id), viewer_results)
        ) / 2
        reasons = []
        if film_result:
            reasons.append(f"**Similar films:** {film_result['explanation']}")
        if viewer_result:
            reasons.append(f"**Similar viewers:** {viewer_result['explanation']}")
        if len(reasons) == 2:
            explanation = "Both methods support this recommendation. " + " ".join(reasons)
        else:
            explanation = "This film ranked highly in one method. " + " ".join(reasons)
        combined.append({
            "movie_id": movie_id,
            "rank_score": rank_score,
            "film_result": film_result,
            "viewer_result": viewer_result,
            "explanation": explanation,
        })

    combined.sort(key=lambda result: (result["rank_score"], result["movie_id"]))
    return combined[:top_n], neighbor_count


def build_recommendation_pool(
    method,
    user_ratings,
    movies,
    ratings_db_path,
    movie_stats,
    year_range,
    full_year_range,
    exclude_ids,
):
    if method == "Similar films":
        return content_recommendations(
            user_ratings,
            movies,
            movie_stats,
            year_range,
            full_year_range,
            top_n=RECOMMENDATION_POOL_SIZE,
            exclude_ids=exclude_ids,
        ), {"neighbor_count": None}
    if method == "Similar viewers":
        results, neighbor_count = collaborative_recommendations(
            user_ratings,
            ratings_db_path,
            movie_stats,
            movies,
            year_range,
            full_year_range,
            top_n=RECOMMENDATION_POOL_SIZE,
            exclude_ids=exclude_ids,
        )
        return results, {"neighbor_count": neighbor_count}

    results, neighbor_count = combined_recommendations(
        user_ratings,
        movies,
        ratings_db_path,
        movie_stats,
        year_range,
        full_year_range,
        top_n=RECOMMENDATION_POOL_SIZE,
        exclude_ids=exclude_ids,
    )
    return results, {"neighbor_count": neighbor_count}


def select_all_results(movie_ids):
    current = list(st.session_state.get("movie_selection", []))
    additions = [movie_id for movie_id in movie_ids if movie_id not in current]
    st.session_state["movie_selection"] = current + additions


def toggle_movie_selection(movie_id):
    selected = list(st.session_state.get("movie_selection", []))
    if movie_id in selected:
        selected.remove(movie_id)
    else:
        selected.append(movie_id)
    st.session_state["movie_selection"] = selected


def clear_selection():
    selected = list(st.session_state.get("movie_selection", []))
    st.session_state["movie_selection"] = []
    st.session_state.pop("recommendation_signature", None)
    st.session_state.pop("recommendation_results", None)
    st.session_state.pop("recommendation_pool", None)
    for movie_id in selected:
        st.session_state.pop(f"movie_rating_choice_v6_{movie_id}", None)


def record_recommendation_action(movie_id, action):
    status_by_action = {
        "already_seen": "seen_pending_rating",
        "want_another": "skipped",
        "chosen": "chosen",
    }
    save_movie_history(movie_id, status_by_action[action])

    notice_by_action = {
        "already_seen": "Marked as seen. Rate it below so future recommendations can learn from it.",
        "want_another": "Skipped. It will not count as a low rating.",
        "chosen": "Saved your choice. After watching it, rate it in the follow-up section.",
    }
    if action == "already_seen":
        st.session_state["inline_rating_movie_id"] = movie_id
        st.session_state.pop("recommendation_notice", None)
        return
    if action == "chosen":
        st.session_state["chosen_recommendation_movie_id"] = movie_id
        st.session_state.pop("recommendation_notice", None)
        return

    st.session_state["recommendation_notice"] = notice_by_action[action]

    saved = st.session_state.get("recommendation_results")
    if not saved:
        return
    method, visible, metadata = saved
    position = next(
        (index for index, result in enumerate(visible) if result["movie_id"] == movie_id),
        None,
    )
    if position is None:
        return

    updated_visible = list(visible)
    current_visible_ids = {result["movie_id"] for result in visible}
    history = load_movie_history()
    blocked_ids = set(history) | set(st.session_state.get("user_ratings", {}))
    pool = st.session_state.get("recommendation_pool", [])
    replacement = next(
        (
            result for result in pool
            if result["movie_id"] not in blocked_ids
            and result["movie_id"] not in current_visible_ids
        ),
        None,
    )
    if replacement is None:
        updated_visible.pop(position)
    else:
        updated_visible[position] = replacement
    st.session_state["recommendation_results"] = (method, updated_visible, metadata)


def save_followup_rating(movie_id):
    rating = float(st.session_state[f"followup_rating_choice_v5_{movie_id}"])
    save_movie_history(movie_id, "rated", rating)
    st.session_state.setdefault("user_ratings", {})[movie_id] = rating
    st.session_state.pop("recommendation_signature", None)
    st.session_state.pop("recommendation_results", None)
    st.session_state.pop("recommendation_pool", None)
    st.session_state["feedback_notice"] = "Rating saved. Future recommendations will use it."


def save_inline_rating(movie_id):
    rating = st.session_state.get(f"inline_rating_choice_{movie_id}")
    if rating is None:
        return
    rating = float(rating)
    save_movie_history(movie_id, "rated", rating)
    st.session_state.setdefault("user_ratings", {})[movie_id] = rating
    st.session_state.pop("inline_rating_movie_id", None)
    st.session_state["auto_refresh_recommendations"] = True


def render_pending_reviews(history, movies):
    inline_movie_id = st.session_state.get("inline_rating_movie_id")
    chosen_movie_id = st.session_state.get("chosen_recommendation_movie_id")
    pending = [
        (movie_id, record)
        for movie_id, record in history.items()
        if record["status"] in {"seen_pending_rating", "chosen"}
        and movie_id in movies
        and movie_id != inline_movie_id
        and movie_id != chosen_movie_id
    ]
    if not pending:
        return

    st.subheader("Follow up on your films")
    for movie_id, record in pending:
        movie = movies[movie_id]
        with st.container(border=True):
            st.markdown(f"**{movie['display_title']}**")
            if record["status"] == "chosen":
                st.caption("You chose this film. After watching it, mark that you watched it and rate it here.")
                watched = st.checkbox("I have watched this film", key=f"followup_watched_{movie_id}")
            else:
                st.caption("You marked this film as already seen. Add a rating to improve future recommendations.")
                watched = True

            if watched:
                st.caption("0.5 = disliked · 5 = loved it")
                st.pills(
                    "Choose your rating",
                    options=RATING_OPTIONS,
                    format_func=format_rating,
                    selection_mode="single",
                    default=3.0,
                    required=True,
                    key=f"followup_rating_choice_v5_{movie_id}",
                    width="stretch",
                    label_visibility="collapsed",
                )
                st.button(
                    "Save film rating",
                    key=f"save_followup_{movie_id}",
                    type="primary",
                    on_click=save_followup_rating,
                    args=(movie_id,),
                )


def render_saved_ratings(history, movies):
    saved_ratings = [
        (movie_id, record["rating"])
        for movie_id, record in history.items()
        if record["rating"] is not None and movie_id in movies
    ]
    saved_ratings.sort(key=lambda item: movie_label(movies[item[0]]).casefold())

    with st.expander(f"Manage saved ratings ({len(saved_ratings)})"):
        if not saved_ratings:
            st.caption("You have no saved ratings to remove.")
            return

        pending_movie_ids = st.session_state.get("pending_rating_removal", [])
        if isinstance(pending_movie_ids, int):
            pending_movie_ids = [pending_movie_ids]
            st.session_state["pending_rating_removal"] = pending_movie_ids

        selected_movie_ids = st.multiselect(
            "Choose saved films",
            options=[movie_id for movie_id, _ in saved_ratings],
            format_func=lambda movie_id: (
                f"{movie_label(movies[movie_id])} · "
                f"{format_rating(dict(saved_ratings)[movie_id])}/5"
            ),
            key="saved_rating_selection",
            placeholder="Search and select saved films",
            disabled=bool(pending_movie_ids),
        )
        select_col, clear_col = st.columns(2)
        with select_col:
            st.button(
                "Select all",
                key="select_all_saved_ratings_button",
                on_click=select_all_saved_ratings,
                args=([movie_id for movie_id, _ in saved_ratings],),
                disabled=bool(pending_movie_ids),
                width="stretch",
            )
        with clear_col:
            st.button(
                "Clear selection",
                key="clear_saved_rating_selection_button",
                on_click=clear_saved_rating_selection,
                disabled=bool(pending_movie_ids) or not selected_movie_ids,
                width="stretch",
            )
        st.button(
            "Remove selected ratings",
            key="request_rating_removal_button",
            on_click=request_rating_removal,
            args=(selected_movie_ids,),
            disabled=bool(pending_movie_ids) or not selected_movie_ids,
            width="stretch",
        )

        pending_movie_ids = st.session_state.get("pending_rating_removal", [])
        if isinstance(pending_movie_ids, int):
            pending_movie_ids = [pending_movie_ids]
        pending_movie_ids = [movie_id for movie_id in pending_movie_ids if movie_id in movies]
        if pending_movie_ids:
            if len(pending_movie_ids) == 1:
                title = movie_label(movies[pending_movie_ids[0]])
                warning = (
                    f"Remove the saved rating and viewing status for **{title}**? "
                    "The film may appear in recommendations again."
                )
            else:
                warning = (
                    f"Remove the saved ratings and viewing statuses for "
                    f"**{len(pending_movie_ids)} films**? They may appear in recommendations again."
                )
            st.warning(warning)
            confirm_col, cancel_col = st.columns(2)
            with confirm_col:
                st.button(
                    "Yes, remove selected",
                    key="confirm_rating_removal_button",
                    type="primary",
                    on_click=remove_movie_rating,
                    args=(pending_movie_ids,),
                    width="stretch",
                )
            with cancel_col:
                st.button(
                    "Keep rating",
                    key="cancel_rating_removal_button",
                    on_click=cancel_rating_removal,
                    width="stretch",
                )


def render_app():
    st.set_page_config(page_title="MOVIEMATCH", page_icon="🎬", layout="wide")
    st.markdown(
        """
        <style>
        .stApp, .stApp * { direction: ltr !important; }
        div[data-testid="stSlider"] {
            direction: rtl !important;
        }
        div[data-testid="stSlider"] [data-testid="stWidgetLabel"] p {
            font-size: 14px !important;
            margin-bottom: 0.1rem !important;
        }
        div[data-testid="stSlider"] [data-rac][data-orientation="horizontal"]:not([role="group"]) {
            position: relative !important;
            background: transparent !important;
            background-image: none !important;
        }
        div[data-testid="stSlider"] [data-rac][data-orientation="horizontal"]:not([role="group"])::before {
            content: "";
            position: absolute;
            left: 0;
            right: 0;
            top: 50%;
            height: 3px;
            border-radius: 999px;
            transform: translateY(-50%);
            background: #B94700;
            pointer-events: none;
            z-index: 0;
        }
        div[data-testid="stSlider"] [data-rac][data-orientation="horizontal"]:not([role="group"]) > div:first-child {
            background: transparent !important;
            background-image: none !important;
        }
        div[data-testid="stSlider"] [data-rac]:has(input[type="range"]) {
            z-index: 1 !important;
        }
        div[data-testid="stSlider"] [data-testid="stSliderThumbValue"] {
            color: #B94700 !important;
            font-size: 14px !important;
            font-weight: 500 !important;
        }
        div[data-testid="stSlider"] [data-rac]:has(input[aria-label$="start"]) > [data-testid="stSliderThumbValue"] {
            top: 1.2em !important;
        }
        div[data-testid="stSlider"] [data-rac]:has(input[aria-label$="end"]) > [data-testid="stSliderThumbValue"] {
            top: -1.8em !important;
        }
        div[data-testid="stSlider"] [data-testid="stSliderTickBar"] { opacity: 0 !important; }
        div[data-testid="stSlider"] { padding-bottom: 1.4rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("<h1 style='text-align:center'>MOVIEMATCH</h1>", unsafe_allow_html=True)
    if not (DATA_DIR / "movies.csv").exists():
        st.error(
            "The movie catalog is missing. Download and extract the official MovieLens 32M archive first."
        )
        st.stop()
    if not RATINGS_DB.exists():
        st.error(
            "The full ratings index has not been prepared. From the project folder, run "
            "`python prepare_full_data.py` once. It builds an indexed local copy from `ratings.csv`."
        )
        st.stop()

    movies, movie_stats, popular_ids, _dataset_info = load_dataset()
    history = load_movie_history()
    saved_ratings = {
        movie_id: record["rating"]
        for movie_id, record in history.items()
        if record["rating"] is not None
    }
    if "user_ratings" not in st.session_state:
        st.session_state["user_ratings"] = saved_ratings
    else:
        st.session_state["user_ratings"].update(saved_ratings)
    default_movie_ids = starter_movie_ids(popular_ids, movies)
    if "movie_selection" not in st.session_state:
        st.session_state["movie_selection"] = default_movie_ids
    elif st.session_state["movie_selection"] == popular_ids[:5]:
        # Upgrade the earlier five-title starter list when the app is hot-reloaded.
        st.session_state["movie_selection"] = default_movie_ids

    years = [movie["year"] for movie in movies.values() if movie["year"] is not None]
    full_year_range = (min(years), max(years))

    st.subheader("Rate films you know")
    st.caption("Choose as many films as you like. Rate at least five to get recommendations.")
    st.caption("Your ratings and choices are saved locally on this computer in a single-profile prototype.")

    search_query = st.text_input(
        "Search by film title or release year",
        placeholder="Type a title or a year, such as The Matrix or 2023",
        key="film_search",
        live=True,
    )
    query = search_query.casefold().strip()
    if query:
        matching_ids = [
            movie_id
            for movie_id, movie in movies.items()
            if query in movie["title"].casefold()
            or (movie["year"] is not None and query in str(movie["year"]))
        ]
        matching_ids.sort(
            key=lambda movie_id: (
                -movie_stats.get(movie_id, {}).get("count", 0),
                movie_label(movies[movie_id]).casefold(),
            )
        )
        st.caption(
            f"All {len(matching_ids):,} matches are available below. Results update while you type, "
            "and your search stays in place while you select films."
        )
    else:
        matching_ids = default_movie_ids
        st.caption("The 10 starter films are shown below. Search results update as you type a title or year.")

    if matching_ids:
        selected_set = set(st.session_state["movie_selection"])
        suggestions = matching_ids[:12]
        st.caption("Matching films appear as you type. Click a title to add it; the search stays in place.")
        for start in range(0, len(suggestions), 2):
            suggestion_columns = st.columns(2)
            for column, movie_id in zip(suggestion_columns, suggestions[start : start + 2]):
                prefix = "✓ " if movie_id in selected_set else "+ "
                with column:
                    st.button(
                        prefix + movie_label(movies[movie_id]),
                        key=f"search_suggestion_{movie_id}",
                        on_click=toggle_movie_selection,
                        args=(movie_id,),
                        type="secondary" if movie_id in selected_set else "tertiary",
                        width="stretch",
                    )
        if len(matching_ids) > len(suggestions):
            st.caption(
                f"Showing the 12 most popular matches out of {len(matching_ids):,}. "
                "Use the selector below to browse all matches, or select all results."
            )
    else:
        st.info("No films match that title or year. Try a shorter search.")

    action_left, action_right = st.columns(2)
    with action_left:
        st.button(
            "Select all results",
            icon=":material/done_all:",
            on_click=select_all_results,
            args=(tuple(matching_ids),),
            disabled=not matching_ids,
            width="stretch",
        )
    with action_right:
        st.button(
            "CLEAR ALL",
            icon=":material/delete_sweep:",
            on_click=clear_selection,
            disabled=not st.session_state["movie_selection"],
            width="stretch",
        )
    st.caption(
        "CLEAR ALL removes every selected film at once. Saved ratings remain in this computer's local profile."
    )

    selected_before_widget = list(st.session_state["movie_selection"])
    movie_options = list(dict.fromkeys(selected_before_widget + matching_ids))
    selected_movie_ids = st.multiselect(
        "Matching films — select as many as you want",
        options=movie_options,
        format_func=lambda movie_id: movie_label(movies[movie_id]),
        key="movie_selection",
        placeholder="Search above, then select one or more matching films",
    )

    if selected_movie_ids:
        with st.form("rating_form", border=False):
            for movie_id in selected_movie_ids:
                movie = movies[movie_id]
                with st.container(border=True):
                    st.markdown(f"**{movie['display_title']}**")
                    details = []
                    if movie["year"] is not None:
                        details.append(str(movie["year"]))
                    if movie["genres"]:
                        details.append(", ".join(movie["genres"]))
                    st.caption(" · ".join(details) or "Genre information unavailable")
                    current = float(st.session_state["user_ratings"].get(movie_id, 3.0))
                    st.markdown("**Your rating**")
                    st.caption("0.5 = disliked · 5 = loved it")
                    st.pills(
                        "Choose a rating",
                        options=RATING_OPTIONS,
                        format_func=format_rating,
                        selection_mode="single",
                        default=current,
                        required=True,
                        key=f"movie_rating_choice_v6_{movie_id}",
                        width="stretch",
                        label_visibility="collapsed",
                    )
            submitted = st.form_submit_button(
                "Save ratings",
                type="primary",
                icon=":material/check:",
            )
        if submitted:
            for movie_id in selected_movie_ids:
                rating = float(st.session_state[f"movie_rating_choice_v6_{movie_id}"])
                st.session_state["user_ratings"][movie_id] = rating
                save_movie_history(movie_id, "rated", rating)
            st.toast("Ratings saved", icon=":material/check_circle:")
            st.session_state.pop("recommendation_signature", None)
            st.session_state.pop("recommendation_results", None)
            st.session_state.pop("recommendation_pool", None)

    history = load_movie_history()
    active_ratings = dict(st.session_state["user_ratings"])
    unsaved_count = sum(movie_id not in active_ratings for movie_id in selected_movie_ids)
    if unsaved_count:
        st.caption(f"Save ratings for {unsaved_count} newly selected film(s) to include them.")

    feedback_notice = st.session_state.pop("feedback_notice", None)
    if feedback_notice:
        st.success(feedback_notice)
    recommendation_notice = st.session_state.pop("recommendation_notice", None)
    if recommendation_notice:
        st.info(recommendation_notice)
    render_saved_ratings(history, movies)
    render_pending_reviews(history, movies)

    if len(active_ratings) < MIN_RATINGS:
        st.info(f"Save at least {MIN_RATINGS} film ratings to see recommendations.")
        st.stop()

    min_year, max_year = full_year_range
    default_year_range = (max(min_year, 1990), max_year)
    with st.container(key="release-year-range"):
        year_range = st.slider(
            "Release-year range for recommendations",
            min_value=min_year,
            max_value=max_year,
            value=default_year_range,
            step=1,
            key="release_year_range",
        )
    method = st.segmented_control(
        "Recommendation method",
        options=["Similar films", "Similar viewers", "Both methods"],
        default="Similar films",
        key="recommendation_method",
    )
    if method == "Similar films":
        st.caption(
            "Ranks unseen films by genre overlap with films you rated highly, with a small penalty for overlap with films you disliked."
        )
    elif method == "Similar viewers":
        st.caption(
            "Finds up to 50 viewers who rated at least two of the same films similarly, then uses their ratings to estimate unseen films."
        )
    else:
        st.caption(
            "Combines both methods by averaging their relative rank positions among their top 100 candidates. Films ranked highly by both are favored."
        )

    request_signature = (
        APP_ALGORITHM_VERSION,
        tuple(sorted(active_ratings.items())),
        tuple(year_range),
        method,
    )
    find_recommendations = st.button(
        "Find my recommendations",
        type="primary",
        icon=":material/auto_awesome:",
    )
    if find_recommendations:
        st.session_state.pop("chosen_recommendation_movie_id", None)
    chosen_movie_id = st.session_state.get("chosen_recommendation_movie_id")
    if chosen_movie_id in movies:
        st.success("Enjoy the movie!")
        st.stop()

    auto_refresh_recommendations = st.session_state.pop(
        "auto_refresh_recommendations", False
    )
    if find_recommendations or auto_refresh_recommendations:
        if find_recommendations:
            with st.status("Matching your taste with the catalog…", expanded=False) as status:
                candidate_pool, metadata = build_recommendation_pool(
                    method,
                    active_ratings,
                    movies,
                    RATINGS_DB,
                    movie_stats,
                    year_range,
                    full_year_range,
                    set(history),
                )
                status.update(label="Recommendations are ready", state="complete", expanded=False)
        else:
            candidate_pool, metadata = build_recommendation_pool(
                method,
                active_ratings,
                movies,
                RATINGS_DB,
                movie_stats,
                year_range,
                full_year_range,
                set(history),
            )
        st.session_state["recommendation_signature"] = request_signature
        st.session_state["recommendation_pool"] = candidate_pool
        st.session_state["recommendation_results"] = (method, candidate_pool[:3], metadata)

    if st.session_state.get("recommendation_signature") != request_signature:
        st.caption("Your ratings, year range, or method changed. Select ‘Find my recommendations’ to refresh the results.")
        if st.session_state.get("inline_rating_movie_id") is None:
            st.stop()

    saved = st.session_state.get("recommendation_results")
    if not saved:
        st.stop()
    selected_method, recommendations, metadata = saved
    if not recommendations:
        st.warning("No films matched this method and year range. Expand the year range or rate more films.", title="No recommendations found")
        st.stop()

    st.subheader("Your recommendations")
    st.caption(f"Method: {selected_method} · Release years: {year_range[0]}–{year_range[1]}")
    if metadata["neighbor_count"] is not None:
        st.caption(f"The method found {metadata['neighbor_count']} similar viewers in the full dataset.")

    for recommendation in recommendations:
        movie_id = recommendation["movie_id"]
        inline_rating_active = st.session_state.get("inline_rating_movie_id") is not None
        movie = movies[movie_id]
        stats = movie_stats.get(movie_id, {"average": 0, "count": 0})
        with st.container(border=True):
            st.subheader(movie["display_title"])
            details = []
            if movie["year"] is not None:
                details.append(str(movie["year"]))
            if movie["genres"]:
                details.append(", ".join(movie["genres"]))
            st.caption(" · ".join(details) or "Genre information unavailable")

            viewer_result = recommendation if selected_method == "Similar viewers" else None
            if selected_method == "Both methods":
                viewer_result = recommendation["viewer_result"]
            if viewer_result:
                st.metric("Similar-viewer estimate", f"{format_rating(viewer_result['score'])}/5")
                st.caption(
                    f"Full-dataset average: {stats['average']:.1f}/5 from {stats['count']:,} ratings. "
                    "This estimate is not a guarantee of your rating."
                )
            st.write("**Why it fits your taste**")
            st.write(recommendation["explanation"])
            seen_col, another_col, chosen_col = st.columns(3)
            with seen_col:
                st.button(
                    "Already seen",
                    key=f"recommendation_seen_{movie_id}",
                    on_click=record_recommendation_action,
                    args=(movie_id, "already_seen"),
                    disabled=inline_rating_active,
                    width="stretch",
                )
            with another_col:
                st.button(
                    "Show me another",
                    key=f"recommendation_another_{movie_id}",
                    on_click=record_recommendation_action,
                    args=(movie_id, "want_another"),
                    disabled=inline_rating_active,
                    width="stretch",
                )
            with chosen_col:
                st.button(
                    "I chose this film",
                    key=f"recommendation_chosen_{movie_id}",
                    on_click=record_recommendation_action,
                    args=(movie_id, "chosen"),
                    disabled=inline_rating_active,
                    width="stretch",
                )

            if st.session_state.get("inline_rating_movie_id") == movie_id:
                st.markdown("**How did you like this film?**")
                st.caption("0.5 = disliked · 5 = loved it")
                st.pills(
                    "Choose a rating",
                    options=RATING_OPTIONS,
                    format_func=format_rating,
                    selection_mode="single",
                    required=True,
                    key=f"inline_rating_choice_{movie_id}",
                    on_change=save_inline_rating,
                    args=(movie_id,),
                    width="stretch",
                    label_visibility="collapsed",
                )

    st.caption(
        "MovieLens ratings were collected through October 2023. Film ratings, choices, and skips are saved locally on this computer; this prototype has one shared local profile and no login."
    )


if __name__ == "__main__":
    render_app()
