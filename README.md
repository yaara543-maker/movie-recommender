# MOVIEMATCH Research Project

**Course:** Topics in Applications of Computer Science (Mini Projects)  
**Team:** Yaara Even and Liraz Iluz

## 1. Introduction

MOVIEMATCH is a movie recommendation prototype built with Python and Streamlit. The research part of the project asks which similarity measure works best inside a user-based collaborative-filtering recommender. The system already offers content-based recommendations and a hybrid ranking as additional app options, but the experiment below focuses on the similar-viewers method because that was the research question raised by the instructor.

The experiment uses MovieLens 32M, a fixed dataset of 32,000,204 ratings by 200,948 users for 87,585 movies. The ratings were collected through October 12, 2023. This is a stable research dataset, not a live feed. [Official dataset page](https://grouplens.org/datasets/movielens/32m/) · [Official dataset README](https://files.grouplens.org/datasets/movielens/ml-32m-README.html)

## 2. Algorithms and Methods

### User-based collaborative filtering

The app uses user-based k-nearest-neighbors collaborative filtering, or User-kNN. It finds other users who rated at least two of the same movies, compares their rating patterns, and uses the closest users to estimate ratings for movies the target user has not rated. The current implementation centers each user's ratings by subtracting their mean, then computes cosine similarity. Cosine on these centered ratings is equivalent to Pearson correlation. It reduces similarity when only a few movies overlap using `n / (n + 5)`, then keeps up to 50 positive-similarity neighbors.

If the centered cosine is zero, the current app applies a project-specific fallback based on the root mean squared difference, `1 / (1 + RMSE)`. The candidate estimate starts from the movie's average rating in the reference data and adds a similarity-weighted adjustment based on neighbors' ratings. This is a neighborhood method, not a neural network.

### Similarity measures compared

The experiment keeps the User-kNN prediction procedure fixed and compares three ways to measure similarity:

- **Pearson with the app's RMSE fallback.** This is the current app method. It compares rating patterns after adjusting for each user's average rating.
- **Raw cosine.** It computes cosine similarity directly from the original ratings, without subtracting each user's average.
- **MSD similarity.** It measures the average squared difference between ratings on shared movies and converts it to similarity with `1 / (1 + MSD)`.

The three methods use the same minimum overlap of two movies, the same `n / (n + 5)` shrinkage, the same limit of 50 neighbors, and the same rating-estimation formula. These measures are established options for collaborative filtering. Pearson is a mean-centered cosine measure. [Surprise similarity documentation](https://surprise.readthedocs.io/en/stable/similarities.html)

### Other app methods

**Similar films** is content-based. It compares the genres of films the viewer rated with candidate films. High ratings support matching genres, while low ratings reduce their score. The current implementation uses genres, not tags.

**Both methods** combines the similar-films and similar-viewers lists. Each method ranks up to 100 candidates. The app averages each film's relative rank in the two lists, giving the methods equal weight. A film missing from one list receives the last position for that list. Films ranked highly by both methods are favored.

These app options were not compared in the experiment. The experiment focuses on similarity measures inside the similar-viewers method.

## 3. Experimental Design

- **Dataset:** MovieLens 32M, using the prepared full ratings database.
- **Evaluation users:** 200 real users sampled reproducibly from the full dataset with random seed 42. The target users and all their ratings were excluded from the neighbor pool and movie averages.
- **Profile and test split:** For each target user, ratings were shuffled with the fixed seed. 80% were used as the known profile and 20% were held out for evaluation.
- **Relevant movies:** A held-out rating of 4.0 or higher counted as a relevant recommendation.
- **Recommendation list:** Each method ranked candidates and returned its top three movies.
- **Metrics:** NDCG@3 measured whether held-out liked movies appeared near the top. Precision@3 measured the share of the three recommendations that had a held-out rating of at least 4.0. We report user-level 95% bootstrap confidence intervals with 2,000 resamples. Paired differences in NDCG@3 compare each alternative against the current app method.
- **Shared settings:** Minimum overlap 2, neighbor limit 50, and shrinkage `n / (n + 5)` for every method.

This is an offline evaluation. It tests whether recommendations recover ratings that were hidden from the system. A movie without a held-out rating is unknown, not necessarily disliked.

## 4. Results

The experiment evaluated 200 users. 199 had at least one relevant held-out rating for NDCG@3. Higher values are better.

| Similarity method | Mean NDCG@3 | 95% interval | Mean Precision@3 | 95% interval |
|---|---:|---:|---:|---:|
| Pearson with RMSE fallback, current app | 0.039836 | 0.023020–0.059319 | 0.033333 | 0.018333–0.051667 |
| Raw cosine | **0.056400** | 0.034250–0.082957 | **0.046667** | 0.030000–0.066667 |
| MSD | 0.012970 | 0.003537–0.024761 | 0.010000 | 0.003333–0.018333 |

Paired NDCG@3 differences against the current app method:

| Comparison | Mean difference | 95% interval | Interpretation |
|---|---:|---:|---|
| Raw cosine minus current app method | +0.016563 | −0.001488–+0.036355 | The interval includes zero, so this sample does not establish a clear advantage for raw cosine. |
| MSD minus current app method | −0.026866 | −0.042559–−0.013335 | MSD scored lower in this sample. |

Raw cosine had the highest average score, but its paired confidence interval includes zero. Therefore, the experiment does not show a clear winner between raw cosine and the current Pearson-based method. MSD scored lower. The detailed per-user scores and experiment settings are saved under `results/`.

## 5. Conclusions

On this 200-user sample, raw cosine had the highest point estimate, while the difference from the current app method was not clear within the paired confidence interval. MSD performed worse. The result does not justify claiming that Pearson is the most accurate method, nor does it show that raw cosine is definitively better.

The app currently keeps its Pearson-based method because centering reduces the effect of users who tend to give consistently high or low ratings. This is a design choice supported by interpretability, not a demonstrated accuracy victory. A larger evaluation sample could clarify the small difference between Pearson and raw cosine. The conclusion applies to this dataset, split, and metric. It is not a universal ranking of similarity methods.

### Limitations

The experiment used 200 target users rather than all 200,948 users. The per-user split was random, not chronological. MovieLens contains ratings users chose to submit, so an unobserved movie cannot be assumed to be disliked. The evaluation compares similarity measures within User-kNN. It does not compare User-kNN with item-based collaborative filtering or matrix factorization.

## References

1. GroupLens Research. [MovieLens 32M Dataset](https://grouplens.org/datasets/movielens/32m/).
2. GroupLens Research. [MovieLens 32M README](https://files.grouplens.org/datasets/movielens/ml-32m-README.html).
3. Surprise. [Similarity measures for collaborative filtering](https://surprise.readthedocs.io/en/stable/similarities.html).
4. Breese, J. S., Heckerman, D., and Kadie, C. (1998). [Empirical Analysis of Predictive Algorithms for Collaborative Filtering](https://www.microsoft.com/en-us/research/publication/empirical-analysis-of-predictive-algorithms-for-collaborative-filtering/).

## Reproducing the project

The full data archive and generated SQLite database are excluded from GitHub to keep the repository small. Download `ml-32m.zip` from the official MovieLens 32M page, place it in `data/`, then run `download_data.py` and `prepare_full_data.py` once. The archive's license permits redistribution under its conditions. The project does not upload the large data files to GitHub.

To run the app from the project folder in PowerShell:

~~~powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run app.py
~~~

The first command activates the project's virtual environment. The second starts the local Streamlit app. Keep the terminal open while using the site.

To reproduce the experiment:

~~~powershell
python evaluate_similarity.py --users 200 --seed 42
~~~

This command evaluates 200 users and writes the summary, per-user results, paired comparisons, and setup details to `results/`.
