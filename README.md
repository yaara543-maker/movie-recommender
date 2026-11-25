# MOVIEMATCH — Movie Recommendation System

**Course:** Topics in Applications of Computer Science (Mini Projects)  
**Team:** Yaara Even; Liraz Iluz

## 1. Introduction

MOVIEMATCH is a local web application that recommends films from a viewer’s ratings. The viewer rates films they know, chooses a recommendation method and a release-year range, and receives up to three recommendations with explanations.

The interface is built with Python and Streamlit. The recommendation methods use the MovieLens 32M dataset from GroupLens Research. MovieLens 32M contains 32,000,204 ratings by 200,948 users for 87,585 films. The ratings were collected through October 12, 2023; this is a fixed dataset, not a live feed. [Dataset page](https://grouplens.org/datasets/movielens/32m/) · [Official dataset README](https://files.grouplens.org/datasets/movielens/ml-32m-README.html)

## 2. System Characterization

### Purpose and inputs

The system builds a temporary taste profile from the viewer’s ratings. At least five rated films are required before recommendations can be requested. Ratings range from 0.5 to 5.0 in half-star increments. A new rating starts at 3; a previously saved rating is restored when that film is selected again.

The viewer can search by film title or release year, select any number of films, set a release-year range, and choose one of three methods. The output is up to three unseen films, with a short reason for each recommendation.

### Data used

- ratings.csv supplies the community ratings used by the similar-viewer method and by catalog averages.
- movies.csv supplies film titles, release years, and genres.
- tags.csv is included in the original archive but is not used by the current algorithms. Recommendations are based on genres and ratings, not tags.
- prepare_full_data.py builds an indexed SQLite database, ratings-full.sqlite3, so the app can query the full ratings set without loading all 32 million rows into memory on every page refresh.
- movie_history.sqlite3 stores ratings and film choices entered in this local installation. It is one shared local profile; there is no login or separate profile per person.

The full dataset is a snapshot ending in October 2023. It does not automatically receive newer ratings or films. GroupLens asks users to follow the dataset’s usage terms and does not generally permit public redistribution. For that reason, the dataset and generated database are excluded from this project package and should be obtained separately from the official source.

### Recommendation methods

**Similar films — content-based.** The app represents each film by its genres. Genres from films rated 4 or higher contribute positively; genres from films rated 2 or lower contribute a negative penalty. The score is the normalized positive genre overlap minus 0.35 times the normalized negative overlap. The 0.35 is a project heuristic, not a standard constant or a value proven optimal by an evaluation. When scores tie, the catalog average rating is used as a tie-breaker. The explanation names up to two highly rated films with shared genres.

**Similar viewers — user-based collaborative filtering.** For each MovieLens user who rated at least two films also rated by the app user, the app compares the two rating patterns over those shared films. It subtracts each person’s mean rating over the overlap and computes cosine similarity; on these centered vectors, this is Pearson correlation. Similarity is reduced when based on only a few shared films, and the app keeps up to 50 positive-similarity neighbors. Candidate estimates begin at each film’s full-catalog average and are adjusted by the neighbors’ similarity-weighted rating deviations. Estimates are limited to the 0.5–5.0 scale. This is a neighborhood-based algorithm; the project does not train a neural network or language model.

**Both methods — hybrid ranking.** Each method first ranks up to 100 candidates. The app converts a film’s position in each list to a relative rank, assigns the worst relative rank if the film is absent from one list, and averages the two relative ranks equally. The films with the best combined positions are shown first. This combines the two lists; it does not mean that one method supplies a fixed percentage of the final score.

### Scope and limitations

This is a single-computer prototype with one shared local history and no user accounts. The data snapshot ends in 2023. Tags and film runtime are not used by the current app. The recommendation formulas are transparent heuristics, but the project has not yet reported a formal offline accuracy evaluation such as a held-out test set, RMSE, or Precision@K. Therefore, the recommendations should be described as algorithmic estimates, not guaranteed predictions.

## 3. System Interface

The page is organized as one flow:

1. The viewer searches for a film by title or year. Matching titles appear while typing, and selecting a title does not clear the search.
2. Ten popular starter films are preselected: five released after 2018, three from 2000–2018, and two from 1990–1999. The viewer may add other films, select all current results, or use **CLEAR ALL** to clear the selection. Clearing the selection does not erase saved ratings.
3. Each selected film shows its title, year, genres, and a rating control. Existing ratings are restored; new ratings start at 3. **Save ratings** stores the selected ratings.
4. Once at least five films are rated, the viewer chooses a release-year range and one recommendation method, then selects **Find my recommendations**.
5. Each recommendation includes an explanation and three actions:
   - **Already seen** opens a rating control under that recommendation. Choosing a rating saves it and refreshes the recommendations.
   - **Show me another** skips that film and substitutes the next available candidate. A skip is not treated as a low rating.
   - **I chose this film** records the choice and displays “Enjoy the movie!” instead of continuing to suggest films. The viewer can rate it later in the follow-up section.

## 4. Usage Description

### Requirements

- Windows and Python 3.
- Internet access for installing Streamlit and obtaining MovieLens 32M, unless the archive is already available locally.
- Free disk space for the 239 MB archive, extracted CSV files, and the generated SQLite index. The prepared ratings database is about 1.05 GB.

### First-time setup on Windows

Open this project folder in Visual Studio Code. Choose **Terminal → New Terminal** and run each command separately:

~~~powershell
py -m venv .venv
~~~

Creates a separate Python environment for this project.

~~~powershell
.\.venv\Scripts\Activate.ps1
~~~

Activates that environment in PowerShell.

~~~powershell
python -m pip install -r requirements.txt
~~~

Installs the packages listed for the project, including Streamlit.

Download the official ml-32m.zip archive from the [MovieLens 32M page](https://grouplens.org/datasets/movielens/32m/) and place it at data/ml-32m.zip. Then run:

~~~powershell
python download_data.py
~~~

Extracts the archive into the project’s data folder. It leaves existing extracted data unchanged and stops rather than overwriting a non-empty partial folder.

~~~powershell
python prepare_full_data.py
~~~

Reads the full ratings.csv file and creates the indexed ratings-full.sqlite3 database. This step runs once and may take several minutes.

~~~powershell
python -m streamlit run app.py
~~~

Starts the local website. Open the address printed in the terminal (usually http://localhost:8501). If another Streamlit app is using that port, Streamlit may print a different port. Keep the terminal open while using the site; press **Ctrl+C** in that terminal to stop it.

The app expects movies.csv and ratings-full.sqlite3 under data/ml-32m/. It also supports the nested data/ml-32m/ml-32m/ folder produced by the official archive.

### Project files

- app.py — interface, local history, and all three recommendation methods.
- download_data.py — obtains or extracts the official archive without overwriting existing files.
- prepare_full_data.py — builds the indexed database from all ratings.
- prepare_data.py — older experiment helper that creates a 5,000-user sample; it is not needed by the final app.
- requirements.txt — Python package requirements.
- data/ — MovieLens source files and generated database; excluded from the project ZIP and Git.
- movie_history.sqlite3 — local user history; created automatically and excluded from the project ZIP and Git.

### Screenshots to add before final submission

The course instructions request screenshots as part of the system usage description. Add screenshots of: (1) title/year search and film rating, (2) year-range and method selection, and (3) recommendation explanations and the three actions. Save them in a docs/screenshots/ folder and embed them here before submitting the final GitHub repository. Make sure screenshots do not expose personal information.

## 5. Summary and Conclusions

MOVIEMATCH demonstrates an end-to-end recommendation system: it collects a viewer’s ratings, applies content-based and user-based collaborative-filtering methods, optionally combines their rankings, and explains its suggestions. The current implementation favors an understandable first version over a claim of measured predictive accuracy.

A useful next research step is to evaluate the three methods on held-out MovieLens ratings and compare their prediction or ranking quality. Other future improvements could include separate user profiles, newer data, and tag-based features. These are future extensions, not features of the current version.

## References

1. GroupLens Research. *MovieLens 32M Dataset*. https://grouplens.org/datasets/movielens/32m/
2. GroupLens Research. *MovieLens 32M README*. https://files.grouplens.org/datasets/movielens/ml-32m-README.html
3. Adomavicius, G., & Tuzhilin, A. (2005). “Toward the Next Generation of Recommender Systems: A Survey of the State-of-the-Art and Possible Extensions.” *IEEE Transactions on Knowledge and Data Engineering*, 17(6), 734–749. https://doi.org/10.1109/TKDE.2005.99
4. Resnick, P., Iacovou, N., Suchak, M., Bergstrom, P., & Riedl, J. (1994). “GroupLens: An Open Architecture for Collaborative Filtering of Netnews.” *Proceedings of CSCW ’94*, 175–186. https://doi.org/10.1145/192844.192905
5. Streamlit. *Streamlit Documentation*. https://docs.streamlit.io/
