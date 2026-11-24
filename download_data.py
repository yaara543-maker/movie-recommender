"""Download and unpack the official MovieLens 32M dataset."""

from pathlib import Path
import shutil
import tempfile
from urllib.request import urlretrieve
from zipfile import ZipFile


ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data" / "ml-32m"
ARCHIVE = ROOT / "data" / "ml-32m.zip"
URL = "https://files.grouplens.org/datasets/movielens/ml-32m.zip"


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    possible_data_folders = [DATA_DIR, DATA_DIR / "ml-32m"]
    for folder in possible_data_folders:
        if (folder / "movies.csv").exists() and (folder / "ratings.csv").exists():
            print(f"The full dataset is already unpacked in {folder}; leaving those files unchanged.")
            return
    if not ARCHIVE.exists():
        print("Downloading MovieLens 32M from the official GroupLens server (about 239 MB)...")
        # Keep an interrupted download in a temporary folder, not as a broken
        # archive in the project. The permanent archive is created only after
        # the download finishes successfully.
        with tempfile.TemporaryDirectory() as temporary_folder:
            temporary_archive = Path(temporary_folder) / "ml-32m.zip"
            urlretrieve(URL, temporary_archive)
            shutil.copyfile(temporary_archive, ARCHIVE)
    else:
        print("Using the dataset archive already in the data folder.")

    existing_data_files = list(DATA_DIR.iterdir())
    if existing_data_files:
        raise FileExistsError(
            f"{DATA_DIR} already contains files, so the script will not overwrite them. "
            "Please review that folder before trying again."
        )
    print("Unpacking the archive. This can take a few minutes and needs extra disk space.")
    # The official archive already contains a top-level "ml-32m" folder.
    # Extract into its parent so files land at data/ml-32m/*.csv, which is
    # the location expected by app.py and prepare_data.py.
    with ZipFile(ARCHIVE) as archive:
        archive.extractall(DATA_DIR.parent)
    print(f"Dataset files are ready in: {DATA_DIR}")


if __name__ == "__main__":
    main()
