
"""Build the bundled patent database on first application startup."""

from pathlib import Path
from tempfile import TemporaryDirectory

from src.patent_database import PatentDatabase
from src.patent_storage import PatentStorage


BUNDLED_PATENTS = (
    ("patents", "US9692528B2", "target"),
    ("prior_art", "US20090232251A1", "prior_art"),
    ("prior_art", "US20100158088A1", "prior_art"),
    ("prior_art", "US20100248641A1", "prior_art"),
)

EXPECTED_COUNTS = {"patents": 4, "claims": 61, "claim_dependencies": 50}


def initialize_bundled_database(db_path, project_root):
    """Publish a verified database only if the destination does not exist."""

    db_path = Path(db_path)

    if db_path.exists():
        return False

    patents = []

    for folder, patent_id, category in BUNDLED_PATENTS:
        storage = PatentStorage(folder, project_root=project_root)

        try:
            patent = storage.load_patent(patent_id)

        except FileNotFoundError as error:
            relative_path = Path("data") / folder / f"{patent_id}.json"

            raise ValueError(
                f"Required source JSON is missing. Restore {relative_path.as_posix()}."
            ) from error

        if patent.get("patent_id") != patent_id:
            raise ValueError(f"Patent ID mismatch in {patent_id}.json.")

        patents.append((patent, category))

    db_path.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix=".fractus-", dir=db_path.parent) as staging:
        database = PatentDatabase(Path(staging) / db_path.name)

        database.create_tables()

        for patent, category in patents:
            database.insert_patent(patent, category)

        counts = database.get_statistics()

        if counts != EXPECTED_COUNTS:
            raise ValueError(
                "Bundled database verification failed. Expected 4 patents, "
                f"61 claims and 50 claim dependencies. Found {counts['patents']} patents, "
                f"{counts['claims']} claims and {counts['claim_dependencies']} claim dependencies."
            )

        try:
            # Linking publishes the complete file without replacing a database
            # that another Streamlit session may have just initialized.
            db_path.hardlink_to(database.db_path)

        except FileExistsError:
            return False

    return True
