
import json
import re
from pathlib import Path


class PatentStorage:

    def __init__(self, category="patents", *, project_root=None):

        if category not in ("patents", "prior_art"):
            raise ValueError("Invalid storage category.")

        self.project_root = (
            Path(__file__).resolve().parent.parent
            if project_root is None else Path(project_root)
        )

        self.storage_dir = (
            self.project_root / "data" / category
        )

        self.storage_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    def get_file_path(self, patent_id):

        patent_id = patent_id.strip().upper()

        if not re.fullmatch(r"US\d+[A-Z]\d?", patent_id):
            raise ValueError("Invalid US patent number.")

        return self.storage_dir / f"{patent_id}.json"

    def save_patent(self, patent):

        file_path = self.get_file_path(
            patent["patent_id"]
        )

        with open(file_path, "w", encoding="utf-8") as file:

            json.dump(
                patent,
                file,
                indent=4,
                ensure_ascii=False
            )

        return file_path

    def load_patent(self, patent_id):

        file_path = self.get_file_path(patent_id)

        if not file_path.exists():

            raise FileNotFoundError(
                f"Patent {patent_id} not found locally."
            )

        with open(file_path, "r", encoding="utf-8") as file:

            patent = json.load(file)

        return patent

    def patent_exists(self, patent_id):

        return self.get_file_path(patent_id).is_file()
