
import pytest

from src.patent_storage import PatentStorage


def test_save_and_load_patent(tmp_path):

    storage = PatentStorage()

    storage.storage_dir = tmp_path

    patent = {
        "patent_id": "US1234567B2",
        "title": "Test Patent",
        "claims": [
            {
                "claim_number": 1,
                "claim_text": "A test device."
            }
        ]
    }

    file_path = storage.save_patent(patent)

    assert file_path.exists()

    loaded_patent = storage.load_patent(
        "US1234567B2"
    )

    assert loaded_patent == patent


def test_patent_exists(tmp_path):

    storage = PatentStorage()

    storage.storage_dir = tmp_path

    patent = {
        "patent_id": "US1234567B2",
        "title": "Test Patent"
    }

    storage.save_patent(patent)

    assert storage.patent_exists(
        "US1234567B2"
    ) is True


def test_missing_patent(tmp_path):

    storage = PatentStorage()

    storage.storage_dir = tmp_path

    with pytest.raises(FileNotFoundError):

        storage.load_patent("US9999999B2")


def test_invalid_patent_id(tmp_path):

    storage = PatentStorage()

    storage.storage_dir = tmp_path

    with pytest.raises(ValueError):

        storage.get_file_path("ABC123")
