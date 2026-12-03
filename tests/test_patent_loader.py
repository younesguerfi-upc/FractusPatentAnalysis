
import pytest
from bs4 import BeautifulSoup

from src.patent_loader import PatentLoader


def test_invalid_patent_id():

    loader = PatentLoader()

    with pytest.raises(ValueError):
        loader.fetch_patent("ABC123")


def test_extract_metadata():

    html = """
    <html>
        <head>
            <meta name="DC.title"
                  content="Example Patent">
        </head>
    </html>
    """

    soup = BeautifulSoup(html, "html.parser")

    result = PatentLoader.get_metadata(
        soup, "DC.title"
    )

    assert result == "Example Patent"


def test_extract_claims():

    html = """
    <div class="claims">

        <div class="claim" num="00001">
            1. A device comprising an antenna.
        </div>

        <div class="claim" num="00002">
            2. The device according to claim 1.
        </div>

    </div>
    """

    soup = BeautifulSoup(html, "html.parser")

    claims = PatentLoader.extract_claims(soup)

    assert len(claims) == 2

    assert claims[0]["claim_number"] == 1

    assert claims[1]["claim_number"] == 2

    assert "antenna" in claims[0]["claim_text"]
