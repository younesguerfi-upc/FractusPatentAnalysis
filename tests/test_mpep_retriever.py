from pathlib import Path

from src.mpep_retriever import MPEPRetriever


def test_mpep_retrieval(tmp_path: Path):
    html = """
    <html><body>
      <p>Patent eligibility requires consideration of
      whether a claimed invention concerns an abstract
      idea or another judicial exception.</p>
      <p>Obviousness can involve a combination of
      prior art references with an articulated reason
      supporting the combination.</p>
    </body></html>
    """

    (tmp_path / "2106.html").write_text(
        html, encoding="utf-8"
    )

    retriever = MPEPRetriever(tmp_path)

    results = retriever.search(
        "patent eligibility abstract idea",
        top_k=1,
    )

    assert len(results) == 1
    assert results[0][0].section == "2106"
    assert "abstract" in results[0][0].text.lower()
    assert results[0][1] > 0
    assert retriever.search("zzzxxyy") == []

def test_navigation_is_not_indexed(tmp_path: Path):
    html = """
    <html>
      <body>
        <ul>
          <li>
            <a href="/mpep/s2144.html">
              2144.08-Obviousness of Species
              When Prior Art Teaches Genus
            </a>
          </li>
        </ul>
        <p>
          Patent subject matter eligibility requires
          evaluating whether a claim falls within
          the statutory categories of invention.
        </p>
      </body>
    </html>
    """

    (tmp_path / "2106.html").write_text(
        html, encoding="utf-8"
    )

    retriever = MPEPRetriever(tmp_path)

    assert all(
        "2144.08-Obviousness" not in passage.text
        for passage in retriever.passages
    )

    assert any(
        "Patent subject matter eligibility" in passage.text
        for passage in retriever.passages
    )
