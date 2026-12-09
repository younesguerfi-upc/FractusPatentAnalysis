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


def test_subsection_is_taken_from_numbered_headings(tmp_path: Path):
    html = """
    <html><body>
      <p>Introductory text about subject matter eligibility before
      any numbered subsection heading appears.</p>
      <h1 class="page-title">2106.04(d)  Integration of a Judicial
      Exception Into A Practical Application</h1>
      <p>Prong Two asks whether the claim integrates the judicial
      exception into a practical application of that exception.</p>
      <h1 class="page-title">¶ 7.05  Rejection, 35 U.S.C. 101</h1>
      <p>Form paragraph text that follows an unnumbered heading and
      therefore has no reliable subsection.</p>
      <h1 class="page-title">2131.01  Heading of another section</h1>
      <p>A heading numbered for a different section is not trusted
      as a subsection of this file.</p>
    </body></html>
    """

    (tmp_path / "2106.html").write_text(html, encoding="utf-8")

    by_text = {
        passage.text[:12]: passage.subsection
        for passage in MPEPRetriever(tmp_path).passages
    }

    assert by_text["Introductory"] is None
    assert by_text["Prong Two as"] == "2106.04(d)"
    assert by_text["Form paragra"] is None
    assert by_text["A heading nu"] is None


def test_passage_subsection_is_optional():
    from src.mpep_retriever import Passage

    passage = Passage("2106", "text", "https://example.com")

    assert passage.subsection is None
