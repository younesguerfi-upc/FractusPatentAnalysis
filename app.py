"""Fractus Challenge: Streamlit interface for the patent database and RAG.

Run from the repository root:
    streamlit run app.py

Reads the SQLite database (database/fractus.db), the local patent JSON
files (data/patents, data/prior_art) and the existing PatentRAG pipeline.
The LLM is only called when a button is clicked; results are kept in
st.session_state so ordinary reruns do not repeat LLM calls.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st
from src.dashboard_style import apply_dashboard_style, masthead, action_intro

from src.database_bootstrap import initialize_bundled_database
from src.dashboard import (
    CLAIM_COLORS,
    EVIDENCE_COLORS,
    STAGE_COLORS,
    claim_graph,
    claims_chart,
    claim_type_chart,
    count_chart,
    dataset_insights,
    dependency_counts,
    evidence_data,
    evidence_heatmap,
    quality_chart,
    quality_counts,
    ranked_parent_claims,
    relevance_chart,
    source_scores,
)
from src.mpep_eligibility import (
    DISCLAIMER,
    STEPS,
    STEP_LABELS,
    EligibilityGenerationError,
    EligibilityValidationError,
    MPEPEligibilityAnalyzer,
)
from src.patent_database import PatentDatabase
from src.patent_rag import (
    LEGAL_NOTICE,
    PROJECT_ROOT,
    PatentRAG,
    RAGValidationError,
    describe_evidence_status,
)
from src.ui_helpers import (
    TARGET_PATENT_ID,
    claim_label,
    database_problem,
    default_index,
    extraction_metadata_fields,
    friendly_error,
    is_stale,
    load_source_json,
    mapping_rows,
    mpep_error,
    overview_rows,
    passage_counts,
    quality_rows,
    redact,
    safe_mpep_result,
    sanitize_for_export,
    source_rows,
    to_export_json,
)

st.set_page_config(
    page_title="FRACTUS | Patent Intelligence", page_icon=":material/hub:", layout="wide"
)
apply_dashboard_style()

DB_PATH = PROJECT_ROOT / "database" / "fractus.db"
PATENT_DIR = PROJECT_ROOT / "data" / "patents"
PRIOR_ART_DIR = PROJECT_ROOT / "data" / "prior_art"
MPEP_DIR = PROJECT_ROOT / "data" / "mpep"


# ==================================================
# Cached resources (built once per server process)
# ==================================================

@st.cache_resource
def get_database(db_path):
    return PatentDatabase(db_path)


@st.cache_resource
def get_prior_art_retriever(ids=None):
    from src.prior_art_retriever import PRIOR_ART_PATENTS, PriorArtRetriever
    return PriorArtRetriever(PRIOR_ART_DIR, patent_ids=ids or PRIOR_ART_PATENTS)


@st.cache_resource
def get_mpep_retriever():
    from src.mpep_retriever import MPEPRetriever
    return MPEPRetriever(MPEP_DIR)


@st.cache_resource
def get_rag(top_k: int, db_path, ids=None):
    # Reuses the cached retriever so the TF-IDF index is built once.
    # The LLM client is created lazily by PatentRAG on first analysis.
    return PatentRAG(
        retriever=get_prior_art_retriever(ids),
        database=get_database(db_path),
        top_k=top_k,
    )


@st.cache_data
def load_database_snapshot(db_path):
    db = get_database(db_path)
    patents = db.get_all_patents()
    claims = {p["patent_id"]: db.get_claims(p["patent_id"]) for p in patents}
    parents = {
        patent_id: {
            claim["claim_number"]: [
                parent["claim_number"] for parent in
                db.get_direct_dependencies(patent_id, claim["claim_number"])
            ]
            for claim in patent_claims
        }
        for patent_id, patent_claims in claims.items()
    }
    return db.get_statistics(), patents, claims, parents


@st.cache_data
def load_json_documents():
    return load_source_json([PATENT_DIR, PRIOR_ART_DIR])


def show_table(rows, as_text=False):
    if rows:
        frame = pd.DataFrame(rows)
        if as_text:  # mixed columns such as True / "not available"
            frame = frame.astype(str)
        st.dataframe(frame, width="stretch", hide_index=True)
    else:
        st.info("Nothing to show.")


def show_error(error):
    st.error(friendly_error(error))


# ==================================================
# Header and database check
# ==================================================

st.sidebar.markdown("## :material/hub: FRACTUS")
st.sidebar.caption("PATENT INTELLIGENCE  ·  UPC AI4CI")
st.sidebar.divider()
st.sidebar.markdown("**Document collection**")

from src.database_bootstrap import EXPECTED_COUNTS
from src.expanded_dataset import build_expanded, dataset_plan
from src.prior_art_retriever import PRIOR_ART_PATENTS
from src.validity_ui import overview_tab, review_tab

links = {TARGET_PATENT_ID: list(PRIOR_ART_PATENTS)}
expected = EXPECTED_COUNTS
if (PROJECT_ROOT / "data/expansion.json").exists() and st.sidebar.toggle(
    "Expanded RF dataset (24 documents)", key="expanded_rf"
):
    try:
        extra_links, _, expected = dataset_plan(PROJECT_ROOT)
        DB_PATH = build_expanded(PROJECT_ROOT)
        links.update(extra_links)
    except Exception as error:
        st.error(friendly_error(error))
        st.stop()

if not DB_PATH.exists():
    try:
        if initialize_bundled_database(DB_PATH, PROJECT_ROOT):
            load_database_snapshot.clear(DB_PATH)
    except Exception as error:  # noqa: BLE001 - shown to the user safely
        st.error(f"Could not initialize the bundled database. {friendly_error(error)}")
        st.stop()

problem = database_problem(DB_PATH, expected)
if problem:
    st.error(problem)
    st.stop()

try:
    statistics, patents, claims_by_patent, parents_by_patent = load_database_snapshot(DB_PATH)
except Exception as error:  # noqa: BLE001 - shown to the user safely
    show_error(error)
    st.stop()

patent_ids = [p["patent_id"] for p in patents]
patents_by_id = {p["patent_id"]: p for p in patents}
source_json = load_json_documents()

with st.sidebar:
    st.caption(f"{len(links)} target patents · {len(patents) - len(links)} candidate references")
    st.divider()
    st.markdown("**Quick guide**")
    st.markdown(
        "**Library**  \nRead patents and see how claims connect.\n\n"
        "**Analysis**  \nCompare a claim with earlier documents.\n\n"
        "**Reports**  \nReview findings and download data."
    )
    with st.expander("What do the terms mean?"):
        st.write("A claim describes what the patent seeks to protect.")
        st.write("Prior art is earlier information that may be relevant to a claim.")
        st.write("MPEP is the US patent examination manual.")
    st.divider()
    st.caption("Local previews use no AI. AI analysis sends selected text to OpenRouter.")

masthead()
st.sidebar.caption("Research use only · Verify AI findings and citations before drawing legal conclusions.")


def open_tool(area, tool):
    st.session_state.workspace = area
    st.session_state[area.lower() + "_tool"] = tool


home, library, analysis, reports = st.tabs(
    ["Home", "Library", "Analysis", "Reports"], key="workspace", on_change="rerun",
)
with library:
    explorer, claims_view, prior_art, quality_view = st.tabs(
        ["Patents", "Claims", "Prior art", "Data quality"], key="library_tool", on_change="rerun",
    )
with analysis:
    evidence, eligibility, novelty, obviousness = st.tabs(
        ["Evidence search", "§101 Eligibility", "§102 Novelty", "§103 Obviousness"],
        key="analysis_tool", on_change="rerun",
    )
with reports:
    summary, exports = st.tabs(["Research overview", "Export data"])


# ==================================================
# Overview
# ==================================================

with home:
    st.subheader("Start your research")
    shortcuts = [
        ("Library", "Patents", "folder_open", "Find a patent", "Read the abstract, inventors and key dates."),
        ("Library", "Claims", "account_tree", "Explore claims", "Follow a claim back to the claims it references."),
        ("Analysis", "Evidence search", "manage_search", "Compare evidence", "Find passages related to a claim, without AI."),
    ]
    for column, (area, tool, icon, label, hint) in zip(st.columns(3), shortcuts):
        with column.container(key=f"card_{icon}", border=False):
            action_intro(icon, label, hint)
            st.button(f"Open {tool.lower()}", key=f"start_{icon}", width="stretch",
                      icon=":material/arrow_forward:", icon_position="right",
                      on_click=open_tool, args=(area, tool))
    st.subheader("Collection at a glance")
    rows = overview_rows(patents, claims_by_patent)
    quality = quality_rows(patents, claims_by_patent, source_json)
    claim_types = {kind: sum(row[kind] for row in rows) for kind in CLAIM_COLORS}
    metrics = [
        ("Total patents", statistics["patents"]),
        ("Total claims", statistics["claims"]),
        ("Prior-art documents", sum(p.get("category") == "prior_art" for p in patents)),
        ("Claim dependencies", statistics["claim_dependencies"]),
    ]
    with st.container(key="totals"):
        for column, (label, value) in zip(st.columns(4), metrics):
            column.metric(label, value)

    left, right = st.columns([3, 2])
    with left.container(border=True, key="plot_volume"):
        st.subheader("Claims per patent")
        with st.container(height=320 if len(rows) > 7 else "content", border=False):
            st.altair_chart(claims_chart(rows), width="stretch", alt="Claim counts by publication and detected type. See patent inventory for exact counts.")
    with right.container(border=True, key="plot_types"):
        st.subheader("Claim types")
        if statistics["claims"]:
            st.altair_chart(claim_type_chart(claim_types), width="stretch",
                            alt=f"{claim_types['Independent']} independent and {claim_types['Dependent']} dependent claims.")
        else:
            st.info("No claims stored.")

    st.caption("Claim types are estimated from references in the text. They require human review.")
    with st.expander("Patent inventory"):
        show_table(rows)
    details = st.expander("More statistics and data quality")

with details:
    for column, kind in zip(st.columns(2), ("Independent", "Dependent")):
        column.metric(f"{kind} claims", claim_types[kind])
    st.subheader("Claim dependencies")
    left, right = st.columns([2, 3])
    with left:
        st.markdown("**Direct parents per claim**")
        counts = dependency_counts(claims_by_patent, parents_by_patent)
        if counts:
            st.altair_chart(count_chart(counts, "Direct parents", "Claims"), width="stretch")
            st.caption("Includes claims with zero direct parents.")
        else:
            st.info("No claims stored.")
    with right:
        st.markdown("**Most referenced claims**")
        ranking = ranked_parent_claims(parents_by_patent)
        if ranking:
            st.altair_chart(count_chart(
                ranking, "Label", "Direct dependents", details=("Patent", "Claim"),
            ), width="stretch")
            st.caption("Up to eight claims ranked by the number of claims that directly reference them.")
        else:
            st.info("No direct dependencies stored.")

    st.subheader("Data quality checks")
    checks = quality_counts(quality)
    if checks:
        st.altair_chart(quality_chart(checks), width="stretch")
        st.caption("Each check counts one outcome per patent from SQLite and source JSON.")

    st.subheader("Patent Dataset Insights")
    insights = dataset_insights(rows, statistics["claim_dependencies"])
    average = insights["average_dependencies"]
    share = insights["dependent_share"]
    with st.container(border=True):
        st.write(f"**{insights['average_claims']:.1f}** claims per patent on average")
        if average is not None:
            st.write(f"**{average:.2f}** direct dependencies per claim on average")
        if share is not None:
            st.write(f"**{share:.1%}** of claims are dependent")
        if insights["most_claims"]:
            leaders = ", ".join(insights["most_claims"])
            st.write(f"Most claims recorded **{insights['maximum']}** · {leaders}")


# ==================================================
# Patent Explorer
# ==================================================

with explorer:
    selected_id = st.selectbox(
        "Choose a patent", patent_ids,
        index=default_index(patent_ids), key="explorer_patent",
    )
    patent = get_database(DB_PATH).get_patent(selected_id)
    st.subheader(patent["title"])
    st.caption(f"Category: {patent['category']}")

    left, right = st.columns(2)
    left.markdown(f"**Patent ID:** {patent['patent_id']}")
    left.markdown(f"**Assignee:** {patent.get('assignee') or '—'}")
    left.markdown(
        "**Inventors:** " + (", ".join(patent.get("inventors") or []) or "—")
    )
    right.markdown(f"**Priority date:** {patent.get('priority_date') or '—'}")
    right.markdown(f"**Filing date:** {patent.get('filing_date') or '—'}")
    right.markdown(
        f"**Publication date:** {patent.get('publication_date') or '—'}"
    )
    with st.container(border=True):
        st.markdown("**Abstract**")
        st.write(patent.get("abstract") or "—")
    if patent.get("source_url"):
        st.markdown(f"[Source]({patent['source_url']})")
    st.caption("Dates are stored metadata, not verified legal dates.")


# ==================================================
# Claims
# ==================================================

with claims_view:
    claims_patent = st.selectbox(
        "Patent", patent_ids,
        index=default_index(patent_ids), key="claims_patent",
    )
    claims = claims_by_patent.get(claims_patent, [])

    if not claims:
        st.info("No claims stored for this patent.")
    else:
        numbers = [cl["claim_number"] for cl in claims]
        claim_key = f"claims_number_{claims_patent}"
        view_key = f"claim_graph_view_{claims_patent}"

        def reset_graph_view():
            st.session_state[view_key] = st.session_state.get(view_key, 0) + 1

        st.subheader("Claim dependencies")
        controls, reset = st.columns([3, 1], vertical_alignment="bottom")
        number = controls.selectbox(
            "Claim", numbers, key=claim_key, on_change=reset_graph_view,
            format_func=lambda n: claim_label(
                next(cl for cl in claims if cl["claim_number"] == n)
            ),
        )
        reset.button("Reset graph view", key="reset_claim_graph", on_click=reset_graph_view)
        graph_key = f"dependency_graph_{claims_patent}_{st.session_state.get(view_key, 0)}"

        def select_graph_claim():
            selected = st.session_state[graph_key]["selection"]["claim_node"]
            if selected and selected[0]["Claim"] in numbers:
                st.session_state[claim_key] = selected[0]["Claim"]

        st.caption(
            "Select a node to inspect it. The gold outline marks the selected claim, "
            "and gold lines connect its direct parents and dependents. Scroll to zoom and drag to pan."
        )
        st.altair_chart(
            claim_graph(claims, parents_by_patent[claims_patent], number),
            key=graph_key, on_select=select_graph_claim, selection_mode="claim_node",
            width="stretch",
        )
        db = get_database(DB_PATH)
        claim = db.get_claim(claims_patent, number)
        context = db.get_claim_context(claims_patent, number)
        dependents = db.get_dependent_claims(claims_patent, number)

        x, y, z = st.columns(3)
        x.metric("Claim number", claim["claim_number"])
        y.metric("Type", claim["claim_type"])
        z.metric("Claims referencing it", len(dependents))

        st.text_area(
            "Claim text (read-only)", value=claim["claim_text"],
            height=220, disabled=True,
        )
        with st.expander("Raw claim text as collected"):
            st.write(claim.get("raw_claim_text") or "—")

        st.markdown(
            "**Depends directly on:** "
            + (", ".join(
                str(cl["claim_number"])
                for cl in context["direct_dependencies"]
            ) or "none recorded")
        )
        st.markdown(
            "**Full dependency chain:** "
            + (", ".join(
                str(cl["claim_number"]) for cl in context["all_dependencies"]
            ) or "none")
        )
        st.markdown(
            "**Referenced by:** "
            + (", ".join(str(cl["claim_number"]) for cl in dependents)
               or "none")
        )
        st.caption(
            "Compare against the official publication before relying on "
            "the text."
        )


# ==================================================
# Data Quality
# ==================================================

with quality_view:
    st.subheader("Collection and validation checks")
    st.caption(
        "From the `validation` block of each source JSON and from database "
        "counts. Values the dataset does not record are shown as "
        "\"not available\"."
    )
    show_table(
        quality_rows(patents, claims_by_patent, source_json), as_text=True
    )

    st.subheader("Extraction metadata")
    available = extraction_metadata_fields(source_json)
    if available:
        st.info("Per-claim extraction fields present: " + ", ".join(available))
    else:
        st.info(
            "Not available: the stored claims have no page numbers, OCR "
            "confidence or per-claim verification status. Claim text is "
            "unverified unless checked manually against the publication."
        )


# ==================================================
# Prior Art
# ==================================================

with prior_art:
    st.subheader("Prior-art documents (database)")
    st.info(
        "These are candidate source documents only. Relevance, applicable "
        "dates, §102 anticipation and §103 obviousness have not been "
        "established."
    )
    for doc in get_database(DB_PATH).get_prior_art():
        with st.expander(f"{doc['patent_id']} — {doc['title'][:95]}"):
            st.write(f"**Assignee:** {doc.get('assignee') or '—'}")
            st.write(f"**Priority date:** {doc.get('priority_date') or '—'}")
            st.write(
                f"**Claims stored:** "
                f"{len(claims_by_patent.get(doc['patent_id'], []))}"
            )
            st.write(f"**Abstract:** {doc.get('abstract') or '—'}")

    st.subheader("Local prior-art passages")
    try:
        retriever = get_prior_art_retriever(tuple(pid for refs in links.values() for pid in refs))
        st.caption(
            f"{len(retriever.passages)} passages indexed from "
            "data/prior_art (TF-IDF)."
        )
        show_table(passage_counts(retriever.passages))

        query = st.text_input(
            "Search prior-art passages",
            value="radio frequency switch connected to ground",
            key="prior_art_query",
        )
        if query.strip():
            for passage, score in retriever.search(query, top_k=5):
                location = passage.section + (
                    f" {passage.claim_number}"
                    if passage.claim_number is not None else ""
                )
                with st.expander(
                    f"{passage.patent_id} | {location} | score {score:.3f}"
                ):
                    st.write(passage.text)
                    st.caption(f"Extraction status: {passage.status}")
    except Exception as error:  # noqa: BLE001
        show_error(error)

    st.subheader("MPEP legal guidance search")
    try:
        mpep = get_mpep_retriever()
        mpep_query = st.text_input(
            "Search MPEP sections",
            value="patent eligibility abstract idea",
            key="mpep_query",
        )
        if mpep_query.strip():
            for passage, score in mpep.search(mpep_query, top_k=5):
                with st.expander(f"MPEP {passage.section} | score {score:.3f}"):
                    st.write(passage.text)
                    st.markdown(f"[Official USPTO source]({passage.source_url})")
    except Exception as error:  # noqa: BLE001
        show_error(error)


# ==================================================
# Patent RAG
# ==================================================

def show_sources(sources, excluded=0):
    st.markdown("**Retrieved sources (untrusted prior-art text)**")
    if not sources:
        st.info("No passages were retrieved.")
        return
    show_table(source_rows(sources))
    for source in sources:
        with st.expander(f"[{source['source_id']}] {source['patent_id']}"):
            st.write(source["text"])
    if excluded:
        st.caption(
            f"Excluded {excluded} passage(s) from the target patent itself."
        )


def show_elements(elements):
    st.markdown(
        "**Provisional elements** (automatic split, not legal construction)"
    )
    rows = []
    for element in elements:
        ids = list(dict.fromkeys(element.get("retrieved_source_ids") or []))
        rows.append({
            "Element": element["element_id"], "Text": element["text"],
            "Retrieved sources": len(ids), "Source IDs": ", ".join(ids) or "—",
        })
    show_table(rows)
    if rows:
        without_sources = sum(row["Retrieved sources"] == 0 for row in rows)
        st.caption(f"{without_sources} of {len(rows)} elements had no retrieved source.")


def show_relevance(scores):
    if scores:
        st.markdown("**Source relevance**")
        st.altair_chart(relevance_chart(scores, patent_ids), width="stretch")
        st.caption(
            "Each passage is ranked by its best TF-IDF similarity across the retrieval queries. "
            "Evidence support is assessed separately."
        )


def show_evidence(result, mode):
    cells, scores, distribution = evidence_data(result)
    if not any(row["Elements"] for row in distribution):
        st.info("No claim elements are available to visualize.")
        return
    st.markdown("**Claim element-to-source evidence**")
    if cells:
        source_patents = sorted({cell["Patent"] for cell in cells})
        if len(source_patents) > 1:
            selected_patent = st.selectbox(
                "Filter sources by patent", [None, *source_patents],
                format_func=lambda value: value or "All source patents",
                key=f"rag_source_filter_{mode}_{result.get('patent_id')}_{result.get('claim_number')}",
            )
            if selected_patent:
                cells = [cell for cell in cells if cell["Patent"] == selected_patent]
                scores = [row for row in scores if row["Patent"] == selected_patent]
        st.altair_chart(evidence_heatmap(cells), width="stretch")
        st.caption(
            "Click a legend entry to emphasize that status. Hover for citation, passage, "
            "and retrieval details. Not evaluated is a support status. The tooltip also shows "
            "whether the passage was retrieved for that element."
        )
    else:
        st.info("No retrieved sources to compare.")
    st.markdown("**Evidence status by element**")
    st.altair_chart(count_chart(distribution, "Status", "Elements", EVIDENCE_COLORS),
                    width="stretch")
    st.caption(
        "An element marked Not found had no reported support in the retrieved set. "
        "Uncited pairs and retrieval-only results remain Not evaluated. "
        "Counts cover all elements in this result."
    )
    show_relevance(scores)


def show_analysis(result):
    st.markdown(f"**Evidence status:** {describe_evidence_status(result)}")
    m1, m2, m3 = st.columns(3)
    m1.metric("Retrieved sources", result["retrieved_source_count"])
    m2.metric("Citation id validation", result["citation_validation"])
    m3.metric("Insufficient evidence", str(result["insufficient_evidence"]))

    if result["element_mapping"]:
        st.markdown("**Element-to-evidence mapping (LLM, unreviewed)**")
        show_table(mapping_rows(result["element_mapping"]))
    if result.get("analysis"):
        st.markdown(f"**Claim summary (LLM):** {result['analysis']['claim_summary']}")
        for item in result["analysis"].get("missing_information") or []:
            st.markdown(f"- Missing: {item}")

    for warning in result["warnings"]:
        st.warning(warning)
    st.markdown("**Limitations**")
    st.caption(f"Groundedness: {result['groundedness']}")
    st.caption(result["notice"])
    if result.get("model"):
        st.caption(f"Model: {result['model']} · usage: {result.get('usage')}")


with evidence:
    st.subheader("Find evidence for a claim")
    st.caption(
        "Retrieval runs locally. 'Analyze with LLM' sends the claim and the "
        "retrieved passages to the configured LLM (needs OPENROUTER_API_KEY "
        "in .env) and only runs when you click it."
    )
    state = st.session_state.setdefault("rag", {})

    col1, col2, col3 = st.columns([2, 2, 1])
    rag_patent = col1.selectbox(
        "Patent", patent_ids,
        index=default_index(patent_ids), key="rag_patent",
    )
    rag_numbers = [cl["claim_number"] for cl in claims_by_patent.get(rag_patent, [])]
    rag_claim = col2.selectbox("Claim", rag_numbers, key="rag_claim")
    top_k = col3.number_input("Top-k", 1, 10, 3, key="rag_top_k")

    rag_ids = tuple(links.get(rag_patent, PRIOR_ART_PATENTS))
    if rag_patent not in links:
        st.caption(
            "Note: the prior-art corpus is fixed to the target patent's "
            "three prior-art documents."
        )

    b1, b2 = st.columns(2)
    if b1.button("Retrieve evidence (no LLM)", key="btn_retrieve", disabled=rag_claim is None):
        try:
            with st.spinner("Retrieving..."):
                data = get_rag(int(top_k), DB_PATH, rag_ids).retrieve_for_claim(
                    rag_patent, rag_claim
                )
            state["retrieval"] = {
                "patent_id": rag_patent, "claim_number": rag_claim,
                "data": {
                    "patent_id": data["patent_id"],
                    "claim_number": rag_claim,
                    "original_claim_text":
                        data["context"]["selected_claim"]["claim_text"],
                    "elements": data["elements"],
                    "sources": data["sources"],
                    "excluded_target_passages":
                        data["excluded_target_passages"],
                    "matrix": data["matrix"],
                },
                "error": None,
            }
        except Exception as error:  # noqa: BLE001
            state["retrieval"] = {
                "patent_id": rag_patent, "claim_number": rag_claim,
                "data": None, "error": friendly_error(error),
            }

    if b2.button("Analyze with LLM", key="btn_analyze", type="primary", disabled=rag_claim is None):
        entry = {"patent_id": rag_patent, "claim_number": rag_claim,
                 "result": None, "error": None, "raw_response": None}
        try:
            with st.spinner("Calling the LLM (may take a minute)..."):
                entry["result"] = sanitize_for_export(
                    get_rag(int(top_k), DB_PATH, rag_ids).analyze_claim(rag_patent, rag_claim)
                )
        except RAGValidationError as error:
            entry["error"] = friendly_error(error)
            entry["result"] = sanitize_for_export(error.result)
            entry["raw_response"] = redact(error.raw_response or "")
        except Exception as error:  # noqa: BLE001
            entry["error"] = friendly_error(error)
        state["analysis"] = entry

    retrieval = state.get("retrieval")
    if retrieval:
        st.divider()
        st.markdown(
            f"### Retrieval — {retrieval['patent_id']} claim "
            f"{retrieval['claim_number']}"
        )
        if is_stale(retrieval, rag_patent, rag_claim):
            st.caption("Shown for an earlier selection.")
        if retrieval["error"]:
            st.error(retrieval["error"])
        else:
            data = sanitize_for_export(retrieval["data"])
            st.text_area(
                "Original claim text", data["original_claim_text"],
                height=150, disabled=True, key="rag_retrieval_claim",
            )
            show_evidence(data, "retrieval")
            show_elements(data["elements"])
            show_sources(data["sources"], data["excluded_target_passages"])
            st.caption(
                f"{len(data['sources'])} source(s) retrieved. No LLM was "
                "called, so no support judgement exists. " + LEGAL_NOTICE
            )

    analysis = state.get("analysis")
    if analysis:
        st.divider()
        st.markdown(
            f"### LLM analysis — {analysis['patent_id']} claim "
            f"{analysis['claim_number']}"
        )
        if is_stale(analysis, rag_patent, rag_claim):
            st.caption("Shown for an earlier selection.")
        if analysis["error"]:
            st.error(analysis["error"])
        result = analysis["result"]
        if result:
            st.text_area(
                "Original claim text", result["original_claim_text"],
                height=150, disabled=True, key="rag_analysis_claim",
            )
            show_evidence(result, "analysis")
            show_elements(result["elements"])
            show_sources(result["sources"], result["excluded_target_passages"])
            show_analysis(result)
        if analysis["raw_response"]:
            with st.expander("Raw LLM response (rejected)"):
                st.code(analysis["raw_response"])

    st.divider()
    st.subheader("Ask a question about the prior art")
    question = st.text_input(
        "Question", key="rag_question_text",
        placeholder="How is a loop switch used in test mode?",
    )
    if st.button("Ask", key="btn_ask"):
        entry = {"question": question, "result": None, "error": None}
        if not question.strip():
            entry["error"] = "Please type a question first."
        else:
            try:
                with st.spinner("Calling the LLM..."):
                    entry["result"] = sanitize_for_export(
                        get_rag(int(top_k), DB_PATH, rag_ids).ask(question, exclude_patent_id=rag_patent)
                    )
            except RAGValidationError as error:
                entry["error"] = friendly_error(error)
            except Exception as error:  # noqa: BLE001
                entry["error"] = friendly_error(error)
        state["question"] = entry

    asked = state.get("question")
    if asked:
        if asked["error"]:
            st.error(asked["error"])
        result = asked["result"]
        if result:
            st.markdown(f"**Q:** {result['question']}")
            st.markdown(f"**Answer (LLM, unreviewed):** {result['answer']}")
            st.markdown(
                "**Cited sources:** " + (", ".join(result["source_ids"]) or "none")
            )
            st.markdown(
                f"**Evidence status:** {describe_evidence_status(result)}"
            )
            st.caption(
                f"Citation id validation: {result['citation_validation']} · "
                f"insufficient evidence: {result['insufficient_evidence']}"
            )
            show_sources(result["sources"], result["excluded_target_passages"])
            show_relevance(source_scores(result.get("sources") or []))
            for warning in result["warnings"]:
                st.warning(warning)
            st.caption(f"Groundedness: {result['groundedness']}")
            st.caption(result["notice"])


# ==================================================
# Export
# ==================================================

with exports:
    st.subheader("Download data as JSON")
    st.caption(
        "Exports contain database content and analysis results only. "
        "Credentials and secret-looking values are removed."
    )

    export_id = st.selectbox(
        "Patent", patent_ids,
        index=default_index(patent_ids), key="export_patent",
    )
    st.download_button(
        "Download patent and claims",
        data=to_export_json({
            "patent": get_database(DB_PATH).get_patent(export_id),
            "claims": claims_by_patent.get(export_id, []),
        }),
        file_name=f"{export_id}.json",
        mime="application/json",
    )
    st.download_button(
        "Download data-quality table",
        data=to_export_json(
            quality_rows(patents, claims_by_patent, source_json)
        ),
        file_name="data_quality.json",
        mime="application/json",
    )

    rag_state = st.session_state.get("rag", {})
    exports = {
        "retrieval": (rag_state.get("retrieval") or {}).get("data"),
        "analysis": (rag_state.get("analysis") or {}).get("result"),
        "question": (rag_state.get("question") or {}).get("result"),
    }
    for name, value in exports.items():
        if value:
            st.download_button(
                f"Download RAG {name} result",
                data=to_export_json(value),
                file_name=f"rag_{name}.json",
                mime="application/json",
                key=f"export_{name}",
            )
    if not any(exports.values()):
        st.info("Run retrieval or an analysis in the Patent RAG tab to export it.")

    st.caption(
        "Exports are research data, not a patentability, validity or "
        "infringement opinion."
    )


def show_mpep_sources(sources):
    st.markdown("**Retrieved MPEP excerpts**")
    if not sources:
        st.info("No MPEP §2106 excerpts were retrieved.")
    for source in sources:
        heading = mpep_citation(source)
        score = source.get("best_score")
        if isinstance(score, (int, float)):
            heading += f" · Score {score:.4f}"
        with st.expander(heading):
            st.write(source.get("text") or "Excerpt unavailable.")
            if source.get("source_url"):
                st.markdown(f"[USPTO source]({source['source_url']})")


def mpep_citation(source):
    citation = f"[{source.get('source_id', '—')}] MPEP §{source.get('section') or '—'}"
    if source.get("subsection"):
        citation += f" · Subsection {source['subsection']}"
    return citation


def show_mpep_analysis(result):
    if result["preliminary_pathway"]:
        st.caption(result["preliminary_pathway"])
    if result.get("steps"):
        steps = result["steps"]
        stages = [steps.get(step) or {} for step in STEPS]
        totals = [
            f"{sum(item.get('status') == status for item in stages)} {status.replace('_', ' ')}"
            for status in STAGE_COLORS
        ]
        unevaluated = sum(item.get("status") not in STAGE_COLORS for item in stages)
        if unevaluated:
            totals.append(f"{unevaluated} not evaluated")
        st.caption("Stage status summary · " + " · ".join(totals))
        sources = {source.get("source_id"): source for source in result.get("sources") or []}
        for index, (step, item) in enumerate(zip(STEPS, stages)):
            if index:
                st.markdown("↓")
            with st.container(border=True):
                st.markdown(f"**{STEP_LABELS[step]}**")
                status = item.get("status")
                badge = status.replace("_", " ").capitalize() if status in STAGE_COLORS else "Not evaluated"
                st.badge(badge, color=STAGE_COLORS.get(status, "gray"))
                if indication := item.get("indication"):
                    st.caption(indication.replace("_", " ").capitalize())
                with st.expander(f"Explanation and citations · {STEP_LABELS[step]}"):
                    if item.get("category"):
                        st.write("Category", item["category"].replace("_", " "))
                    st.write(item.get("explanation") or "No explanation available.")
                    citations = item.get("mpep_source_ids") or []
                    if citations:
                        for source_id in citations:
                            source = sources.get(source_id)
                            st.text(mpep_citation(source) if source else source_id)
                    else:
                        st.caption("No excerpts cited.")

    analysis = result["analysis"]
    if analysis:
        st.markdown("**Claim summary**")
        st.text(analysis["claim_summary"])
        st.markdown("**Missing information**")
        for item in analysis["missing_information"]:
            st.text(item)
        if not analysis["missing_information"]:
            st.caption("None reported.")
        st.write("Model-reported confidence", analysis["confidence"])
        st.markdown("**Uncertainty**")
        st.text(analysis["uncertainty_note"])

    st.write("Citation ID validation", result["citation_validation"])
    if result["citation_validation"] == "PASSED":
        st.caption(result["citation_scope_note"])
    st.write("Groundedness", result["groundedness"])
    if result["model"]:
        st.text(f"Model: {result['model']}")
    if result["llm_calls"]:
        with st.expander("LLM calls and corrections"):
            for call in result["llm_calls"]:
                st.text(
                    f"Call {call['call']} ({call['kind']}) · "
                    f"Model: {call['model']} · Validation: {call['validation']}"
                )
    for warning in result["warnings"]:
        st.warning(warning)


def show_mpep_tab():
    st.subheader("Preliminary Alice/Mayo analysis")
    st.warning(DISCLAIMER)
    st.caption(
        "Guidance comes from the local MPEP §2106 corpus. Lexical retrieval "
        "can miss relevant passages. The analysis uses claim text and "
        "dependencies, without the specification or prosecution history."
    )
    st.caption(
        "Retrieval runs locally. Analysis sends the claim context and "
        "retrieved excerpts to OpenRouter and may request one correction."
    )
    patent_id = st.selectbox(
        "Patent", patent_ids, index=default_index(patent_ids), key="mpep_patent",
    )
    st.text(f"{patent_id} · {redact(patents_by_id[patent_id]['title'])}")
    claims = {
        claim["claim_number"]: claim for claim in claims_by_patent[patent_id]
    }
    if not claims:
        st.info("No claims stored for this patent.")
        return
    number = st.selectbox(
        "Claim", list(claims), key="mpep_claim",
        format_func=lambda n: claim_label(claims[n]),
    )
    try:
        context = get_database(DB_PATH).get_claim_context(patent_id, number)
    except Exception as error:  # noqa: BLE001
        st.error(mpep_error(error))
        return
    if context is None:
        st.error("The selected claim is no longer available in the database.")
        return
    st.text_area(
        "Original claim text", redact(context["selected_claim"]["claim_text"]),
        height=150, disabled=True,
    )
    if context["all_dependencies"]:
        with st.expander("Dependent claim context"):
            for claim in context["all_dependencies"]:
                st.markdown(f"**Claim {claim['claim_number']}**")
                st.text(redact(claim["claim_text"]))

    state = st.session_state.setdefault("mpep", {})
    retrieve, analyze = st.columns(2)
    actions = (
        ("retrieval", "Retrieve MPEP Guidance", retrieve),
        ("analysis", "Analyze with LLM", analyze),
    )
    for mode, label, column in actions:
        if column.button(label, key=f"mpep_{mode}"):
            entry = {"patent_id": patent_id, "claim_number": number}
            try:
                with st.spinner(label + "…"):
                    analyzer = MPEPEligibilityAnalyzer(
                        database=get_database(DB_PATH), retriever=get_mpep_retriever(),
                    )
                    if mode == "retrieval":
                        data = analyzer.retrieve(patent_id, number)
                        entry["sources"] = sanitize_for_export(data["sources"])
                    else:
                        entry["result"] = safe_mpep_result(
                            analyzer.analyze(patent_id, number)
                        )
            except (EligibilityGenerationError, EligibilityValidationError) as error:
                entry["error"] = mpep_error(error)
                if error.result:
                    entry["result"] = safe_mpep_result(error.result)
            except Exception as error:  # noqa: BLE001
                entry["error"] = mpep_error(error)
            state[mode] = entry

    for mode, title in (("retrieval", "Local retrieval"), ("analysis", "LLM analysis")):
        entry = state.get(mode)
        if not entry or is_stale(entry, patent_id, number):
            continue
        st.divider()
        st.markdown(f"### {title}")
        if entry.get("error"):
            st.error(entry["error"])
        if "sources" in entry:
            show_mpep_sources(entry["sources"])
        if result := entry.get("result"):
            show_mpep_analysis(result)
            show_mpep_sources(result["sources"])
            if not entry.get("error"):
                st.download_button(
                    "Download MPEP analysis JSON", data=to_export_json(result),
                    file_name=f"mpep_{patent_id}_claim_{number}.json",
                    mime="application/json", key="mpep_export",
                )


with eligibility:
    show_mpep_tab()

for view, section in ((novelty, "102"), (obviousness, "103")):
    with view:
        review_tab(section, get_database(DB_PATH), get_mpep_retriever, links, claims_by_patent, PRIOR_ART_DIR)
with summary:
    overview_tab(links)
