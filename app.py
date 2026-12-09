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
    page_title="Fractus | Patent Explorer", page_icon="📄", layout="wide"
)

DB_PATH = PROJECT_ROOT / "database" / "fractus.db"
PATENT_DIR = PROJECT_ROOT / "data" / "patents"
PRIOR_ART_DIR = PROJECT_ROOT / "data" / "prior_art"
MPEP_DIR = PROJECT_ROOT / "data" / "mpep"


# ==================================================
# Cached resources (built once per server process)
# ==================================================

@st.cache_resource
def get_database():
    return PatentDatabase(DB_PATH)


@st.cache_resource
def get_prior_art_retriever():
    from src.prior_art_retriever import PriorArtRetriever
    return PriorArtRetriever(PRIOR_ART_DIR)


@st.cache_resource
def get_mpep_retriever():
    from src.mpep_retriever import MPEPRetriever
    return MPEPRetriever(MPEP_DIR)


@st.cache_resource
def get_rag(top_k: int):
    # Reuses the cached retriever so the TF-IDF index is built once.
    # The LLM client is created lazily by PatentRAG on first analysis.
    return PatentRAG(
        retriever=get_prior_art_retriever(),
        database=get_database(),
        top_k=top_k,
    )


@st.cache_data
def load_database_snapshot():
    db = get_database()
    patents = db.get_all_patents()
    claims = {p["patent_id"]: db.get_claims(p["patent_id"]) for p in patents}
    return db.get_statistics(), patents, claims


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

st.title("Fractus Challenge | Patent Explorer")
st.caption(
    "UPC AI4CI · Patent database, prior-art retrieval and RAG · "
    "No legal conclusions are generated"
)

problem = database_problem(DB_PATH)
if problem:
    st.error(problem)
    st.stop()

try:
    statistics, patents, claims_by_patent = load_database_snapshot()
except Exception as error:  # noqa: BLE001 - shown to the user safely
    show_error(error)
    st.stop()

patent_ids = [p["patent_id"] for p in patents]
patents_by_id = {p["patent_id"]: p for p in patents}
source_json = load_json_documents()

a, b, c, d = st.columns(4)
a.metric("Patents", statistics["patents"])
b.metric("Claims", statistics["claims"])
c.metric("Claim dependencies", statistics["claim_dependencies"])
d.metric(
    "Prior-art documents",
    sum(p["category"] == "prior_art" for p in patents),
)

st.warning(
    "Research aid only. Retrieved documents and LLM output are not proof "
    "of novelty, validity, infringement or obviousness, and LLM output "
    "is unreviewed."
)

tabs = st.tabs([
    "Overview", "Patent Explorer", "Claims", "Data Quality",
    "Prior Art", "Patent RAG", "Export", "MPEP §101 Analysis",
])


# ==================================================
# Overview
# ==================================================

with tabs[0]:
    st.subheader("Dataset overview")
    rows = overview_rows(patents, claims_by_patent)
    show_table(rows)
    st.subheader("Claims per patent")
    st.bar_chart(
        pd.DataFrame(rows).set_index("Patent")[["Independent", "Dependent"]]
    )
    st.caption("Counts come from the SQLite database.")


# ==================================================
# Patent Explorer
# ==================================================

with tabs[1]:
    selected_id = st.selectbox(
        "Choose a patent", patent_ids,
        index=default_index(patent_ids), key="explorer_patent",
    )
    patent = get_database().get_patent(selected_id)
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

with tabs[2]:
    claims_patent = st.selectbox(
        "Patent", patent_ids,
        index=default_index(patent_ids), key="claims_patent",
    )
    claims = claims_by_patent.get(claims_patent, [])

    if not claims:
        st.info("No claims stored for this patent.")
    else:
        numbers = [cl["claim_number"] for cl in claims]
        number = st.selectbox(
            "Claim", numbers, key="claims_number",
            format_func=lambda n: claim_label(
                next(cl for cl in claims if cl["claim_number"] == n)
            ),
        )
        db = get_database()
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
            st.write(claim["raw_claim_text"])

        st.markdown(
            "**Depends directly on:** "
            + (", ".join(
                str(cl["claim_number"])
                for cl in context["direct_dependencies"]
            ) or "none (independent)")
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

with tabs[3]:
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

with tabs[4]:
    st.subheader("Prior-art documents (database)")
    st.info(
        "These are candidate source documents only. Relevance, applicable "
        "dates, §102 anticipation and §103 obviousness have not been "
        "established."
    )
    for doc in get_database().get_prior_art():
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
        retriever = get_prior_art_retriever()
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
    show_table([
        {"Element": e["element_id"], "Text": e["text"],
         "Sources": ", ".join(e["retrieved_source_ids"]) or "-"}
        for e in elements
    ])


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


with tabs[5]:
    st.subheader("Claim-to-prior-art RAG")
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
    rag_numbers = [cl["claim_number"] for cl in claims_by_patent[rag_patent]]
    rag_claim = col2.selectbox("Claim", rag_numbers, key="rag_claim")
    top_k = col3.number_input("Top-k", 1, 10, 3, key="rag_top_k")

    if rag_patent != TARGET_PATENT_ID:
        st.caption(
            "Note: the prior-art corpus is fixed to the target patent's "
            "three prior-art documents."
        )

    b1, b2 = st.columns(2)
    if b1.button("Retrieve evidence (no LLM)", key="btn_retrieve"):
        try:
            with st.spinner("Retrieving..."):
                data = get_rag(int(top_k)).retrieve_for_claim(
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

    if b2.button("Analyze with LLM", key="btn_analyze", type="primary"):
        entry = {"patent_id": rag_patent, "claim_number": rag_claim,
                 "result": None, "error": None, "raw_response": None}
        try:
            with st.spinner("Calling the LLM (may take a minute)..."):
                entry["result"] = get_rag(int(top_k)).analyze_claim(
                    rag_patent, rag_claim
                )
        except RAGValidationError as error:
            entry["error"] = friendly_error(error)
            entry["result"] = error.result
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
            data = retrieval["data"]
            st.text_area(
                "Original claim text", data["original_claim_text"],
                height=150, disabled=True, key="rag_retrieval_claim",
            )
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
                    entry["result"] = get_rag(int(top_k)).ask(
                        question, exclude_patent_id=TARGET_PATENT_ID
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
            for warning in result["warnings"]:
                st.warning(warning)
            st.caption(f"Groundedness: {result['groundedness']}")
            st.caption(result["notice"])


# ==================================================
# Export
# ==================================================

with tabs[6]:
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
            "patent": get_database().get_patent(export_id),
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
        heading = f"[{source['source_id']}] MPEP §{source['section']}"
        if source["subsection"]:
            heading += f" · Subsection {source['subsection']}"
        with st.expander(f"{heading} · Score {source['best_score']:.4f}"):
            st.write(source["text"])
            st.markdown(f"[USPTO source]({source['source_url']})")


def show_mpep_analysis(result):
    if result["preliminary_pathway"]:
        st.caption(result["preliminary_pathway"])
    if result["steps"]:
        for step in STEPS:
            item = result["steps"][step]
            with st.container(border=True):
                st.markdown(f"**{STEP_LABELS[step]}**")
                st.write("Status", item["status"].replace("_", " "))
                indication = item["indication"]
                st.write("Indication", indication.replace("_", " ") if indication else "—")
                if item.get("category"):
                    st.write("Category", item["category"].replace("_", " "))
                st.text(item["explanation"])
                st.write("Citations", ", ".join(item["mpep_source_ids"]) or "None")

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
        context = get_database().get_claim_context(patent_id, number)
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
                        database=get_database(), retriever=get_mpep_retriever(),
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
            show_mpep_sources(result["sources"])
            show_mpep_analysis(result)
            if not entry.get("error"):
                st.download_button(
                    "Download MPEP analysis JSON", data=to_export_json(result),
                    file_name=f"mpep_{patent_id}_claim_{number}.json",
                    mime="application/json", key="mpep_export",
                )


with tabs[7]:
    show_mpep_tab()
