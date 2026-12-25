"""Explicit two-stage Streamlit controls for preliminary evidence review."""
import streamlit as st

from src.patent_novelty import PatentNoveltyAnalyzer, REVIEW_NOTICE
from src.patent_obviousness import PatentObviousnessAnalyzer
from src.ui_helpers import friendly_error, sanitize_for_export, to_export_json


def review_tab(section, db, guidance, links, claims, directory):
    single = section == "102"
    prefix = f"review_{section}"
    st.subheader("Does one reference describe the whole claim?" if single
                 else "Why might someone combine these references?")
    st.caption("Choose a claim and preview the passages locally. AI analysis is optional.")
    left, right = st.columns([2, 1])
    target = left.selectbox("Patent to review", list(links), key=prefix + "_target")
    numbers = [c["claim_number"] for c in claims[target]]
    number = right.selectbox("Claim number", numbers, key=prefix + "_claim")
    with st.expander("Read the selected claim"):
        st.text(next(c["claim_text"] for c in claims[target] if c["claim_number"] == number))
    refs = links[target]
    primary = st.selectbox("Primary publication", refs, key=prefix + "_primary")
    ids = [primary]
    if not single:
        st.caption("Select a related secondary publication to address a specific gap in the primary.")
        ids.append(st.selectbox("Secondary publication", [p for p in refs if p != primary],
                                key=prefix + "_secondary"))
    with st.expander("Search settings"):
        depth = st.slider("Passages per claim element in each publication", 1, 5, 2, key=prefix + "_depth")
    key = (section, target, number, *ids, depth)
    history = st.session_state.setdefault("validity_history", {})
    cls = PatentNoveltyAnalyzer if single else PatentObviousnessAnalyzer
    if st.button("Preview local evidence", key=prefix + "_preview", type="primary",
                 icon=":material/search:"):
        history.pop(key, None)
        try:
            analyzer = cls(db, guidance(), directory, links=links)
            claim = analyzer.prepare_claim(target, number)
            retrieve = analyzer.retrieve_reference if single else analyzer.retrieve_combination
            history[key] = {"packet": retrieve(claim, *ids, top_k=depth)}
        except Exception as error:
            st.error(friendly_error(error))
    if key not in history:
        return
    entry = history[key]
    packet = entry["packet"]
    st.caption("Publication dates are preliminary screens. Prior-art qualification is unverified.")
    st.dataframe([{"Publication": r["patent_id"], **r["dates"],
                   "Description": r["description_available"]} for r in packet["references"]],
                 hide_index=True)
    if packet["ambiguous"]:
        st.warning(REVIEW_NOTICE)
    if packet["missing_hits"]:
        st.warning("No local match for " + ", ".join(
            f"{element} in {pid}" for pid, element in packet["missing_hits"]
        ) + ". An empty search does not establish absence of disclosure.")
    with st.expander("Technical passages and examination guidance"):
        for s in packet["sources"] + packet["guidance"]:
            st.text(f"{s['id']} · {s.get('patent_id', 'MPEP')} · {s['section']} · "
                    f"{s.get('claim') or s.get('subsection') or ''}")
            st.text(s["text"])
            if "url" in s:
                st.text(s["url"])
    st.caption("Optional AI review sends the selected claim and public excerpts to OpenRouter.")
    if st.button("Analyze public excerpts with OpenRouter", key=prefix + "_run",
                 disabled=packet["ambiguous"] or not packet["guidance"]
                 or {s["patent_id"] for s in packet["sources"]} != set(ids)):
        entry.pop("result", None)
        try:
            analyzer = cls(db, guidance(), directory, links=links)
            claim = analyzer.prepare_claim(target, number)
            entry["result"] = sanitize_for_export(analyzer.analyze_reference(claim, packet))
        except Exception as error:
            st.error(friendly_error(error))
    result = entry.get("result", {})
    answer = result.get("answer", {})
    if result.get("error"):
        st.error(result["error"])
    if result.get("calls"):
        with st.expander("Model, latency and reported usage"):
            st.json(result["calls"])
    if answer:
        st.info(result["finding"])
        st.caption("Reported evidence only. Groundedness and legal qualification remain unverified.")
    rows = []
    for element in packet["elements"]:
        identifier = element["id"]
        row = {"ID": identifier, "Provisional limitation": element["text"]}
        for pid in ids:
            row[pid] = ", ".join(s["id"] for s in packet["sources"]
                                 if s["patent_id"] == pid and any(h[0] == identifier for h in s["hits"]))
        row["Reported disclosure"] = answer.get("elements", {}).get(identifier, {}).get("status", "Not assessed")
        rows.append(row)
    st.caption("Source IDs show retrieval matches. Open the assessment to check actual citations.")
    st.dataframe(rows, hide_index=True)
    if answer:
        st.json(answer)
    st.download_button("Download evidence and assessment JSON", to_export_json(entry),
                       file_name=f"review_{section}_{target}_{number}.json",
                       mime="application/json", key=prefix + "_download")


def overview_tab(links):
    st.subheader("Research overview")
    st.caption("Session previews and assessments. Explicit coverage counts reported elements only.")
    rows = []
    for key, entry in st.session_state.get("validity_history", {}).items():
        section, target, number, *rest = key
        if target not in links:
            continue
        result = entry.get("result", {})
        rows.append({"Section": section, "Target": target, "Claim": number,
                     "References": " + ".join(rest[:-1]), "Depth": rest[-1],
                     "Explicit coverage": f"{result['explicit']}/{result['total']}" if "explicit" in result else "—",
                     "Finding": result.get("error") or result.get("finding", "Preview only")})
    if rows:
        st.dataframe(rows, hide_index=True)
        st.download_button("Download overview JSON", to_export_json(rows), "overview.json")
    else:
        st.info("Preview a reference in §102 or a pair in §103 to begin.")
