"""Presentation data and interactive charts for the Streamlit dashboard."""

from collections import Counter
from graphlib import CycleError, TopologicalSorter
from math import isfinite

import altair as alt
import pandas as pd

CLAIM_COLORS = {"Independent": "#087E78", "Dependent": "#3866D5"}
EVIDENCE_COLORS = {
    "Explicit support": "#168EA1",
    "Partial support": "#8662CF",
    "Not found": "#C55638",
    "Not evaluated": "#788494",
}
SUPPORT_LABELS = {
    "explicit": "Explicit support",
    "partial": "Partial support",
    "not_found": "Not found",
}
STAGE_COLORS = {
    "applicable": "blue",
    "not_applicable": "gray",
    "insufficient_information": "orange",
}


def color_scale(palette):
    return alt.Scale(domain=list(palette), range=list(palette.values()))


# Streamlit otherwise defaults to fitting both dimensions, which can collapse
# band scales when axes and legends consume the chart's vertical space.
FIT_WIDTH = alt.AutoSizeParams(type="fit-x", contains="padding")
COUNT_LABEL_COLOR = "#8B94A5"


def chart_row_axis():
    return alt.Axis(labelLimit=0, labelPadding=9, labelOverlap=False)


def row_chart(data):
    # With no values, the explicit channel types in the spec are sufficient.
    return alt.Chart(alt.InlineData(values=[]) if data.empty else data)


def count_chart(rows, category, count="Count", palette=None, *, details=()):
    """Horizontal counts, including visible labels for zero values."""
    order = [row[category] for row in rows]
    data = pd.DataFrame(rows, columns=[category, count, *details])
    maximum = max((row[count] for row in rows), default=0)
    base = row_chart(data).encode(
        x=alt.X(count, type="quantitative", axis=alt.Axis(tickMinStep=1, tickCount=6),
                scale=alt.Scale(domain=[0, max(1, maximum * 1.15)], nice=False)),
        y=alt.Y(category, type="nominal", sort=order, title=None, axis=chart_row_axis()),
        tooltip=[alt.Tooltip(field, type="nominal") for field in (details or (category,))]
        + [alt.Tooltip(count, type="quantitative", format="d")],
    )
    bars = base.mark_bar(cornerRadiusEnd=4, height=18)
    if palette:
        bars = bars.encode(color=alt.Color(
            category, type="nominal", scale=color_scale(palette), legend=None,
        ))
    labels = base.mark_text(align="left", dx=6, color=COUNT_LABEL_COLOR,
                            fontWeight="bold").encode(
        text=alt.Text(count, type="quantitative", format="d"),
    )
    return (bars + labels).properties(height=max(95, 29 * len(rows)), autosize=FIT_WIDTH)


def claims_chart(rows):
    ordered = sorted(rows, key=lambda row: (-row["Claims"], row["Patent"]))
    data = pd.DataFrame(ordered, columns=["Patent", "Claims", *CLAIM_COLORS])
    return row_chart(data).transform_fold(
        list(CLAIM_COLORS), as_=["Type", "Count"],
    ).mark_bar(size=21, cornerRadiusEnd=6).encode(
        x=alt.X("Count:Q", title="Claims", stack="zero",
                axis=alt.Axis(tickMinStep=1, tickCount=6)),
        y=alt.Y("Patent:N", sort=list(data["Patent"]), title=None, axis=chart_row_axis()),
        color=alt.Color("Type:N", scale=color_scale(CLAIM_COLORS), title=None,
                        legend=alt.Legend(orient="bottom")),
        tooltip=["Patent:N", alt.Tooltip("Claims:Q", title="Total claims", format="d"),
                 "Independent:Q", "Dependent:Q", "Type:N", alt.Tooltip("Count:Q", format="d")],
    ).properties(height=max(152, 38 * len(data)), autosize=FIT_WIDTH)


def claim_type_chart(claim_types):
    total = sum(claim_types.values())
    rows = []
    for kind, count in claim_types.items():
        share = count / total if total else 0
        rows.append({"Type": kind, "Claims": count, "Share": share,
                     "Label": f"{kind}  {count:,} ({share:.1%})"})
    base = alt.Chart(pd.DataFrame(rows))
    segments = base.mark_arc(innerRadius=48, outerRadius=70, padAngle=0.035, cornerRadius=4).encode(
        theta="Claims:Q",
        color=alt.Color("Label:N", scale=alt.Scale(
            domain=[row["Label"] for row in rows],
            range=[CLAIM_COLORS[row["Type"]] for row in rows],
        ), legend=alt.Legend(orient="bottom", title=None, columns=1, labelLimit=0)),
        tooltip=["Type:N", "Claims:Q", alt.Tooltip("Share:Q", format=".1%")],
    )
    center = alt.Chart(pd.DataFrame([{"Total": total}])).mark_text(
        fontSize=20, fontWeight="bold", color=COUNT_LABEL_COLOR,
    ).encode(text=alt.Text("Total:Q", format=",d"))
    return (segments + center).properties(height=146, autosize=FIT_WIDTH)


def dataset_insights(rows, dependency_total):
    """Return descriptive statistics for the stored dataset, with ties preserved."""
    if not rows:
        return {}
    total = sum(row["Claims"] for row in rows)
    maximum = max(row["Claims"] for row in rows)
    return {
        "average_claims": total / len(rows),
        "average_dependencies": dependency_total / total if total else None,
        "dependent_share": sum(row["Dependent"] for row in rows) / total if total else None,
        "most_claims": sorted(row["Patent"] for row in rows if row["Claims"] == maximum)
        if maximum else [],
        "maximum": maximum,
    }


def ranked_parent_claims(parents_by_patent, limit=8):
    rows = []
    short_ids = {
        patent: f"{patent[:2]}…{patent[-8:]}" if len(patent) > 11 else patent
        for patent in parents_by_patent
    }
    frequencies = Counter(short_ids.values())
    for patent_id, parents in parents_by_patent.items():
        counts = Counter(parent for direct in parents.values() for parent in set(direct))
        short = short_ids[patent_id]
        if frequencies[short] > 1:
            short = patent_id
        for number, count in counts.items():
            rows.append({
                "Label": f"{short} · C{number}",
                "Patent": patent_id,
                "Claim": number,
                "Direct dependents": count,
            })
    return sorted(rows, key=lambda row: (-row["Direct dependents"], row["Patent"], row["Claim"]))[:limit]


QUALITY_COLORS = {"Passed": "#168EA1", "Failed": "#C55638", "Unavailable": "#788494"}


def quality_chart(rows):
    order = list(dict.fromkeys(row["Check"] for row in rows))
    data = pd.DataFrame(rows, columns=["Check", "Outcome", "Patents", *QUALITY_COLORS])
    return row_chart(data).mark_bar(height=22).encode(
        x=alt.X("Patents:Q", stack="zero", axis=alt.Axis(tickMinStep=1, tickCount=6)),
        y=alt.Y("Check:N", sort=order, title=None, axis=chart_row_axis()),
        color=alt.Color("Outcome:N", scale=color_scale(QUALITY_COLORS), title=None,
                        legend=alt.Legend(orient="bottom")),
        tooltip=["Check:N", "Outcome:N", alt.Tooltip("Patents:Q", format="d"),
                 *[alt.Tooltip(name, type="quantitative", format="d") for name in QUALITY_COLORS]],
    ).properties(height=max(132, 44 * len(order)), autosize=FIT_WIDTH)


def quality_counts(rows):
    """Count recorded outcomes for comparable Boolean validation checks."""
    if not rows:
        return []
    output = []
    for check in ("DB matches JSON", "Expected count matches", "Sequential numbering"):
        outcomes = Counter(
            {True: "Passed", False: "Failed"}.get(row.get(check), "Unavailable")
            for row in rows
        )
        totals = {outcome: outcomes[outcome] for outcome in QUALITY_COLORS}
        output.extend(
            {"Check": check, "Outcome": outcome, "Patents": count, **totals}
            for outcome, count in totals.items()
        )
    return output


def dependency_counts(claims_by_patent, parents_by_patent):
    counts = Counter(
        len(parents_by_patent.get(patent_id, {}).get(claim["claim_number"], ()))
        for patent_id, claims in claims_by_patent.items()
        for claim in claims
    )
    return [
        {"Direct parents": str(number), "Claims": count}
        for number, count in sorted(counts.items())
    ]


def claim_graph_data(claims, parents, selected=None):
    """Layer claims by dependency depth and keep direct edges only."""
    types = {
        claim["claim_number"]: (claim.get("claim_type") or "unknown").title()
        for claim in claims
    }
    predecessors = {
        number: sorted(set(parents.get(number, ())) & types.keys())
        for number in sorted(types)
    }
    direct_dependents = Counter(parent for direct in predecessors.values() for parent in direct)
    selected_parents = set(predecessors.get(selected, ()))
    depths = {}
    try:
        for number in TopologicalSorter(predecessors).static_order():
            depths[number] = max(
                (depths[parent] + 1 for parent in predecessors[number]), default=0,
            )
    except CycleError:
        # Keep cyclic legacy data inspectable without implying a hierarchy.
        depths = dict.fromkeys(predecessors, 0)
    layer_sizes = Counter(depths.values())
    offsets = Counter()
    nodes = []
    coordinates = {}
    for number, depth in sorted(depths.items()):
        offsets[depth] += 1
        x = offsets[depth] / (layer_sizes[depth] + 1)
        coordinates[number] = (x, depth)
        nodes.append({
            "Claim": number, "Type": types[number], "x": x, "y": depth,
            "Direct parents": len(predecessors[number]),
            "Direct dependents": direct_dependents[number],
            "Focus": (
                "Selected" if number == selected else
                "Direct neighbor" if number in selected_parents or selected in predecessors[number]
                else "Other"
            ),
        })
    edges = [
        {"x": coordinates[parent][0], "y": coordinates[parent][1],
         "x2": coordinates[child][0], "y2": coordinates[child][1],
         "Highlighted": selected in (parent, child)}
        for child, direct in predecessors.items()
        for parent in direct
    ]
    return nodes, edges


def claim_graph(claims, parents, selected=None):
    nodes, edges = claim_graph_data(claims, parents, selected)
    x = alt.X("x:Q", axis=None, scale=alt.Scale(domain=[0, 1]))
    depth = max(node["y"] for node in nodes)
    y = alt.Y("y:Q", axis=None, scale=alt.Scale(domain=[depth + 0.4, -0.4]))
    points = alt.Chart(pd.DataFrame(nodes)).encode(
        x=x, y=y, tooltip=["Claim:N", "Type:N", "Direct parents:Q", "Direct dependents:Q"],
    )
    selection = alt.selection_point(name="claim_node", fields=["Claim"], toggle=False)
    viewport = alt.selection_interval(name="graph_viewport", bind="scales")
    circles = points.mark_point(filled=True, clip=True, cursor="pointer").encode(
        color=alt.Color("Type:N", scale=color_scale({
            **CLAIM_COLORS, "Unknown": "#788494",
        }), title=None, legend=alt.Legend(orient="bottom")),
        size=alt.Size("Focus:N", scale=alt.Scale(
            domain=["Selected", "Direct neighbor", "Other"], range=[800, 640, 450],
        ), legend=None),
        stroke=alt.condition(alt.datum.Focus == "Selected", alt.value("#E7B963"), alt.value(None)),
        strokeWidth=alt.value(3),
    )
    labels = points.mark_text(color="white", fontWeight="bold", clip=True, cursor="pointer").encode(
        text="Claim:N",
    )
    graph = circles.add_params(selection, viewport) + labels
    if edges:
        links = alt.Chart(pd.DataFrame(edges)).mark_rule(clip=True).encode(
            x=x, y=y, x2="x2:Q", y2="y2:Q",
            color=alt.condition(alt.datum.Highlighted, alt.value("#E7B963"), alt.value("#788494")),
            strokeWidth=alt.condition(alt.datum.Highlighted, alt.value(2.5), alt.value(1)),
            opacity=alt.condition(alt.datum.Highlighted, alt.value(1), alt.value(0.55)),
        )
        graph = links + graph
    return graph.properties(height=max(200, 74 * (depth + 1)))


def source_location(source):
    section = source.get("section")
    claim = source.get("claim_number")
    if claim is not None:
        return f"Claim {claim}"
    return section or "Unavailable"


def retrieval_score(value):
    return value if type(value) in (float, int) and isfinite(value) else None


def source_scores(sources):
    rows = []
    for source in sources:
        score = retrieval_score(source.get("best_score"))
        if source.get("source_id") and score is not None:
            rows.append({
                "Source": source["source_id"], "Patent": source.get("patent_id") or "Unavailable",
                "Section": source.get("section") or "Unavailable",
                "Claim": source.get("claim_number"),
                "Similarity": score,
            })
    return sorted(rows, key=lambda row: (-row["Similarity"], row["Source"]))


def evidence_data(result):
    """Return source-only cells, ranked scores and separate element judgments."""
    sources = {
        source["source_id"]: source for source in result.get("sources") or []
        if source.get("source_id")
    }
    mapping = {
        item.get("element_id"): item for item in result.get("element_mapping") or []
    }
    # Match the same passage identity used to deduplicate PatentRAG sources.
    similarities = {}
    for row in result.get("matrix") or []:
        score = retrieval_score(row.get("Similarity"))
        if score is not None:
            key = (row.get("Element"), row.get("Patent"), row.get("Section"),
                   row.get("Claim Number"), row.get("Evidence Text"))
            similarities[key] = max(score, similarities.get(key, score))
    cells = []
    counts = Counter()
    for element in result.get("elements") or []:
        element_id = element.get("element_id")
        if not element_id:
            continue
        judgment = mapping.get(element_id, {})
        status = SUPPORT_LABELS.get(judgment.get("support"), "Not evaluated")
        counts[status] += 1
        cited = set(judgment.get("source_ids") or [])
        retrieved = set(element.get("retrieved_source_ids") or [])
        for source_id, source in sources.items():
            pair_status = "Not evaluated"
            relationship = "Not retrieved for this element"
            if source_id in cited:
                relationship = "Cited by the model"
                if status in ("Explicit support", "Partial support"):
                    pair_status = status
            elif source_id in retrieved:
                relationship = "Retrieved for this element"
            key = (element_id, source.get("patent_id"), source.get("section"),
                   source.get("claim_number"), source.get("text"))
            score = similarities.get(key) if source_id in retrieved else None
            cells.append({
                "Element": element_id, "Source": source_id,
                "Status": pair_status, "Relationship": relationship,
                "Patent": source.get("patent_id") or "Unavailable",
                "Section or claim": source_location(source),
                "Retrieved for element": "Yes" if source_id in retrieved else "No",
                "Element-query similarity": f"{score:.4f}" if score is not None else "Unavailable",
            })
    distribution = [{"Status": status, "Elements": counts[status]}
                    for status in EVIDENCE_COLORS]
    return cells, source_scores(sources.values()), distribution


def evidence_heatmap(cells):
    fields = ["Element", "Source", "Status", "Relationship", "Patent", "Section or claim",
              "Retrieved for element", "Element-query similarity"]
    data = pd.DataFrame(cells, columns=fields)
    elements = list(data["Element"].unique())
    palette = {status: color for status, color in EVIDENCE_COLORS.items() if status != "Not found"}
    focus = alt.selection_point(name="evidence_focus", fields=["Status"], bind="legend")
    return row_chart(data).mark_rect(stroke="#252B36", strokeWidth=1).encode(
        x=alt.X("Source:N", sort=list(data["Source"].unique()), title="Retrieved source",
                axis=alt.Axis(labelAngle=0, labelPadding=7, labelOverlap="greedy")),
        y=alt.Y("Element:N", sort=elements, title="Claim element", axis=chart_row_axis()),
        color=alt.Color("Status:N", scale=color_scale(palette), title=None,
                        legend=alt.Legend(orient="bottom")),
        opacity=alt.condition(focus, alt.value(1), alt.value(0.22)),
        tooltip=[alt.Tooltip(field, type="nominal") for field in fields],
    ).add_params(focus).properties(height=max(160, 34 * len(elements)), autosize=FIT_WIDTH)


def relevance_chart(scores, patent_domain=()):
    """Rank unique passages by their best retrieval similarity."""
    data = pd.DataFrame(scores, columns=["Source", "Patent", "Section", "Claim", "Similarity"])
    patents = sorted(set(data["Patent"]))
    domain = list(dict.fromkeys([*patent_domain, *patents]))
    return row_chart(data).mark_bar(size=16, cornerRadiusEnd=3).encode(
        x=alt.X("Similarity:Q", title="Best TF-IDF retrieval similarity",
                scale=alt.Scale(zero=True), axis=alt.Axis(tickCount=7)),
        y=alt.Y("Source:N", sort=list(data["Source"]), title=None, axis=chart_row_axis()),
        color=alt.Color("Patent:N", scale=alt.Scale(domain=domain, scheme="tableau10"),
                        legend=alt.Legend(orient="bottom", values=patents)),
        tooltip=["Source:N", "Patent:N", "Section:N", "Claim:N",
                 alt.Tooltip("Similarity:Q", title="Best TF-IDF similarity", format=".4f")],
    ).properties(height=max(108, 27 * len(scores)), autosize=FIT_WIDTH)
