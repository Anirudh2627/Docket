"""Docket review UI.

Run:
    streamlit run ui/review_app.py

Talks to the same SQLite-backed service as the API (env config in
docs/service.md). Uploaded documents are displayed as images only — no
uploaded content is ever rendered as HTML or executed.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import streamlit as st  # noqa: E402

from app.api.service import ServiceError  # noqa: E402
from ui.ui_helpers import document_summary, draw_evidence_boxes, field_rows  # noqa: E402

st.set_page_config(page_title="Docket review", layout="wide")


@st.cache_resource
def service():
    from app.api.app import service_from_env

    return service_from_env()


def render_document(doc_id: str) -> None:
    svc = service()
    data = svc.get_extraction(doc_id)
    extraction, routing, reviews = data["extraction"], data["routing"], data["reviews"]
    summary = document_summary(extraction, routing)

    st.subheader(doc_id)
    cols = st.columns(4)
    cols[0].metric("Decision", summary["decision"] or "n/a")
    cols[1].metric("Backend", summary["backend"] or "?")
    cols[2].metric("Error issues", len(summary["error_issues"]))
    cols[3].metric("Warnings", len(summary["warning_issues"]))
    if summary["routing_reasons"]:
        st.caption("Routing reasons: " + "; ".join(summary["routing_reasons"]))
    for issue in summary["error_issues"]:
        st.error(f"{issue.get('field') or 'document'}: {issue['code']} — {issue['message']}")
    for issue in summary["warning_issues"]:
        st.warning(f"{issue.get('field') or 'document'}: {issue['code']} — {issue['message']}")

    left, right = st.columns([1, 1])
    rows = field_rows(extraction, routing, reviews)

    with left:
        st.markdown("**Fields** (model prediction vs. current value)")
        for row in rows:
            untouched_missing = (
                row["status"] == "missing" and row["current_value"] is None
                and not row["reviewed_by"]
            )
            if untouched_missing:
                continue  # keep the list about things worth reviewing
            with st.expander(
                f"{row['field']} — {row['status']}"
                + (f" (reviewed by {row['reviewed_by']})" if row["reviewed_by"] else "")
            ):
                st.write(f"**Model prediction:** `{row['model_value']}`  ")
                if row["model_raw"] not in (None, row["model_value"]):
                    st.write(f"raw: `{row['model_raw']}`  ")
                if row["review_action"] == "correct":
                    st.write(
                        f"**Reviewer correction ({row['reviewed_by']}):** "
                        f"`{row['correction']}`"
                    )
                st.write(f"**Current value:** `{row['current_value']}`  ")
                score = row["score"]
                st.write(
                    f"risk score: {score:.3f}" if score is not None else "risk score: n/a",
                    f"· route: {row['route_decision'] or '—'}",
                )
                if row["evidence_text"]:
                    st.caption(
                        f"evidence: {row['evidence_text']!r} @ {row['evidence_locator']}"
                        f" · ocr_conf={row['ocr_confidence']}"
                        f" · {row['evidence_method']}"
                    )

        img_path = svc.page_image_path(doc_id)
        if img_path is not None and img_path.suffix.lower() != ".pdf":
            boxes = []
            for row in rows:
                fv = extraction.get(row["field"]) or {}
                for b in (fv.get("evidence") or {}).get("bounding_boxes") or []:
                    boxes.append(b)
            st.markdown("**Page** (evidence boxes)")
            st.image(draw_evidence_boxes(img_path, boxes), use_container_width=True)
        else:
            st.info(
                "No page image available (PDF renders are temporary "
                "unless DOCKET_KEEP_WORK=1)."
            )

    with right:
        st.markdown("**Submit review decisions**")
        reviewer = st.text_input("Reviewer name", key=f"rev_{doc_id}")
        decisions = []
        for row in rows:
            action = st.radio(
                f"{row['field']}",
                ["leave", "accept", "correct"],
                index=0,
                horizontal=True,
                key=f"act_{doc_id}_{row['field']}",
            )
            if action == "leave":
                continue
            corrected = None
            if action == "correct":
                corrected = st.text_input(
                    "Corrected value",
                    value=str(row["current_value"] or ""),
                    key=f"cor_{doc_id}_{row['field']}",
                )
            decisions.append(
                {"field": row["field"], "action": action, "corrected_value": corrected}
            )
        if st.button("Submit decisions", type="primary", key=f"sub_{doc_id}"):
            if not reviewer.strip():
                st.error("Reviewer name is required.")
            elif not decisions:
                st.error("Nothing to submit — pick accept/correct on at least one field.")
            else:
                try:
                    service().submit_review(doc_id, decisions, reviewer)
                    st.success(f"Saved {len(decisions)} decision(s).")
                    st.rerun()
                except ServiceError as e:
                    st.error(e.message)

        if reviews:
            st.markdown("**Audit trail** (original prediction vs reviewer)")
            for r in reviews:
                st.write(
                    f"- `{r['field']}` **{r['action']}** by {r['reviewer']} @ {r['created_at']}: "
                    f"model said `{r['original_value']}` ({r['original_status']})"
                    + (
                        f" → corrected to `{r['corrected_value']}`"
                        if r["action"] == "correct"
                        else ""
                    )
                    + (f" — {r['comment']}" if r.get("comment") else "")
                )


page = st.sidebar.radio("Docket", ["Submit document", "Review queue", "Open document"])

if page == "Submit document":
    st.title("Submit a receipt or invoice")
    up = st.file_uploader("PDF / PNG / JPG / TIFF / BMP / WEBP", type=None)
    if up is not None and st.button("Process"):
        try:
            with st.spinner("processing…"):
                info = service().submit(up.read(), up.name)
                job = service().process_job(info["job_id"])
            if job["status"] == "completed":
                st.success(f"completed → {job['document_id']}")
                render_document(job["document_id"])
            else:
                st.error(
                    f"job failed at {job['failure_stage']}: {job['failure_reason']}"
                )
        except ServiceError as e:
            st.error(e.message)

elif page == "Review queue":
    st.title("Human review queue")
    queue = service().review_queue()
    if not queue:
        st.info("Queue is empty.")
    for item in queue:
        flag = " ✅ reviewed" if item["has_reviews"] else ""
        st.write(f"**{item['document_id']}**{flag} — {', '.join(item['reasons'])[:160]}")
        if st.button("Open", key=f"open_{item['document_id']}"):
            st.session_state["open_doc"] = item["document_id"]
            st.rerun()
    if st.session_state.get("open_doc"):
        render_document(st.session_state["open_doc"])

else:  # Open document
    st.title("Open a processed document")
    doc_id = st.text_input("document_id")
    if doc_id:
        try:
            render_document(doc_id.strip())
        except ServiceError as e:
            st.error(e.message)
