"""API + service + store tests (TestClient; no live server, no real OCR by
default — the pipeline is injected with the deterministic stub engine)."""

from __future__ import annotations

import io
import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

# the API stack is an optional extra: pip install -e ".[api]"
pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from app.api.routes import create_app
from app.api.service import DocketService, ServiceConfig, ServiceError
from app.api.store import JobStore
from app.pipeline import PipelineConfig
from app.review.core import ReviewError, apply_reviews, parse_correction
from app.routing.policy import RoutingPolicy
from tests.conftest import RECEIPT_LINES, StubOcrEngine, make_text_image


@pytest.fixture()
def service(tmp_path: Path) -> DocketService:
    cfg = ServiceConfig(
        db_path=tmp_path / "db" / "docket.sqlite3",
        uploads_dir=tmp_path / "uploads",
        work_dir=tmp_path / "work",
        pipeline=PipelineConfig(
            ocr_engine=StubOcrEngine(pages=[[(ln, 0.95) for ln in RECEIPT_LINES]]),
            today=date(2026, 10, 16),
        ),
        # no policy/model -> strict default runtime routing
    )
    return DocketService(cfg)


@pytest.fixture()
def client(service: DocketService) -> TestClient:
    return TestClient(create_app(service))


def png_bytes(tmp_path: Path, lines=None) -> bytes:
    p = make_text_image(tmp_path / "r.png", lines or RECEIPT_LINES)
    return p.read_bytes()


def image_only_vlm_doc(
    document_id: str = "file:vlm:1",
    *,
    total_value: str = "39.96",
    supplier_name: str | None = None,
):
    from app.common.contracts import (
        ExtractedDocument,
        ExtractionMetadata,
        FieldEvidence,
        FieldValue,
    )

    supplier = (
        FieldValue[str].validated(
            supplier_name,
            raw_value=supplier_name,
            evidence=FieldEvidence(
                method="vlm_json:fake",
                locator="json:supplier_name",
                source_type="vlm",
                evidence_found=None,
                ocr_confidence=None,
            ),
        )
        if supplier_name is not None
        else FieldValue[str].missing()
    )
    return ExtractedDocument(
        document_id=document_id,
        metadata=ExtractionMetadata(backend="vlm_json"),
        total=FieldValue[Decimal].validated(
            Decimal(total_value),
            raw_value=total_value,
            evidence=FieldEvidence(
                method="vlm_json:fake",
                locator="json:total",
                source_type="vlm",
                evidence_found=None,
                ocr_confidence=None,
            ),
        ),
        supplier_name=supplier,
    )


class TestStore:
    def test_job_lifecycle(self, tmp_path: Path):
        store = JobStore(tmp_path / "s.sqlite3")
        store.create_job("j1", "receipt.pdf", "/tmp/x.pdf")
        job = store.get_job("j1")
        assert job["status"] == "queued"
        store.set_job_status("j1", "completed", document_id="d1", timings={"ocr": 5.0})
        job = store.get_job("j1")
        assert job["status"] == "completed" and job["document_id"] == "d1"
        assert json.loads(job["timings_json"]) == {"ocr": 5.0}
        assert store.get_job("nope") is None

    def test_document_roundtrip_decimal_exact(self, tmp_path: Path, service):
        from app.common.contracts import ExtractedDocument, ExtractionMetadata, FieldValue

        doc = ExtractedDocument(
            document_id="file:t:1",
            metadata=ExtractionMetadata(backend="test"),
            total=FieldValue[Decimal].validated(Decimal("39.96"), raw_value="39.96"),
        )
        store = service.store
        store.save_document(
            doc.document_id, "j1", doc.model_dump_json(),
            {"decision": "auto_approve"}, None,
        )
        row = store.get_document("file:t:1")
        back = ExtractedDocument.model_validate_json(row["extraction_json"])
        assert back.total.value == Decimal("39.96")
        assert back.total.value.as_tuple() == Decimal("39.96").as_tuple()
        assert store.documents_by_decision("auto_approve")[0]["document_id"] == "file:t:1"

    def test_update_missing_document_raises(self, service):
        with pytest.raises(KeyError):
            service.store.update_extraction("nope", "{}")

    def test_legacy_review_table_migrates_and_keeps_history(self, tmp_path: Path):
        import sqlite3

        db = tmp_path / "legacy.sqlite3"
        with sqlite3.connect(db) as conn:
            conn.executescript(
                """
                CREATE TABLE reviews (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id TEXT NOT NULL,
                    field TEXT NOT NULL,
                    action TEXT NOT NULL,
                    original_status TEXT,
                    original_value TEXT,
                    original_raw TEXT,
                    corrected_value TEXT,
                    reviewer TEXT NOT NULL,
                    comment TEXT,
                    created_at TEXT NOT NULL
                );
                INSERT INTO reviews (
                    document_id, field, action, original_status, original_value,
                    original_raw, corrected_value, reviewer, comment, created_at
                ) VALUES (
                    'd1', 'total', 'accept', 'validated', '39.96', '39.96',
                    NULL, 'alice', NULL, '2026-01-01T00:00:00+00:00'
                );
                """
            )
        store = JobStore(db)
        reviews = store.get_reviews("d1")
        assert len(reviews) == 1
        assert reviews[0]["reviewer"] == "alice"
        assert reviews[0]["extraction_version"] is None
        assert reviews[0]["reviewed_state"] is None
        assert store.reviews_for_extraction("d1", "job-1") == []


class TestServiceSubmit:
    def test_submit_parks_file_under_job_id(self, service: DocketService, tmp_path: Path):
        info = service.submit(png_bytes(tmp_path), "my receipt.png")
        job = service.store.get_job(info["job_id"])
        stored = Path(job["stored_path"])
        assert stored.exists() and stored.parent == service.config.uploads_dir
        # user filename never touches the filesystem; stored name is content-based
        assert stored.name.endswith(".png") and stored.stem != info["job_id"]
        assert job["filename"] == "my receipt.png"  # display only

    def test_same_content_same_document_id(self, service: DocketService, tmp_path: Path):
        content = png_bytes(tmp_path)
        a = service.submit(content, "one.png")
        b = service.submit(content, "two.png")
        ja = service.process_job(a["job_id"])
        jb = service.process_job(b["job_id"])
        assert ja["document_id"] == jb["document_id"]  # content-addressed

    def test_path_traversal_filename_neutralized(self, service: DocketService, tmp_path: Path):
        info = service.submit(png_bytes(tmp_path), "../../../etc/evil.png")
        job = service.store.get_job(info["job_id"])
        assert Path(job["stored_path"]).parent == service.config.uploads_dir
        assert ".." not in job["filename"] and "/" not in job["filename"]

    def test_oversize_rejected(self, service: DocketService):
        service.config.max_upload_bytes = 10
        with pytest.raises(ServiceError) as e:
            service.submit(b"0" * 100, "x.png")
        assert e.value.status_hint == 413

    def test_empty_rejected(self, service: DocketService):
        with pytest.raises(ServiceError):
            service.submit(b"", "x.png")

    def test_bad_extension_rejected(self, service: DocketService):
        with pytest.raises(ServiceError) as e:
            service.submit(b"whatever", "evil.exe")
        assert e.value.status_hint == 415

    def test_magic_mismatch_rejected(self, service: DocketService):
        with pytest.raises(ServiceError) as e:
            service.submit(b"not a pdf at all!!!!", "fake.pdf")
        assert e.value.status_hint == 415
        with pytest.raises(ServiceError):
            service.submit(b"<html>hi</html>" + b"0" * 50, "fake.png")

    def test_pdf_magic_ok(self, service: DocketService):
        info = service.submit(b"%PDF-1.4\n(rest validated at ingest)", "d.pdf")
        assert info["status"] == "queued"


class TestProcessingAndRouting:
    def test_full_job_completion(self, service: DocketService, tmp_path: Path):
        info = service.submit(png_bytes(tmp_path), "r.png")
        job = service.process_job(info["job_id"])
        assert job["status"] == "completed"
        doc_id = job["document_id"]
        data = service.get_extraction(doc_id)
        extraction = data["extraction"]
        assert extraction["total"]["value"] == "39.96"  # JSON decimal string
        assert extraction["total"]["status"] == "validated"
        assert data["routing"]["decision"] in ("auto_approve", "human_review")
        timings = json.loads(job["timings_json"])
        assert "ocr" in timings and "total" in timings

    def test_failed_job_recorded(self, service: DocketService, tmp_path: Path):
        # pdf magic but garbage body -> ingest failure
        info = service.submit(b"%PDF-1.4\nbroken body", "broken.pdf")
        job = service.process_job(info["job_id"])
        assert job["status"] == "failed"
        assert job["failure_stage"] == "ingest"
        assert job["document_id"] is None

    def test_scored_routing_with_model_and_policy(self, service: DocketService, tmp_path: Path):
        from app.calibration.estimator import ReliabilityModel

        # model that loves validated money fields, hates everything else
        model = ReliabilityModel(
            feature_names=["status_validated", "is_money"],
            coef=[2.0, 1.0],
            intercept=-1.0,
        )
        mpath = tmp_path / "model.json"
        model.save(mpath)
        service._model = ReliabilityModel.load(mpath)
        service.config.policy = RoutingPolicy(
            field_thresholds={"default": 0.6}, required_fields=("total",)
        )
        info = service.submit(png_bytes(tmp_path), "r.png")
        job = service.process_job(info["job_id"])
        data = service.get_extraction(job["document_id"])
        routing = data["routing"]
        # total validated+money -> z = 2*1 + 1*1 - 1 = 2 -> sigmoid(2) = 0.881
        assert routing["fields"]["total"]["decision"] == "approve"
        assert routing["fields"]["total"]["score"] == pytest.approx(0.8808, abs=1e-3)

    def test_default_runtime_policy_requires_grounded_evidence(
        self, service: DocketService
    ):
        assert service.config.policy is None
        routing = service.route_document(image_only_vlm_doc())
        assert routing["decision"] == "human_review"
        assert routing["fields"]["total"]["decision"] == "review"
        assert "evidence" in routing["fields"]["total"]["reasons"][0]

    def test_explicit_baseline_policy_accepts_unchecked_evidence(
        self, service: DocketService
    ):
        service.config.policy = RoutingPolicy(
            field_thresholds={"default": 0.5},
            required_fields=("total",),
            require_evidence=False,
        )
        routing = service.route_document(image_only_vlm_doc())
        assert routing["decision"] == "auto_approve"
        assert routing["fields"]["total"]["decision"] == "approve"

    def test_unpersisted_human_review_state_does_not_bypass_strict_gate(
        self, service: DocketService
    ):
        from app.review.core import apply_reviews

        doc = image_only_vlm_doc()
        accepted, _ = apply_reviews(
            doc, [{"field": "total", "action": "accept"}], reviewer="alice"
        )
        # Method text alone is not an authoritative server-side review record.
        assert accepted.total.evidence.method == "human_review:accepted"
        assert service.route_document(accepted)["decision"] == "human_review"

    def test_unknown_job(self, service: DocketService):
        with pytest.raises(ServiceError) as e:
            service.process_job("nope")
        assert e.value.status_hint == 404


class TestReviewFlow:
    def _completed_doc(self, service, tmp_path) -> str:
        info = service.submit(png_bytes(tmp_path), "r.png")
        return service.process_job(info["job_id"])["document_id"]

    def test_correction_replaces_value_and_keeps_audit(self, service, tmp_path: Path):
        doc_id = self._completed_doc(service, tmp_path)
        entries = service.submit_review(
            doc_id,
            [{"field": "total", "action": "correct", "corrected_value": "40.00",
              "comment": "OCR dropped a digit"}],
            reviewer="alice",
        )
        assert len(entries) == 1
        e = entries[0]
        assert e["action"] == "correct"
        assert e["original_value"] == "39.96"       # prediction preserved
        assert e["corrected_value"] == "40.00"      # correction distinct
        assert e["reviewer"] == "alice"

        data = service.get_extraction(doc_id)
        assert data["extraction"]["total"]["value"] == "40.00"
        assert data["extraction"]["total"]["status"] == "validated"
        assert data["extraction"]["total"]["evidence"]["method"] == "human_review"

    def test_accept_marks_human_accepted(self, service, tmp_path: Path):
        doc_id = self._completed_doc(service, tmp_path)
        service.submit_review(
            doc_id, [{"field": "supplier_name", "action": "accept"}], reviewer="bob"
        )
        data = service.get_extraction(doc_id)
        assert data["extraction"]["supplier_name"]["status"] == "validated"
        assert "human_review" in data["extraction"]["supplier_name"]["evidence"]["method"]
        assert data["reviews"][0]["reviewer"] == "bob"

    def test_accept_action_establishes_review_state(self, service):
        doc = image_only_vlm_doc("file:vlm:accept")
        service.store.save_document(
            doc.document_id, "job-vlm", doc.model_dump_json(),
            {"decision": "human_review"}, None,
        )
        entries = service.submit_review(
            doc.document_id, [{"field": "total", "action": "accept"}],
            reviewer="alice",
        )
        assert entries[0]["action"] == "accept"
        data = service.get_extraction(doc.document_id)
        assert data["extraction"]["total"]["evidence"]["method"] == "human_review:accepted"
        assert data["routing"]["decision"] == "auto_approve"

    def test_correction_action_establishes_review_state(self, service):
        doc = image_only_vlm_doc("file:vlm:correct")
        service.store.save_document(
            doc.document_id, "job-vlm", doc.model_dump_json(),
            {"decision": "human_review"}, None,
        )
        entries = service.submit_review(
            doc.document_id,
            [{"field": "total", "action": "correct", "corrected_value": "40.00"}],
            reviewer="alice",
        )
        assert entries[0]["action"] == "correct"
        data = service.get_extraction(doc.document_id)
        assert data["extraction"]["total"]["value"] == "40.00"
        assert data["extraction"]["total"]["evidence"]["method"] == "human_review"
        assert data["routing"]["decision"] == "auto_approve"

    def test_bad_correction_refused(self, service, tmp_path: Path):
        doc_id = self._completed_doc(service, tmp_path)
        with pytest.raises(ServiceError) as e:
            service.submit_review(
                doc_id,
                [{"field": "document_date", "action": "correct",
                  "corrected_value": "not a date"}],
                reviewer="alice",
            )
        assert e.value.status_hint == 422
        # document untouched
        data = service.get_extraction(doc_id)
        assert data["reviews"] == []

    def test_review_reroutes_to_approved(self, service, tmp_path: Path):
        from app.common.contracts import FIELD_NAMES

        doc_id = self._completed_doc(service, tmp_path)
        data = service.get_extraction(doc_id)
        decisions = [
            {"field": name, "action": "accept"}
            for name in FIELD_NAMES
            if isinstance(data["extraction"].get(name), dict)
            and data["extraction"][name].get("value") is not None
        ]
        assert decisions
        service.submit_review(doc_id, decisions, reviewer="alice")
        after = service.get_extraction(doc_id)
        assert len(after["reviews"]) == len(decisions)
        # every produced value is now human-validated -> baseline routing approves
        assert after["routing"]["decision"] == "auto_approve"

    def test_queue_lists_human_review_docs(self, service, tmp_path: Path):
        # force everything to review with an impossible threshold
        service.config.policy = RoutingPolicy(
            field_thresholds={"default": 1.1 - 0.1}, required_fields=("total",)
        )
        from app.calibration.estimator import ReliabilityModel
        service._model = ReliabilityModel(feature_names=[], coef=[], intercept=-5.0)
        doc_id = self._completed_doc(service, tmp_path)
        queue = service.review_queue()
        assert [q["document_id"] for q in queue] == [doc_id]
        assert queue[0]["has_reviews"] is False
        service.submit_review(doc_id, [{"field": "total", "action": "accept"}], "alice")
        assert service.review_queue()[0]["has_reviews"] is True


class TestReviewExtractionBinding:
    def _save_extraction(self, service: DocketService, doc, version: str):
        routing = service.route_document(doc, extraction_version=version)
        service.store.save_document(
            doc.document_id, version, doc.model_dump_json(), routing, None
        )
        return routing

    def _route_current(self, service: DocketService, doc):
        row = service.store.get_document(doc.document_id)
        assert row is not None
        reviews = service.store.reviews_for_extraction(
            doc.document_id, row["job_id"]
        )
        return service.route_document(
            doc, extraction_version=row["job_id"], reviews=reviews
        )

    def test_accepted_review_does_not_authorize_reprocess_same_value(
        self, service: DocketService
    ):
        doc = image_only_vlm_doc("file:vlm:same")
        self._save_extraction(service, doc, "job-1")
        service.submit_review(
            doc.document_id, [{"field": "total", "action": "accept"}], "alice"
        )
        assert (
            service.get_extraction(doc.document_id)["routing"]["decision"]
            == "auto_approve"
        )

        new_doc = image_only_vlm_doc(doc.document_id, total_value="39.96")
        routing = self._save_extraction(service, new_doc, "job-2")
        assert routing["decision"] == "human_review"
        assert routing["fields"]["total"]["decision"] == "review"
        assert self._route_current(service, new_doc)["decision"] == "human_review"

    def test_accepted_review_does_not_authorize_reprocess_changed_value(
        self, service: DocketService
    ):
        doc = image_only_vlm_doc("file:vlm:changed-accept")
        self._save_extraction(service, doc, "job-1")
        service.submit_review(
            doc.document_id, [{"field": "total", "action": "accept"}], "alice"
        )
        new_doc = image_only_vlm_doc(doc.document_id, total_value="49.99")
        routing = self._save_extraction(service, new_doc, "job-2")
        assert routing["decision"] == "human_review"
        assert routing["fields"]["total"]["decision"] == "review"
        assert self._route_current(service, new_doc)["decision"] == "human_review"

    def test_corrected_review_does_not_authorize_reprocess_changed_value(
        self, service: DocketService
    ):
        doc = image_only_vlm_doc("file:vlm:changed-correct")
        self._save_extraction(service, doc, "job-1")
        service.submit_review(
            doc.document_id,
            [{"field": "total", "action": "correct", "corrected_value": "40.00"}],
            "alice",
        )
        assert (
            service.get_extraction(doc.document_id)["routing"]["decision"]
            == "auto_approve"
        )
        new_doc = image_only_vlm_doc(doc.document_id, total_value="49.99")
        routing = self._save_extraction(service, new_doc, "job-2")
        assert routing["decision"] == "human_review"
        assert self._route_current(service, new_doc)["decision"] == "human_review"

    def test_review_stays_bound_to_field_while_other_field_changes(
        self, service: DocketService
    ):
        from app.common.contracts import (
            ExtractedDocument,
            FieldEvidence,
            FieldValue,
        )

        doc = image_only_vlm_doc("file:vlm:other", supplier_name="OLD SHOP")
        self._save_extraction(service, doc, "job-1")
        service.submit_review(
            doc.document_id, [{"field": "total", "action": "accept"}], "alice"
        )
        row = service.store.get_document(doc.document_id)
        assert row is not None
        current = ExtractedDocument.model_validate_json(row["extraction_json"])
        before = self._route_current(service, current)
        assert before["fields"]["total"]["decision"] == "approve"
        assert before["fields"]["supplier_name"]["decision"] == "review"
        assert before["decision"] == "human_review"

        changed = current.model_copy(
            update={
                "supplier_name": FieldValue[str].validated(
                    "NEW SHOP",
                    raw_value="NEW SHOP",
                    evidence=FieldEvidence(
                        method="vlm_json:fake",
                        locator="json:supplier_name",
                        source_type="vlm",
                        evidence_found=None,
                    ),
                )
            }
        )
        service.store.update_extraction(doc.document_id, changed.model_dump_json())
        after = self._route_current(service, changed)
        assert after["fields"]["total"]["decision"] == "approve"
        assert after["fields"]["supplier_name"]["decision"] == "review"
        assert after["decision"] == "human_review"

        new_doc = image_only_vlm_doc(
            doc.document_id, total_value="39.96", supplier_name="NEW SHOP"
        )
        new_routing = self._save_extraction(service, new_doc, "job-2")
        assert new_routing["fields"]["total"]["decision"] == "review"
        assert new_routing["decision"] == "human_review"

    def test_legacy_review_without_version_cannot_bypass_strict_gate(
        self, service: DocketService
    ):
        doc = image_only_vlm_doc("file:vlm:legacy")
        accepted, entries = apply_reviews(
            doc, [{"field": "total", "action": "accept"}], reviewer="legacy"
        )
        assert entries[0].extraction_version is None
        service.store.save_document(
            doc.document_id,
            "job-1",
            accepted.model_dump_json(),
            {"decision": "human_review"},
            None,
        )
        service.store.add_reviews(entries)
        history = service.get_extraction(doc.document_id)["reviews"]
        assert len(history) == 1
        assert history[0]["extraction_version"] is None
        assert history[0]["reviewed_state"] is not None
        routing = service.route_document(
            accepted,
            extraction_version="job-1",
            reviews=service.store.get_reviews(doc.document_id),
        )
        assert routing["decision"] == "human_review"
        assert routing["fields"]["total"]["decision"] == "review"

    def test_review_from_other_extraction_version_cannot_bypass_strict_gate(
        self, service: DocketService
    ):
        from app.common.contracts import ExtractedDocument

        doc = image_only_vlm_doc("file:vlm:unmatched")
        self._save_extraction(service, doc, "job-1")
        service.submit_review(
            doc.document_id, [{"field": "total", "action": "accept"}], "alice"
        )
        row = service.store.get_document(doc.document_id)
        assert row is not None
        current = ExtractedDocument.model_validate_json(row["extraction_json"])
        routing = service.route_document(
            current,
            extraction_version="job-2",
            reviews=service.store.get_reviews(doc.document_id),
        )
        assert routing["decision"] == "human_review"
        assert routing["fields"]["total"]["decision"] == "review"

    def test_history_kept_and_fresh_review_restores_workflow(
        self, service: DocketService
    ):
        doc = image_only_vlm_doc("file:vlm:fresh")
        self._save_extraction(service, doc, "job-1")
        service.submit_review(
            doc.document_id, [{"field": "total", "action": "accept"}], "alice"
        )
        old = service.get_extraction(doc.document_id)["reviews"][0]
        new_doc = image_only_vlm_doc(doc.document_id, total_value="49.99")
        self._save_extraction(service, new_doc, "job-2")
        entries = service.submit_review(
            doc.document_id, [{"field": "total", "action": "accept"}], "bob"
        )
        assert entries[-1]["extraction_version"] == "job-2"
        data = service.get_extraction(doc.document_id)
        assert data["routing"]["decision"] == "auto_approve"
        assert data["extraction"]["total"]["value"] == "49.99"
        history = data["reviews"]
        assert len(history) == 2
        assert history[0]["id"] == old["id"]
        assert history[0]["extraction_version"] == "job-1"
        assert history[0]["original_value"] == "39.96"
        assert history[0]["reviewer"] == "alice"
        assert history[1]["extraction_version"] == "job-2"
        assert history[1]["reviewer"] == "bob"


class TestHttpApi:
    def test_health(self, client: TestClient):
        r = client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok" and body["version"] == "0.1.0"

    def test_upload_process_fetch_cycle(self, client: TestClient, tmp_path: Path):
        r = client.post(
            "/documents",
            files={"file": ("receipt.png", io.BytesIO(png_bytes(tmp_path)), "image/png")},
        )
        assert r.status_code == 202
        job_id = r.json()["job_id"]
        # TestClient runs background tasks before returning the response
        r = client.get(f"/jobs/{job_id}")
        assert r.status_code == 200
        job = r.json()
        assert job["status"] == "completed"
        doc_id = job["document_id"]

        r = client.get(f"/documents/{doc_id}/extraction")
        assert r.status_code == 200
        data = r.json()
        assert data["extraction"]["total"]["value"] == "39.96"
        assert data["routing"]["decision"] in ("auto_approve", "human_review")

    def test_upload_rejections(self, client: TestClient):
        r = client.post(
            "/documents",
            files={"file": ("x.exe", io.BytesIO(b"MZ..."), "application/octet-stream")},
        )
        assert r.status_code == 415
        r = client.post(
            "/documents",
            files={"file": ("x.pdf", io.BytesIO(b"not pdf"), "application/pdf")},
        )
        assert r.status_code == 415

    def test_404s(self, client: TestClient):
        assert client.get("/jobs/nope").status_code == 404
        assert client.get("/documents/nope/extraction").status_code == 404

    def test_review_endpoint_validation(self, client: TestClient, tmp_path: Path):
        r = client.post(
            "/documents",
            files={"file": ("r.png", io.BytesIO(png_bytes(tmp_path)), "image/png")},
        )
        doc_id = r.json()["job_id"]
        job = client.get(f"/jobs/{doc_id}").json()
        did = job["document_id"]

        # unknown field -> 422 from route-level check
        r = client.post(
            f"/review/{did}/decisions",
            json={"reviewer": "alice", "decisions": [{"field": "nonsense", "action": "accept"}]},
        )
        assert r.status_code == 422
        # empty reviewer -> 422 (pydantic min_length)
        r = client.post(
            f"/review/{did}/decisions",
            json={"reviewer": "", "decisions": [{"field": "total", "action": "accept"}]},
        )
        assert r.status_code == 422
        # happy path
        r = client.post(
            f"/review/{did}/decisions",
            json={
                "reviewer": "alice",
                "decisions": [
                    {"field": "total", "action": "correct", "corrected_value": "40.00"}
                ],
            },
        )
        assert r.status_code == 200
        entries = r.json()
        assert entries[0]["original_value"] == "39.96"
        assert entries[0]["corrected_value"] == "40.00"

    def test_queue_endpoint(self, client: TestClient):
        r = client.get("/review/queue")
        assert r.status_code == 200 and isinstance(r.json(), list)


class TestReviewCore:
    def test_parse_correction_rules(self):
        assert parse_correction("document_date", "2026-03-15") == date(2026, 3, 15)
        assert parse_correction("total", "40.00") == Decimal("40.00")
        assert parse_correction("currency", "myr") == "MYR"
        with pytest.raises(ReviewError):
            parse_correction("document_date", "31/31/2026")
        with pytest.raises(ReviewError):
            parse_correction("currency", "$")  # ambiguous -> refuse
        with pytest.raises(ReviewError):
            parse_correction("supplier_name", "   ")
        with pytest.raises(ReviewError):
            parse_correction("line_items", "anything")

    def test_apply_reviews_requires_reviewer(self):
        from app.common.contracts import ExtractedDocument, ExtractionMetadata

        doc = ExtractedDocument(
            document_id="d", metadata=ExtractionMetadata(backend="t")
        )
        with pytest.raises(ReviewError):
            apply_reviews(doc, [{"field": "total", "action": "accept"}], reviewer=" ")

    def test_duplicate_decision_refused(self):
        from app.common.contracts import ExtractedDocument, ExtractionMetadata

        doc = ExtractedDocument(document_id="d", metadata=ExtractionMetadata(backend="t"))
        with pytest.raises(ReviewError, match="duplicate"):
            apply_reviews(
                doc,
                [
                    {"field": "total", "action": "accept"},
                    {"field": "total", "action": "accept"},
                ],
                reviewer="a",
            )

    def test_accept_missing_field_confirms_absent(self):
        from app.common.contracts import ExtractedDocument, ExtractionMetadata, FieldStatus

        doc = ExtractedDocument(document_id="d", metadata=ExtractionMetadata(backend="t"))
        updated, entries = apply_reviews(
            doc, [{"field": "tax", "action": "accept"}], reviewer="a"
        )
        assert updated.tax.status is FieldStatus.MISSING
        assert entries[0].original_status == "missing"


class TestExtractorSelection:
    """DOCKET_EXTRACTOR wiring: selection happens without loading weights."""

    def _service(self, tmp_path: Path, monkeypatch):
        import app.api.app as api_app

        monkeypatch.setenv("DOCKET_DATA", str(tmp_path / "api"))
        monkeypatch.delenv("DOCKET_ROUTING_POLICY", raising=False)
        monkeypatch.delenv("DOCKET_RELIABILITY_MODEL", raising=False)
        return api_app.service_from_env()

    def test_default_is_rule_based(self, tmp_path: Path, monkeypatch):
        monkeypatch.delenv("DOCKET_EXTRACTOR", raising=False)
        svc = self._service(tmp_path, monkeypatch)
        assert svc._pipeline.extractor_name == "rule_based"
        assert svc._pipeline.extractor is None  # built per document (OCR default)

    def test_vlm_selected_once_and_not_loaded(self, tmp_path: Path, monkeypatch):
        monkeypatch.setenv("DOCKET_EXTRACTOR", "vlm_json")
        monkeypatch.setenv("DOCKET_VLM_MODEL_ID", "fake/model")
        monkeypatch.setenv("DOCKET_VLM_DEVICE", "auto")
        svc = self._service(tmp_path, monkeypatch)
        extractor = svc._pipeline.extractor
        assert extractor.name == "vlm_json"
        assert extractor.config.model_id == "fake/model"
        assert extractor.config.device == "auto"
        # lazy: importing the API must never download or load weights
        assert extractor.model.loaded is False

    def test_ocr_assisted_selected_and_evidence_serialized(
        self, tmp_path: Path, monkeypatch
    ):
        monkeypatch.setenv("DOCKET_EXTRACTOR", "vlm_ocr_assisted")
        monkeypatch.setenv("DOCKET_VLM_MODEL_ID", "fake/model")
        monkeypatch.setenv("DOCKET_VLM_DEVICE", "cpu")
        svc = self._service(tmp_path, monkeypatch)
        extractor = svc._pipeline.extractor
        assert extractor.name == "vlm_ocr_assisted"
        assert extractor.requires_ocr is True
        assert extractor.config.model_id == "fake/model"
        assert extractor.model.loaded is False

        # Existing extraction endpoint returns optional evidence keys without a
        # schema break: an old document (no source_type/evidence_found) loads.
        svc.config.pipeline.ocr_engine = StubOcrEngine(
            pages=[[(line, 0.95) for line in RECEIPT_LINES]]
        )
        from app.common.contracts import ExtractedDocument

        old_payload = {
            "document_id": "file:old:1",
            "metadata": {"backend": "rule_based", "is_ground_truth": False},
            "total": {
                "status": "validated",
                "value": "39.96",
                "raw_value": "39.96",
                "evidence": {"method": "rule_based:v0.1.0", "locator": "p0:l12"},
            },
        }
        doc = ExtractedDocument.model_validate(old_payload)
        svc.store.save_document(
            doc.document_id, "job-old", doc.model_dump_json(), {}, None
        )
        data = svc.get_extraction(doc.document_id)
        assert data["extraction"]["total"]["value"] == "39.96"
        ev = data["extraction"]["total"]["evidence"]
        assert "source_type" in ev and ev["source_type"] is None
        assert "evidence_found" in ev and ev["evidence_found"] is None

    def test_deterministic_selected_without_network(
        self, tmp_path: Path, monkeypatch
    ):
        monkeypatch.setenv("DOCKET_EXTRACTOR", "deterministic")
        svc = self._service(tmp_path, monkeypatch)
        assert svc._pipeline.extractor_name == "deterministic"
        assert svc._pipeline.extractor.name == "deterministic"

    def test_fusion_with_qwen_preset_is_lazy_and_configurable(
        self, tmp_path: Path, monkeypatch
    ):
        from app.extraction.vlm import QWEN3_VL_MODEL_ID, QWEN3_VL_REVISION

        monkeypatch.setenv("DOCKET_EXTRACTOR", "ocr_vlm_fusion")
        monkeypatch.setenv("DOCKET_VLM_PRESET", "qwen3_vl")
        monkeypatch.setenv("DOCKET_VLM_DEVICE", "cpu")
        monkeypatch.setenv("DOCKET_VLM_MAX_NEW_TOKENS", "128")
        monkeypatch.delenv("DOCKET_VLM_ALLOW_DOWNLOAD", raising=False)
        monkeypatch.delenv("DOCKET_VLM_MODEL_ID", raising=False)
        svc = self._service(tmp_path, monkeypatch)
        extractor = svc._pipeline.extractor
        assert extractor.name == "ocr_vlm_fusion"
        vlm = extractor.vlm_extractor
        assert vlm.config.model_id == QWEN3_VL_MODEL_ID
        assert vlm.config.model_revision == QWEN3_VL_REVISION
        assert vlm.config.prompt_style == "docket_flat"
        assert vlm.config.max_new_tokens == 128
        assert vlm.config.allow_download is False
        assert vlm.model.loaded is False

    def test_vlm_extra_env_overrides(self, tmp_path: Path, monkeypatch):
        monkeypatch.setenv("DOCKET_EXTRACTOR", "vlm_json")
        monkeypatch.setenv("DOCKET_VLM_PRESET", "qwen3_vl")
        monkeypatch.setenv("DOCKET_VLM_MODEL_ID", "fake/qwen")
        monkeypatch.setenv("DOCKET_VLM_REVISION", "rev-env")
        monkeypatch.setenv("DOCKET_VLM_CPU_FALLBACK", "1")
        monkeypatch.setenv("DOCKET_VLM_MAX_IMAGE_EDGE", "0")
        svc = self._service(tmp_path, monkeypatch)
        cfg = svc._pipeline.extractor.config
        assert cfg.model_id == "fake/qwen"
        assert cfg.model_revision == "rev-env"
        assert cfg.cpu_fallback is True
        assert cfg.max_image_edge is None
