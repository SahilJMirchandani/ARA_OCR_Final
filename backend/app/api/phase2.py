"""Phase 2 scrutiny, validation, HITL correction and CSV export endpoints."""
from typing import Any, Dict, Optional

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, Response
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.models.classification_result import ClassificationResult
from app.models.document import Document
from app.models.ocr_result import OcrResult
from app.services.csv_service import CsvExportService
from app.services.field_extractor import FieldExtractor
from app.services.validation_service import ValidationService

logger = structlog.get_logger(__name__)
router = APIRouter(prefix="/api/phase2", tags=["Phase 2 Scrutiny & Exports"])


class FieldUpdateRequest(BaseModel):
    fields: Dict[str, Any]
    mark_verified: bool = True
    officer_note: Optional[str] = None


@router.get("/export/csv/{doc_type}")
def export_document_csv(
    doc_type: str,
    stream: Optional[str] = Query(None),
    institute_code: Optional[str] = Query(None),
    db: Session = Depends(get_db),
):
    kind = doc_type.lower().strip()
    exporters = {
        "cvc": CsvExportService.export_cvc_csv,
        "caste_validity": CsvExportService.export_cvc_csv,
        "caste_validity_certificate": CsvExportService.export_cvc_csv,
        "lc": CsvExportService.export_lc_csv,
        "leaving_certificate": CsvExportService.export_lc_csv,
        "leaving": CsvExportService.export_lc_csv,
        "proforma_o": CsvExportService.export_proforma_o_csv,
        "proforma-o": CsvExportService.export_proforma_o_csv,
        "proformao": CsvExportService.export_proforma_o_csv,
        "caste_cert": CsvExportService.export_caste_cert_csv,
        "caste_certificate": CsvExportService.export_caste_cert_csv,
        "cc": CsvExportService.export_caste_cert_csv,
        "cvr": CsvExportService.export_cvr_csv,
        "caste_validity_receipt": CsvExportService.export_cvr_csv,
        "receipt": CsvExportService.export_cvr_csv,
        "master": CsvExportService.export_master_dossier_csv,
        "dossier": CsvExportService.export_master_dossier_csv,
        "all": CsvExportService.export_master_dossier_csv,
    }
    exporter = exporters.get(kind)
    if not exporter:
        raise HTTPException(status_code=400, detail="Unsupported export type")
    data, filename = exporter(db, stream=stream, institute_code=institute_code)
    return Response(
        content=data,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="' + filename + '"'},
    )


@router.get("/export/master-dossier-csv")
def export_master_dossier_csv(
    stream: Optional[str] = Query(None),
    institute_code: Optional[str] = Query(None),
    db: Session = Depends(get_db),
):
    data, filename = CsvExportService.export_master_dossier_csv(
        db, stream=stream, institute_code=institute_code
    )
    return Response(
        content=data,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="' + filename + '"'},
    )


@router.get("/validation/summary")
def get_batch_validation_summary(db: Session = Depends(get_db)):
    return ValidationService.validate_all_candidates(db)


@router.get("/candidates/{candidate_id}/validation")
def get_candidate_validation_report(candidate_id: str, db: Session = Depends(get_db)):
    report = ValidationService.validate_candidate_dossier(db, candidate_id)
    if "error" in report:
        raise HTTPException(status_code=404, detail=report["error"])
    return report


@router.patch("/documents/{document_id}/fields")
def update_document_fields(
    document_id: str,
    payload: FieldUpdateRequest,
    db: Session = Depends(get_db),
):
    doc = db.query(Document).filter(Document.document_id == document_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    cr = (
        db.query(ClassificationResult)
        .filter(ClassificationResult.document_id == document_id)
        .order_by(ClassificationResult.created_at.desc())
        .first()
    )
    if not cr:
        raise HTTPException(status_code=400, detail="Document has not been classified yet")

    updated = dict(cr.extracted_fields or {})
    for key, value in payload.fields.items():
        if value is not None and str(value).strip():
            updated[key] = str(value).strip()
        else:
            updated.pop(key, None)

    mandatory_map = {
        "CASTE_VALIDITY_CERTIFICATE": ["certificate_no", "decision_no", "issued_date", "validity_decision", "district"],
        "CASTE_VALIDITY_RECEIPT": ["application_no", "receipt_no", "received_date", "district"],
        "CASTE_CERTIFICATE": ["certificate_no", "issued_date", "issuing_authority", "caste_claim"],
        "LEAVING_CERTIFICATE": ["serial_no", "gr_no", "dob", "religion"],
        "PROFORMA_O": ["minority_type", "community_mother_tongue", "candidate_name"],
    }
    required = mandatory_map.get(cr.predicted_class, [])
    missing = [field for field in required if not updated.get(field)]
    updated["missing_mandatory_fields"] = missing
    updated["has_missing_fields"] = bool(missing)
    if required:
        updated["extraction_completeness"] = round((len(required) - len(missing)) / len(required), 2)
    updated["officer_verified"] = payload.mark_verified
    if payload.officer_note:
        updated["officer_note"] = payload.officer_note
    cr.extracted_fields = updated
    if payload.mark_verified and doc.status in ["CLASSIFIED", "UNKNOWN", "LOW_CONFIDENCE"]:
        doc.status = "CLASSIFIED"
    db.commit()
    db.refresh(cr)
    logger.info("officer_fields_updated", document_id=document_id, missing_count=len(missing))
    return {"document_id": document_id, "status": doc.status, "extracted_fields": cr.extracted_fields}


@router.post("/documents/{document_id}/re-extract")
def re_extract_document_fields(document_id: str, db: Session = Depends(get_db)):
    doc = db.query(Document).filter(Document.document_id == document_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    cr = (
        db.query(ClassificationResult)
        .filter(ClassificationResult.document_id == document_id)
        .order_by(ClassificationResult.created_at.desc())
        .first()
    )
    if not cr:
        raise HTTPException(status_code=400, detail="Document has not been classified yet")
    ocr = (
        db.query(OcrResult)
        .filter(OcrResult.document_id == document_id)
        .order_by(OcrResult.created_at.desc())
        .first()
    )
    if not ocr:
        raise HTTPException(status_code=400, detail="No cached OCR result found for this document")
    extracted = FieldExtractor.extract_fields(
        predicted_class=cr.predicted_class,
        full_text=ocr.raw_text or "",
        ocr_tokens=ocr.tokens,
        filename=doc.filename,
    )
    cr.extracted_fields = extracted
    db.commit()
    db.refresh(cr)
    return {
        "document_id": document_id,
        "predicted_class": cr.predicted_class,
        "extracted_fields": cr.extracted_fields,
    }
