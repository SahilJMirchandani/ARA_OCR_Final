"""Cross-document scrutiny checks for an ARA candidate dossier."""
import re
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.models.candidate import Candidate
from app.models.document import Document
from app.models.classification_result import ClassificationResult


class ValidationService:
    @staticmethod
    def _tokens(value: Optional[str]) -> set[str]:
        if not value:
            return set()
        return {
            token for token in re.sub(r"[^A-Z\s]", " ", value.upper()).split()
            if token not in {"SHRI", "SMT", "KUMARI", "MR", "MS", "DR"}
        }

    @staticmethod
    def _similarity(left: Optional[str], right: Optional[str]) -> float:
        a, b = ValidationService._tokens(left), ValidationService._tokens(right)
        if not a or not b:
            return 0.5
        return len(a & b) / len(a | b)

    @staticmethod
    def validate_candidate_dossier(db: Session, candidate_id: str) -> Dict[str, Any]:
        candidate = db.query(Candidate).filter(
            Candidate.candidate_id == candidate_id
        ).first()
        if not candidate:
            return {"error": "Candidate not found", "overall_status": "ERROR"}

        docs = db.query(Document).filter(
            Document.candidate_id == candidate_id
        ).all()
        ids = [doc.document_id for doc in docs]
        results = {}
        if ids:
            results = {
                cr.document_id: cr
                for cr in db.query(ClassificationResult).filter(
                    ClassificationResult.document_id.in_(ids)
                ).all()
            }

        by_type: Dict[str, List[Dict[str, Any]]] = {}
        for doc in docs:
            result = results.get(doc.document_id)
            fields = result.extracted_fields if result and isinstance(result.extracted_fields, dict) else {}
            by_type.setdefault(doc.document_type or "UNCLASSIFIED", []).append({
                "document_id": doc.document_id,
                "filename": doc.filename,
                "extracted_fields": fields,
            })

        def first_fields(kind: str) -> Dict[str, Any]:
            values = by_type.get(kind, [])
            return values[0]["extracted_fields"] if values else {}

        has_cvc = "CASTE_VALIDITY_CERTIFICATE" in by_type
        has_cvr = "CASTE_VALIDITY_RECEIPT" in by_type
        has_cert = "CASTE_CERTIFICATE" in by_type
        has_lc = "LEAVING_CERTIFICATE" in by_type
        has_proforma = "PROFORMA_O" in by_type
        cvc, lc, cert, cvr = (
            first_fields("CASTE_VALIDITY_CERTIFICATE"),
            first_fields("LEAVING_CERTIFICATE"),
            first_fields("CASTE_CERTIFICATE"),
            first_fields("CASTE_VALIDITY_RECEIPT"),
        )

        missing_docs: List[str] = []
        discrepancies: List[Dict[str, str]] = []
        checks: Dict[str, Any] = {}

        name_issues = []
        if has_lc and lc.get("student_name"):
            if ValidationService._similarity(candidate.name, lc["student_name"]) < 0.60:
                name_issues.append("Candidate name differs from the Leaving Certificate.")
        if has_cvc and cvc.get("candidate_name"):
            if ValidationService._similarity(candidate.name, cvc["candidate_name"]) < 0.60:
                name_issues.append("Candidate name differs from the Caste Validity Certificate.")
        checks["name_consistency"] = {
            "status": "WARNING" if name_issues else "PASS",
            "details": name_issues or "Candidate name is consistent across available documents",
        }
        for issue in name_issues:
            discrepancies.append({"code": "NAME_DISCREPANCY", "severity": "MEDIUM", "message": issue})

        category = (candidate.reserve_category or "OPEN").upper()
        caste_issues = []
        if category not in {"OPEN", "GENERAL"}:
            if not has_cert:
                missing_docs.append("CASTE_CERTIFICATE")
                caste_issues.append("Caste Certificate is missing for the claimed reservation category.")
            if not has_cvc and not has_cvr:
                missing_docs.append("CASTE_VALIDITY_CERTIFICATE_OR_RECEIPT")
                caste_issues.append("Both Caste Validity Certificate and Scrutiny Receipt are missing.")
            if has_cvc and str(cvc.get("validity_decision", "")).upper() == "INVALID":
                caste_issues.append("Caste Validity Certificate is marked INVALID.")
            lc_caste = str(lc.get("caste_lc") or lc.get("caste_claim") or "").upper()
            if has_lc and category in {"SC", "ST"} and any(x in lc_caste for x in ("MARATHA", "BRAHMIN", "JAIN")):
                caste_issues.append("Leaving Certificate caste entry may contradict the claimed reservation category.")
        checks["caste_consistency"] = {
            "status": "FLAGGED" if caste_issues else "PASS",
            "details": caste_issues or "No caste contradiction detected in available documents",
        }
        for issue in caste_issues:
            discrepancies.append({"code": "CASTE_DISCREPANCY", "severity": "HIGH", "message": issue})

        if category in {"OPEN", "GENERAL"}:
            statutory = "NOT_APPLICABLE_OPEN"
        elif has_cvc and str(cvc.get("validity_decision", "")).upper() == "VALID":
            statutory = "FULLY_VERIFIED_CVC"
        elif has_cvr:
            statutory = "PROVISIONAL_RECEIPT_SUBMITTED"
        else:
            statutory = "DEFECTIVE_NO_VALIDITY"
        checks["reservation_eligibility"] = {
            "status": "PASS" if statutory in {"NOT_APPLICABLE_OPEN", "FULLY_VERIFIED_CVC"} else
                      ("WARNING" if statutory == "PROVISIONAL_RECEIPT_SUBMITTED" else "FAILED"),
            "category": category,
            "statutory_decision": statutory,
        }

        missing_fields = []
        for doc in docs:
            result = results.get(doc.document_id)
            fields = result.extracted_fields if result and isinstance(result.extracted_fields, dict) else {}
            absent = fields.get("missing_mandatory_fields") or []
            if absent and doc.document_type and doc.document_type != "UNKNOWN_OUT_OF_SCOPE":
                missing_fields.append({
                    "document_id": doc.document_id,
                    "filename": doc.filename,
                    "document_type": doc.document_type,
                    "missing_fields": absent,
                })
                discrepancies.append({
                    "code": "MISSING_MANDATORY_FIELDS",
                    "severity": "MEDIUM",
                    "message": doc.document_type + " is missing: " + ", ".join(absent),
                })
        checks["field_completeness"] = {
            "status": "WARNING" if missing_fields else "PASS",
            "documents_with_missing_fields": len(missing_fields),
            "details": missing_fields,
        }

        if any(item["severity"] == "HIGH" for item in discrepancies):
            overall = "SCRUTINY_DISCREPANCY_FLAGGED"
        elif statutory == "DEFECTIVE_NO_VALIDITY":
            overall = "INCOMPLETE_DOCUMENTATION"
        elif statutory == "PROVISIONAL_RECEIPT_SUBMITTED":
            overall = "PROVISIONALLY_ACCEPTED_PENDING_CVC"
        elif discrepancies:
            overall = "REQUIRES_OFFICER_REVIEW"
        else:
            overall = "VERIFIED_ADMISSION_READY"

        return {
            "candidate_id": candidate.candidate_id,
            "enrollment_number": candidate.enrollment_number,
            "candidate_name": candidate.name,
            "reserve_category": category,
            "overall_status": overall,
            "dossier_summary": {
                "total_documents": len(docs),
                "classified_documents": sum(1 for doc in docs if doc.status == "CLASSIFIED"),
                "has_cvc": has_cvc,
                "has_cvr": has_cvr,
                "has_caste_cert": has_cert,
                "has_lc": has_lc,
                "has_proforma_o": has_proforma,
                "cvc_number": cvc.get("certificate_no") or cvc.get("vc_no"),
                "cvc_date": cvc.get("issued_date") or cvc.get("dated"),
                "cvc_status": cvc.get("validity_decision"),
                "cvc_caste": cvc.get("caste_claim"),
                "cvr_number": cvr.get("application_no") or cvr.get("receipt_no"),
                "caste_cert_number": cert.get("certificate_no"),
                "caste_cert_caste": cert.get("caste_claim"),
                "lc_gr_no": lc.get("gr_no"),
                "lc_serial_no": lc.get("serial_no"),
                "lc_caste": lc.get("caste_lc") or lc.get("caste_claim"),
                "lc_dob": lc.get("dob"),
                "lc_student_name": lc.get("student_name"),
                "proforma_o_community": first_fields("PROFORMA_O").get("community_mother_tongue"),
            },
            "checks": checks,
            "discrepancies": discrepancies,
            "missing_documents": missing_docs,
            "missing_doc_fields": missing_fields,
        }

    @staticmethod
    def validate_all_candidates(db: Session) -> Dict[str, Any]:
        candidates = db.query(Candidate).order_by(Candidate.enrollment_number).all()
        counts = {
            "VERIFIED_ADMISSION_READY": 0,
            "PROVISIONALLY_ACCEPTED_PENDING_CVC": 0,
            "SCRUTINY_DISCREPANCY_FLAGGED": 0,
            "INCOMPLETE_DOCUMENTATION": 0,
            "REQUIRES_OFFICER_REVIEW": 0,
        }
        flagged = []
        for candidate in candidates:
            report = ValidationService.validate_candidate_dossier(db, candidate.candidate_id)
            status = report.get("overall_status", "REQUIRES_OFFICER_REVIEW")
            counts[status] = counts.get(status, 0) + 1
            if status != "VERIFIED_ADMISSION_READY":
                flagged.append(report)
        return {
            "total_candidates": len(candidates),
            "status_counts": counts,
            "flagged_count": len(flagged),
            "flagged_dossiers": flagged,
        }
