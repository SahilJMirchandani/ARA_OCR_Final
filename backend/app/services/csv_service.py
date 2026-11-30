"""Phase 2 CSV exports for ARA document scrutiny."""
import csv
import io
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from sqlalchemy.orm import Session

from app.models.candidate import Candidate
from app.models.document import Document
from app.models.classification_result import ClassificationResult

OFFICIAL_INSTITUTE_NAMES = {
    "06122": "Government College of Engineering, Amravati",
    "06006": "COEP Technological University, Pune",
    "03012": "Veermata Jijabai Technological Institute (VJTI), Mumbai",
    "03014": "Sardar Patel College of Engineering, Andheri, Mumbai",
    "03199": "Shri Vile Parle Kelavani Mandal's Dwarkadas J. Sanghvi College of Engineering",
    "03185": "Vivekanand Education Society's Institute of Technology (VESIT), Chembur",
    "04115": "Government College of Engineering, Karad",
    "06175": "Government College of Engineering, Jalgaon",
    "01002": "Government Medical College, Mumbai (GMC)",
    "01005": "Grant Government Medical College, Mumbai",
    "02001": "B.J. Government Medical College, Pune",
}


class CsvExportService:
    @staticmethod
    def _inst_name(candidate):
        if not candidate:
            return ""
        return candidate.institute_name or OFFICIAL_INSTITUTE_NAMES.get(candidate.institute_code, "")

    @staticmethod
    def _fetch_classified_docs(db: Session, target_class: str, stream=None, institute_code=None):
        query = db.query(Document).join(Candidate).filter(Document.document_type == target_class)
        if stream:
            query = query.filter(Candidate.stream == stream)
        if institute_code:
            query = query.filter(Candidate.institute_code == institute_code)
        docs = query.order_by(Candidate.stream, Candidate.institute_code, Candidate.enrollment_number).all()
        ids = [doc.document_id for doc in docs]
        results = {}
        if ids:
            results = {
                cr.document_id: cr
                for cr in db.query(ClassificationResult).filter(ClassificationResult.document_id.in_(ids)).all()
            }
        return docs, results

    @staticmethod
    def _export_docs(db, target_class, headers, field_map, prefix, stream=None, institute_code=None):
        docs, results = CsvExportService._fetch_classified_docs(db, target_class, stream, institute_code)
        output = io.StringIO()
        writer = csv.writer(output, quoting=csv.QUOTE_ALL)
        writer.writerow(headers)
        for doc in docs:
            candidate = doc.candidate
            cr = results.get(doc.document_id)
            fields = cr.extracted_fields if cr and isinstance(cr.extracted_fields, dict) else {}
            row = []
            for key in field_map:
                if key == "document_id":
                    value = doc.document_id
                elif key == "filename":
                    value = doc.filename
                elif key == "uploaded_at":
                    value = doc.uploaded_at.strftime("%Y-%m-%d %H:%M:%S") if doc.uploaded_at else ""
                elif key == "confidence":
                    value = cr.confidence_label if cr else (f"{doc.confidence * 100:.1f}%" if doc.confidence else "N/A")
                elif key == "missing":
                    value = ", ".join(fields.get("missing_mandatory_fields", [])) or "NONE"
                elif key == "completeness":
                    value = f"{fields.get('extraction_completeness', 1.0) * 100:.0f}%"
                elif key == "institute_name":
                    value = CsvExportService._inst_name(candidate)
                elif key.startswith("candidate."):
                    value = getattr(candidate, key.split(".", 1)[1], "") if candidate else ""
                elif key.startswith("field."):
                    value = fields.get(key.split(".", 1)[1], "")
                else:
                    value = key
                row.append(value if value not in (None, "") else "—")
            writer.writerow(row)
        filename = prefix + "_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".csv"
        return output.getvalue(), filename

    @staticmethod
    def export_cvc_csv(db: Session, stream=None, institute_code=None) -> Tuple[str, str]:
        headers = ["Document ID", "Enrollment Number (EN)", "Candidate Name (Claimed)", "Candidate Name (Extracted from CVC)", "Course / Stream", "Institute Code", "Institute Name", "Reserve Category (Claimed)", "Certificate / VC Number", "Decision / Bearing Number", "Decision / Issued Date", "Validity Decision (Valid / Invalid)", "Caste / Tribe (Extracted)", "Statutory Category (Extracted)", "Scrutiny Committee District", "AI Confidence Score", "Missing Mandatory Fields", "Extraction Completeness", "Original Filename", "Scrutiny Timestamp"]
        keys = ["document_id", "candidate.enrollment_number", "candidate.name", "field.candidate_name", "candidate.stream", "candidate.institute_code", "institute_name", "candidate.reserve_category", "field.certificate_no", "field.decision_no", "field.issued_date", "field.validity_decision", "field.caste_claim", "field.category", "field.district", "confidence", "missing", "completeness", "filename", "uploaded_at"]
        return CsvExportService._export_docs(db, "CASTE_VALIDITY_CERTIFICATE", headers, keys, "ARA_CVC_Scrutiny_Export", stream, institute_code)

    @staticmethod
    def export_lc_csv(db: Session, stream=None, institute_code=None) -> Tuple[str, str]:
        headers = ["Document ID", "Enrollment Number (EN)", "Candidate Name (Claimed)", "Student Full Name (LC)", "Mother Name", "School / Junior College Name", "UDISE Number", "Serial / Dakhla Number", "General Register (G.R.) Number", "Date of Birth (Figures)", "Date of Birth (in Words)", "Place of Birth", "Religion", "Caste & Sub-Caste on LC", "Nationality", "Mother Tongue", "Date of Admission", "Date of Leaving", "Reason for Leaving", "Conduct / Progress", "AI Confidence Score", "Missing Mandatory Fields", "Original Filename"]
        keys = ["document_id", "candidate.enrollment_number", "candidate.name", "field.student_name", "field.mother_name", "field.school_college_name", "field.udise_no", "field.serial_no", "field.gr_no", "field.dob", "field.dob_words", "field.place_of_birth", "field.religion", "field.caste_lc", "field.nationality", "field.mother_tongue", "field.admission_date", "field.leaving_date", "field.reason_for_leaving", "field.conduct", "confidence", "missing", "filename"]
        return CsvExportService._export_docs(db, "LEAVING_CERTIFICATE", headers, keys, "ARA_Leaving_Certificate_Scrutiny_Export", stream, institute_code)

    @staticmethod
    def export_proforma_o_csv(db: Session, stream=None, institute_code=None) -> Tuple[str, str]:
        headers = ["Document ID", "Enrollment Number (EN)", "Candidate Name (Claimed)", "Candidate Name (Extracted from Declaration)", "Minority Classification (Linguistic / Religious)", "Specified Community / Mother Tongue", "Declaration Date / Year", "Maharashtra Domicile Asserted", "Institute Code", "Institute Name", "Course / Stream", "AI Confidence Score", "Missing Mandatory Fields", "Original Filename"]
        keys = ["document_id", "candidate.enrollment_number", "candidate.name", "field.candidate_name", "field.minority_type", "field.community_mother_tongue", "field.declaration_date", "field.domicile_declared", "candidate.institute_code", "institute_name", "candidate.stream", "confidence", "missing", "filename"]
        return CsvExportService._export_docs(db, "PROFORMA_O", headers, keys, "ARA_Proforma_O_Scrutiny_Export", stream, institute_code)

    @staticmethod
    def export_caste_cert_csv(db: Session, stream=None, institute_code=None) -> Tuple[str, str]:
        headers = ["Document ID", "Enrollment Number (EN)", "Candidate Name (Claimed)", "Course / Stream", "Institute Code", "Institute Name", "Reserve Category (Claimed)", "Certificate / Outward Number", "Issuing Authority", "Caste / Sub-Caste (Extracted)", "Statutory Category (Extracted)", "Date of Issue", "AI Confidence Score", "Missing Mandatory Fields", "Original Filename", "Scrutiny Timestamp"]
        keys = ["document_id", "candidate.enrollment_number", "candidate.name", "candidate.stream", "candidate.institute_code", "institute_name", "candidate.reserve_category", "field.certificate_no", "field.issuing_authority", "field.caste_claim", "field.category", "field.issued_date", "confidence", "missing", "filename", "uploaded_at"]
        return CsvExportService._export_docs(db, "CASTE_CERTIFICATE", headers, keys, "ARA_Caste_Certificate_Scrutiny_Export", stream, institute_code)

    @staticmethod
    def export_cvr_csv(db: Session, stream=None, institute_code=None) -> Tuple[str, str]:
        headers = ["Document ID", "Enrollment Number (EN)", "Candidate Name (Claimed)", "Course / Stream", "Institute Code", "Institute Name", "Reserve Category (Claimed)", "Application / Token Number", "Receipt Number", "Received Date", "Amount Paid (INR)", "Scrutiny Committee District", "AI Confidence Score", "Missing Mandatory Fields", "Original Filename"]
        keys = ["document_id", "candidate.enrollment_number", "candidate.name", "candidate.stream", "candidate.institute_code", "institute_name", "candidate.reserve_category", "field.application_no", "field.receipt_no", "field.received_date", "field.amount_paid", "field.district", "confidence", "missing", "filename"]
        return CsvExportService._export_docs(db, "CASTE_VALIDITY_RECEIPT", headers, keys, "ARA_Caste_Validity_Receipt_Export", stream, institute_code)

    @staticmethod
    def export_master_dossier_csv(db: Session, stream=None, institute_code=None) -> Tuple[str, str]:
        from app.services.validation_service import ValidationService
        query = db.query(Candidate)
        if stream:
            query = query.filter(Candidate.stream == stream)
        if institute_code:
            query = query.filter(Candidate.institute_code == institute_code)
        candidates = query.order_by(Candidate.stream, Candidate.institute_code, Candidate.enrollment_number).all()
        output = io.StringIO()
        writer = csv.writer(output, quoting=csv.QUOTE_ALL)
        writer.writerow(["Enrollment Number (EN)", "Candidate Full Name", "Stream / Course", "Institute Code", "Institute Name", "Claimed Reserve Category", "Total Documents", "Classified Documents", "Has Caste Validity Certificate (CVC)", "CVC Number", "CVC Decision Date", "CVC Status", "Has Caste Validity Receipt (CVR)", "CVR Application Number", "Has Caste Certificate", "Caste Certificate Number", "Has Leaving Certificate (LC)", "LC G.R. Number", "LC Caste & Sub-Caste", "LC Date of Birth", "Has Proforma-O", "Proforma-O Minority Community", "Audit Check: Name Consistency", "Audit Check: Caste Consistency", "Audit Check: Statutory Reservation Complete", "Missing Mandatory Documents", "Overall Dossier Scrutiny Status"])
        for candidate in candidates:
            report = ValidationService.validate_candidate_dossier(db, candidate.candidate_id)
            dossier, checks = report.get("dossier_summary", {}), report.get("checks", {})
            writer.writerow([candidate.enrollment_number, candidate.name, candidate.stream, candidate.institute_code, candidate.institute_name or OFFICIAL_INSTITUTE_NAMES.get(candidate.institute_code, ""), candidate.reserve_category or "OPEN", dossier.get("total_documents", 0), dossier.get("classified_documents", 0), "YES" if dossier.get("has_cvc") else "NO", dossier.get("cvc_number") or "—", dossier.get("cvc_date") or "—", dossier.get("cvc_status") or "—", "YES" if dossier.get("has_cvr") else "NO", dossier.get("cvr_number") or "—", "YES" if dossier.get("has_caste_cert") else "NO", dossier.get("caste_cert_number") or "—", "YES" if dossier.get("has_lc") else "NO", dossier.get("lc_gr_no") or "—", dossier.get("lc_caste") or "—", dossier.get("lc_dob") or "—", "YES" if dossier.get("has_proforma_o") else "NO", dossier.get("proforma_o_community") or "—", checks.get("name_consistency", {}).get("status", "PASS"), checks.get("caste_consistency", {}).get("status", "PASS"), checks.get("reservation_eligibility", {}).get("status", "PASS"), ", ".join(report.get("missing_documents", [])) or "NONE", report.get("overall_status", "PENDING_SCRUTINY")])
        filename = "ARA_Candidate_Master_Dossier_Export_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".csv"
        return output.getvalue(), filename
