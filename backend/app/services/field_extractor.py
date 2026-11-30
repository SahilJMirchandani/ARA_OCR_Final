"""Zero-hallucination extraction for Maharashtra admission documents.

Only values supported by OCR text or spatial tokens are returned. Missing
mandatory values are reported rather than filled with sample or dummy values.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

DISTRICTS = [
    "MUMBAI SUBURBAN", "CHHATRAPATI SAMBHAJINAGAR", "AHMEDNAGAR",
    "MUMBAI", "THANE", "PALGHAR", "RAIGAD", "RATNAGIRI", "SINDHUDURG",
    "PUNE", "SATARA", "SANGLI", "SOLAPUR", "KOLHAPUR", "NASHIK", "DHULE",
    "JALGAON", "NANDURBAR", "AURANGABAD", "JALNA", "PARBHANI", "BEED",
    "NANDED", "OSMANABAD", "DHARASHIV", "LATUR", "HINGOLI", "AMRAVATI",
    "BULDHANA", "AKOLA", "WASHIM", "YAVATMAL", "NAGPUR", "WARDHA",
    "BHANDARA", "GONDIA", "CHANDRAPUR", "GADCHIROLI",
]
MARATHI_DISTRICTS = {
    "मुंबई": "Mumbai", "ठाणे": "Thane", "पालघर": "Palghar", "रायगड": "Raigad",
    "रत्नागिरी": "Ratnagiri", "सिंधुदुर्ग": "Sindhudurg", "पुणे": "Pune",
    "सातारा": "Satara", "सांगली": "Sangli", "सोलापूर": "Solapur",
    "कोल्हापूर": "Kolhapur", "नाशिक": "Nashik", "धुळे": "Dhule",
    "जळगाव": "Jalgaon", "अहमदनगर": "Ahmednagar", "नंदुरबार": "Nandurbar",
    "औरंगाबाद": "Aurangabad", "संभाजीनगर": "Chhatrapati Sambhajinagar",
    "छत्रपती संभाजीनगर": "Chhatrapati Sambhajinagar", "जालना": "Jalna",
    "परभणी": "Parbhani", "बीड": "Beed", "नांदेड": "Nanded",
    "उस्मानाबाद": "Osmanabad", "धाराशिव": "Dharashiv", "लातूर": "Latur",
    "हिंगोली": "Hingoli", "अमरावती": "Amravati", "बुलढाणा": "Buldhana",
    "अकोला": "Akola", "वाशिम": "Washim", "यवतमाळ": "Yavatmal",
    "नागपूर": "Nagpur", "वर्धा": "Wardha", "भंडारा": "Bhandara",
    "गोंदिया": "Gondia", "चंद्रपूर": "Chandrapur", "गडचिरोली": "Gadchiroli",
}
CASTES = [
    "MARATHA KUNBI", "KUNBI MARATHA", "LEVA PATIL", "MARATHA", "KUNBI",
    "BHANDARI", "DHANGAR", "VANJARI", "CHAMBHAR", "MAHAR", "MANG", "MALI",
    "SONAR", "AGRI", "KOLI", "TELI", "VANI", "SUTHAR", "NAVI", "KASAR",
    "LOHAR", "KUMBHAR", "OBC", "SC", "ST", "VJNT", "NT-A", "NT-B", "NT-C",
    "NT-D", "SBC", "SEBC", "EWS",
]
MARATHI_CASTES = {
    "मराठा कुणबी": "MARATHA KUNBI", "कुणबी मराठा": "KUNBI MARATHA",
    "मराठा": "MARATHA", "कुणबी": "KUNBI", "माळी": "MALI", "तेली": "TELI",
    "सोनार": "SONAR", "धनगर": "DHANGAR", "चांभार": "CHAMBHAR", "महार": "MAHAR",
    "मांग": "MANG", "आगरी": "AGRI", "कोळी": "KOLI", "वंजारी": "VANJARI",
    "लेवा पाटील": "LEVA PATIL", "वाणी": "VANI", "भंडारी": "BHANDARI",
    "सुतार": "SUTHAR", "कासार": "KASAR", "न्हावी": "NAVI", "लोहार": "LOHAR",
    "कुंभार": "KUMBHAR", "अनुसूचित जाती": "SC", "अनुसूचित जमाती": "ST",
    "इतर मागास वर्ग": "OBC", "विशेष मागास प्रवर्ग": "SBC",
    "विमुक्त जाती": "VJNT", "भटक्या जमाती": "NT",
}
MINORITY_COMMUNITIES = [
    "MALAYALAM", "GUJARATI", "KANNADA", "PUNJABI", "BUDDHIST", "CHRISTIAN",
    "MUSLIM", "SINDHI", "HINDI", "URDU", "TAMIL", "TELUGU", "JAIN", "SIKH", "PARSI",
]
REQUIRED_FIELDS = {
    "CASTE_VALIDITY_CERTIFICATE": ["certificate_no", "decision_no", "issued_date", "validity_decision", "district"],
    "CASTE_VALIDITY_RECEIPT": ["application_no", "receipt_no", "received_date", "district"],
    "CASTE_CERTIFICATE": ["certificate_no", "issued_date", "issuing_authority", "caste_claim"],
    "LEAVING_CERTIFICATE": ["serial_no", "gr_no", "dob", "religion"],
    "PROFORMA_O": ["minority_type", "community_mother_tongue", "candidate_name", "declaration_date", "domicile_declared"],
}
DATE = r"\d{1,2}[/.\-]\d{1,2}[/.\-]\d{2,4}"


class FieldExtractor:
    @staticmethod
    def _reconstruct_lines(tokens: Optional[List[Any]]) -> str:
        """Rebuild text lines from OCR tokens using page and bounding-box positions."""
        rows = []
        for token in tokens or []:
            value = str(getattr(token, "text", "") or "").strip()
            if not value:
                continue
            try:
                page = int(getattr(token, "page_number", 1) or 1)
                x = float(getattr(token, "x1", 0) or 0)
                y = float(getattr(token, "y1", 0) or 0)
            except (TypeError, ValueError):
                page, x, y = 1, 0.0, 0.0
            rows.append((page, y, x, value))
        rows.sort(key=lambda item: (item[0], item[1], item[2]))
        pages: Dict[int, List[List[tuple[float, float, str]]]] = {}
        for page, y, x, value in rows:
            lines = pages.setdefault(page, [])
            if not lines or abs(lines[-1][0][0] - y) > 10:
                lines.append([(y, x, value)])
            else:
                lines[-1].append((y, x, value))
        output = []
        for page in sorted(pages):
            for line in pages[page]:
                line.sort(key=lambda item: item[1])
                output.append(" ".join(part[2] for part in line))
        return "\n".join(output)

    @staticmethod
    def _filename_details(filename: str):
        if not filename:
            return None, None
        stem = filename.rsplit(".", 1)[0]
        parts = stem.split("_")
        if len(parts) >= 3 and re.fullmatch(r"EN\w+", parts[0], re.I):
            suffixes = {"CVC", "CVR", "LC", "CC", "CASTE", "CERT", "PROFORMA-O", "PROFORMAO"}
            stop = len(parts) - 1 if parts[-1].upper() in suffixes else len(parts)
            return parts[0].strip(), " ".join(parts[1:stop]).strip() or None
        if len(parts) == 2 and re.fullmatch(r"EN\w+", parts[0], re.I):
            return parts[0].strip(), parts[1].strip()
        return None, None

    @staticmethod
    def _date(text: str, labels: str) -> Optional[str]:
        match = re.search(labels + r"\s*[:：\-]?\s*(" + DATE + r")", text, re.I)
        return match.group(1).strip() if match else None

    @staticmethod
    def _district(text: str, upper: str) -> Optional[str]:
        for value in sorted(DISTRICTS, key=len, reverse=True):
            if value in upper:
                return value.title()
        for marathi, english in sorted(MARATHI_DISTRICTS.items(), key=lambda item: len(item[0]), reverse=True):
            if marathi in text:
                return english
        return None

    @staticmethod
    def _caste(text: str, upper: str) -> Optional[str]:
        for value in sorted(CASTES, key=len, reverse=True):
            if re.search(r"\b" + re.escape(value) + r"\b", upper):
                return value
        for marathi, english in sorted(MARATHI_CASTES.items(), key=lambda item: len(item[0]), reverse=True):
            if marathi in text:
                return english
        # Only accept an unlisted caste when it is explicitly labelled.
        match = re.search(r"(?:Caste(?:\s+and\s+Sub-Caste)?|जात|जात व पोटजात)\s*[:：\-]\s*([^\n;]{2,70})", text, re.I)
        return match.group(1).strip(" :-") if match else None

    @staticmethod
    def extract_fields(
        predicted_class: str,
        full_text: str,
        ocr_tokens: Optional[List[Any]] = None,
        filename: str = "",
    ) -> Dict[str, Any]:
        text = (full_text or "").strip()
        if not text and ocr_tokens:
            text = FieldExtractor._reconstruct_lines(ocr_tokens)
        text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
        upper = text.upper()
        enrollment, name = FieldExtractor._filename_details(filename)
        fields: Dict[str, Any] = {
            "predicted_class": predicted_class,
            "extracted_at_step": "post_ocr_field_extractor",
        }
        if enrollment:
            fields["enrollment_number"] = enrollment
        if name:
            fields["candidate_name"] = name

        if predicted_class == "CASTE_VALIDITY_CERTIFICATE":
            fields.update(FieldExtractor._cvc(text, upper))
        elif predicted_class == "CASTE_VALIDITY_RECEIPT":
            fields.update(FieldExtractor._cvr(text, upper))
        elif predicted_class == "CASTE_CERTIFICATE":
            fields.update(FieldExtractor._caste_certificate(text, upper))
        elif predicted_class == "LEAVING_CERTIFICATE":
            fields.update(FieldExtractor._leaving(text, upper))
        elif predicted_class == "PROFORMA_O":
            fields.update(FieldExtractor._proforma_o(text, upper))
        elif predicted_class == "UNKNOWN_OUT_OF_SCOPE":
            fields.update(FieldExtractor._ncl(text, upper))

        required = REQUIRED_FIELDS.get(predicted_class, [])
        missing = [key for key in required if fields.get(key) in (None, "", [])]
        fields["missing_mandatory_fields"] = missing
        fields["has_missing_fields"] = bool(missing)
        fields["extraction_completeness"] = round((len(required) - len(missing)) / len(required), 2) if required else 1.0
        return fields

    @staticmethod
    def _cvc(text: str, upper: str) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        patterns = [
            ("certificate_no", r"(?:VC\s*No\.?|Certificate\s*No\.?|Validity\s*Certificate\s*No\.?|प्रमाणपत्र\s*(?:क्रमांक|क्र))\s*[:：\-]?\s*([A-Z0-9][A-Z0-9./\-_]{4,})"),
            ("decision_no", r"(?:Committee\s*Decision\s*No\.?|Decision\s*No\.?|Bearing\s*No\.?|निर्णय\s*(?:क्रमांक|क्र))\s*[:：\-]?\s*([A-Z0-9][A-Z0-9./\-_]{4,})"),
        ]
        for key, pattern in patterns:
            match = re.search(pattern, text, re.I)
            if match:
                out[key] = match.group(1).strip()
        if "certificate_no" in out:
            out["vc_no"] = out["certificate_no"]
        if "decision_no" in out:
            out["bearing_no"] = out["decision_no"]
        date = FieldExtractor._date(text, r"(?:Committee\s*Decision\s*Date|Date|Dated|Issued\s+on|दिनांक|दि\.?)")
        if date:
            out["issued_date"] = date
            out["dated"] = date
        if any(w in upper for w in ("INVALID", "REJECTED", "NOT VALID", "अवैध", "अपात्र", "अमान्य")):
            out["validity_decision"] = "INVALID"
        elif any(w in upper for w in ("CONDITIONAL", "PROVISIONAL", "सशर्त")):
            out["validity_decision"] = "CONDITIONAL"
        elif any(w in upper for w in ("VALID", "VALIDATED", "APPROVED", "वैध", "पात्र", "मान्य")):
            out["validity_decision"] = "VALID"
        district = FieldExtractor._district(text, upper)
        if district:
            out["district"] = district
            out["committee"] = f"District Caste Certificate Scrutiny Committee, {district}"
        caste = FieldExtractor._caste(text, upper)
        if caste:
            out["caste_claim"] = caste
        category = re.search(r"\b(SC|ST|OBC|VJNT|SBC|SEBC|EWS|NT-[A-D])\b", upper)
        if category:
            out["category"] = category.group(1)
        name = re.search(r"(?:application\s+of\s+(?:Shri|Smt|Kumari|Mr|Ms)?\.?\s*)([A-Za-z .'-]{4,50}?)(?:\s+dated|\s+was\b)", text, re.I)
        if name and len(name.group(1).split()) >= 2:
            out["candidate_name"] = name.group(1).strip().upper()
        return out

    @staticmethod
    def _cvr(text: str, upper: str) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for key, pattern in [
            ("application_no", r"(?:Application\s*(?:Number|No\.?|ID)|App\s*No\.?|Token\s*No\.?|अर्ज\s*(?:क्रमांक|क्र))\s*[:：\-]?\s*([A-Z0-9][A-Z0-9\-_/]{4,})"),
            ("receipt_no", r"(?:Receipt\s*(?:No\.?|Number)|पावती\s*(?:क्रमांक|क्र))\s*[:：\-]?\s*([A-Z0-9][A-Z0-9\-_/]{3,})"),
        ]:
            match = re.search(pattern, text, re.I)
            if match:
                out[key] = match.group(1).strip()
        date = FieldExtractor._date(text, r"(?:Received\s+on|Receipt\s+Date|Application\s+Date|Dated|Date|मिळाल्याचा\s*दिनांक|दिनांक)")
        if date:
            out["received_date"] = date
            out["dated"] = date
        district = FieldExtractor._district(text, upper)
        if district:
            out["district"] = district
            out["committee"] = f"District Caste Scrutiny Committee, {district}"
        amount = re.search(r"(?:Amount\s*Paid|Fee\s*Amount|Amount|Paid|रक्कम)\s*[:：]?\s*(?:INR|Rs\.?|₹)?\s*([0-9,]+(?:\.\d{1,2})?)", text, re.I)
        if amount:
            out["amount_paid"] = amount.group(1).replace(",", "")
        out["validity_decision"] = "UNDER_SCRUTINY_RECEIPT"
        return out

    @staticmethod
    def _caste_certificate(text: str, upper: str) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        cert = re.search(r"(?:Certificate\s*(?:No\.?|Number)|Barcode\s*No\.?|Outward\s*No\.?|प्रमाणपत्र\s*क्रमांक|जावक\s*क्रमांक)\s*[:：\-]?\s*([A-Z0-9][A-Z0-9/\-_]{3,})", text, re.I)
        if cert:
            out["certificate_no"] = cert.group(1).strip()
        date = FieldExtractor._date(text, r"(?:Date|Dated|Issued\s+on|दिनांक|दि\.?)")
        if date:
            out["issued_date"] = date
            out["dated"] = date
        if "SUB-DIVISIONAL" in upper or re.search(r"\bSDO\b", upper) or "उपविभागीय" in text:
            out["issuing_authority"] = "Sub-Divisional Officer"
        elif "TAHSILDAR" in upper or "तहसीलदार" in text:
            out["issuing_authority"] = "Tahsildar"
        elif "EXECUTIVE MAGISTRATE" in upper:
            out["issuing_authority"] = "Executive Magistrate"
        caste = FieldExtractor._caste(text, upper)
        if caste:
            out["caste_claim"] = caste
        district = FieldExtractor._district(text, upper)
        if district:
            out["district"] = district
        category = re.search(r"\b(SC|ST|OBC|VJNT|SBC|SEBC|EWS|NT-[A-D])\b", upper)
        if category:
            out["category"] = category.group(1)
        out["validity_decision"] = "ORIGINAL_CASTE_CERTIFICATE"
        return out

    @staticmethod
    def _leaving(text: str, upper: str) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        def capture(pattern: str) -> Optional[str]:
            match = re.search(pattern, text, re.I | re.M)
            return match.group(1).strip(" \t:;.-") if match else None

        labelled = [
            ("serial_no", r"(?:Serial\s*No\.?|Sr\.?\s*No\.?|अनुक्रमांक|अ\.\s*क्र\.?|दाखला\s*(?:क्रमांक|क्र)\.?)\s*[:：\-]?\s*(\d{1,12})"),
            ("gr_no", r"(?:General\s*Register\s*No\.?|G\.?R\.?\s*No\.?|जनरल\s*रजिस्टर\s*नं\.?)\s*[:：\-]?\s*(\d{1,12})"),
            ("udise_no", r"UDISE\s*(?:No\.?)?\s*[:：\-]?\s*(\d{8,13})"),
            ("student_name", r"(?:Name\s+of\s+the\s+Pupil|Student\s+Name|Name\s+of\s+Student|विद्यार्थ्याचे\s*नाव)\s*[:：\-]?\s*([^\n]+)"),
            ("mother_name", r"(?:Mother'?s\s+Name|Mother\s+Name|आईचे\s*नाव)\s*[:：\-]?\s*([^\n]+)"),
            ("dob", r"(?:Date\s+of\s+Birth|DOB|जन्मदिनांक|जन्मतारीख)\s*[:：\-]?\s*(" + DATE + r")"),
            ("dob_words", r"(?:In\s+Words|Date\s+of\s+Birth\s+in\s+Words|शब्दात)\s*[:：\-]?\s*([^\n]+)"),
            ("place_of_birth", r"(?:Place\s+of\s+Birth|Birth\s+Place|Place\s+of\s+birth|जन्मस्थळ)\s*[:：\-]?\s*([^\n]+)"),
            ("nationality", r"Nationality\s*[:：\-]?\s*([^\n]+)"),
            ("mother_tongue", r"(?:Mother\s*Tongue|मातृभाषा)\s*[:：\-]?\s*([^\n]+)"),
            ("religion", r"(?:Religion|धर्म)\s*[:：\-]?\s*([^\n]+)"),
            ("caste_lc", r"(?:Caste\s*(?:and|&)\s*Sub[- ]?Caste|Caste|जात\s*(?:व\s*पोटजात)?)\s*[:：\-]?\s*([^\n]+)"),
            ("reason_for_leaving", r"(?:Reason\s+for\s+Leaving|Reason\s+for\s+Issue|शाळा\s*सोडण्याचे\s*कारण)\s*[:：\-]?\s*([^\n]+)"),
            ("conduct", r"(?:Conduct|वर्तणूक)\s*[:：\-]?\s*([^\n]+)"),
        ]
        for key, pattern in labelled:
            value = capture(pattern)
            if value:
                out[key] = value
        if "mother_tongue" in out and "मराठी" in out["mother_tongue"]:
            out["mother_tongue"] = "Marathi"
        elif "mother_tongue" in out:
            out["mother_tongue"] = out["mother_tongue"].strip().title()
        if "religion" in out:
            out["religion"] = out["religion"].strip().split()[0].strip(".,;:").title()
        if "caste_lc" in out:
            out["caste_claim"] = out["caste_lc"].strip()
        for key, labels in [
            ("admission_date", r"(?:Date\s+of\s+Admission|Admission\s+Date|प्रवेश\s*दिनांक)"),
            ("leaving_date", r"(?:Date\s+of\s+Leaving|Leaving\s+Date|शाळा\s*सोडल्याचा\s*दिनांक)"),
        ]:
            value = FieldExtractor._date(text, labels)
            if value:
                out[key] = value
        for line in text.splitlines()[:6]:
            if re.search(r"\b(SCHOOL|COLLEGE|VIDYAMANDIR|JR\.?\s*COLLEGE)\b", line, re.I) and not re.search(r"LEAVING CERTIFICATE|SCHOOL LEAVING", line, re.I):
                out["school_college_name"] = line.strip()
                break
        out["validity_decision"] = "STUDENT_LEAVING_CERTIFICATE"
        return out

    @staticmethod
    def _proforma_o(text: str, upper: str) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        if "LINGUISTIC" in upper or "भाषिक" in text:
            out["minority_type"] = "Linguistic Minority"
        elif "RELIGIOUS" in upper or "धार्मिक" in text:
            out["minority_type"] = "Religious Minority"
        for community in sorted(MINORITY_COMMUNITIES, key=len, reverse=True):
            if community in upper:
                out["community_mother_tongue"] = community.title()
                break
        date = FieldExtractor._date(text, r"(?:Date|Dated|दिनांक|दि\.?)")
        if date:
            out["declaration_date"] = date
            out["dated"] = date
        if re.search(r"resident\s+of\s+Maharashtra|domicile(?:d)?\s+(?:of|in)\s+Maharashtra|Maharashtra\s+State", text, re.I):
            out["domicile_declared"] = True
        elif re.search(r"not\s+(?:a\s+)?resident\s+of\s+Maharashtra|not\s+domicile", text, re.I):
            out["domicile_declared"] = False
        if "candidate_name" not in out:
            match = re.search(r"\bI,\s*([A-Z][A-Za-z .'-]{4,}?),?\s+(?:Son|Daughter|S/o|D/o)\b", text, re.I)
            if match:
                out["candidate_name"] = match.group(1).strip()
        out["validity_decision"] = "MINORITY_SELF_DECLARATION"
        return out

    @staticmethod
    def _ncl(text: str, upper: str) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        cert = re.search(r"(?:Certificate\s*No\.?|Outward\s*No\.?)\s*[:：\-]?\s*([A-Z0-9/\-_]+)", text, re.I)
        if cert:
            out["certificate_no"] = cert.group(1).strip()
        expiry = FieldExtractor._date(text, r"(?:Valid\s+upto|Valid\s+till|Expiry\s+Date)")
        if expiry:
            out["valid_upto"] = expiry
        if "SUB-DIVISIONAL" in upper or re.search(r"\bSDO\b", upper):
            out["issuing_authority"] = "Sub-Divisional Officer"
        elif "TAHSILDAR" in upper:
            out["issuing_authority"] = "Tahsildar"
        out["validity_decision"] = "OUT_OF_SCOPE_NON_CREAMY_LAYER"
        return out
