
from typing import Dict, Any
from .nlp import normalize_text, extract_simple_fields

def UnifyEntities(model_out: Dict[str, Any], ocr_text: str) -> Dict[str, Any]:
    Tnorm = normalize_text(ocr_text or "")
    Base = extract_simple_fields(Tnorm)
    Answers = model_out.get("answers", {})
    merged = {
        "document_type": Answers.get("document_type"),
        "invoice_no": Answers.get("invoice_no") or Base.get("invoice_no"),
        "total_amount": Answers.get("total_amount") or (Base.get("possible_amounts") or [None])[-1],
        "vendor": Answers.get("vendor"),
        "candidate_name": Answers.get("candidate_name"),
        "email": Base.get("email"),
        "phone": Base.get("phone"),
        "raw_summary": Answers.get("raw_summary"),
    }
    return {k: v for k, v in merged.items() if v}
