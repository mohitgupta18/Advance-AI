
from typing import Dict, Any
from PIL import Image
from .ocr import tesseract_ocr
from .nlp import normalize_text
from .extractor import unify_entities
from .reasoning import invoice_checks, resume_rank
from .explain import attention_heatmap
from models.router import route_and_infer

def Compose(image: Image.Image, task_meta: Dict[str, Any] | None = None) -> Dict[str, Any]:
    Ocr = tesseract_ocr(image)
    Text = normalize_text(Ocr.get("text", ""))
    model_out = route_and_infer(image)
    fields = unify_entities(model_out, Text)
    doc_type = fields.get("document_type", "unknown")

    decision, confidence, notes = "Unknown", 0.5, []
    if doc_type == "invoice":
        chk = invoice_checks(Text, fields)
        decision, confidence, notes = chk["decision"], chk["confidence"], chk["notes"]
    elif doc_type == "resume":
        jd = (task_meta or {}).get("job_description", "")
        score = resume_rank(fields, jd)
        decision = "Ranked"
        confidence = max(confidence, 0.5 + 0.5*score)
        notes = [f"Resume score vs JD: {score:.2f}"]
    else:
        missing = [s for s in ["title", "summary"] if s not in fields]
        if missing:
            decision = "Missing_Fields"
            notes = [f"Missing: {', '.join(missing)}"]
            confidence = 0.6
    heatmap_path = attention_heatmap(image, model_out)
    out = {
      "document_type": doc_type,
      "fields_extracted": {k: v for k, v in fields.items() if k not in ["document_type", "raw_summary"]},
      "decision": decision,
      "confidence_score": round(float(confidence), 3),
      "notes": notes,
      "explainability_map": heatmap_path,
      "model_used": model_out.get("model"),
    }
    return out
