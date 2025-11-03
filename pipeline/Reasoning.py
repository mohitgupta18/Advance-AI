
from typing import Dict, Any, List, Tuple
import re
import math

def To_num(s: str) -> float | None:
    if not s: return None
    s = s.replace(",", "")
    s = re.sub(r"[^\d.]", "", s)
    try: return float(s)
    except: return None

def InvoiceChecks(text: str, fields: Dict[str, Any]) -> Dict[str, Any]:
    """Validate totals; flag anomalies"""
    Line_amounts = [ To_num(m.group(1)) for m in re.finditer(r"(\d{1,3}(?:,\d{3})*(?:\.\d+)?)\s*(?:₹|INR|\$)?", text)]
    line_sum = sum(a for a in Line_amounts if a) if Line_amounts else None
    total = To_num(fields.get("total_amount"))
    decision, notes, conf = "Unknown", [], 0.5

    if total is not None and line_sum is not None:
        tol = max(1.0, 0.01 * total)
        if math.isclose(total, line_sum, rel_tol=0.01, abs_tol=tol):
            decision, conf = "Valid", 0.95
        else:
            decision, conf = "Invalid_Total_Mismatch", 0.4
            notes.append(f"Sum={line_sum}, Total={total}")
    elif total is not None:
        decision, conf = "Needs_Review_Total_NoLineItems", 0.6

    missing = []
    for f in ["invoice_no", "vendor", "total_amount"]:
        if f not in fields: missing.append(f)
    if missing:
        decision = "Missing_Fields"
        notes.append(f"Missing: {', '.join(missing)}")
        conf = min(conf, 0.5)

    return {"decision": decision, "confidence": conf, "notes": notes}

def ResumeRank(resume_fields: Dict[str, Any], job_desc: str) -> float:
    """Very simple scoring: keyword overlap + bonuses (replace with SBERT cosine in production)"""
    jd = set(re.findall(r"\b\w+\b", job_desc.lower()))
    rs = set(re.findall(r"\b\w+\b", " ".join(str(v) for v in resume_fields.values()).lower()))
    overlap = len(jd & rs)
    return min(1.0, overlap / max(10, len(jd)))
