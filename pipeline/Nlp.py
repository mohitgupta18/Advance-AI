
import re
import spacy
from typing import Dict

nlp = spacy.load("en_core_web_sm")

CURRENCY = r"(₹|\$|USD|INR)"
AMOUNT = rf"{CURRENCY}\s?[\d,]+(\.\d+)?"

def NormalizeText(text: str) -> str:
    t = re.sub(r"[—–]", "-", text)
    t = re.sub(r"\s+", " ", t).strip()
    return t

def ExtractSimpleFields(text: str) -> Dict[str, str]:
    Out = {}
    inv = re.search(r"(INV[-\s]?\d[\d\-]*)", text, re.I)
    if inv: Out["invoice_no"] = inv.group(1)

    amt = re.findall(AMOUNT, text)
    if amt:
        Out["possible_amounts"] = amt

    email = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)
    if email: Out["email"] = email.group(0)
    phone = re.search(r"\+?\d[\d\s\-]{8,}\d", text)
    if phone: Out["phone"] = re.sub(r"\s+", "", phone.group(0))
    return Out
